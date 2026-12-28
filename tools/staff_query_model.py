"""Image-grid event queries with local glyph features and a staff-header memory."""
import argparse
import random
from collections import Counter
from fractions import Fraction

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from staff_query_data import CORPUS, OUT, ROOT, HEIGHT, MID, SPACE, TYPES, RATIOS, LETTERS, cached, prepare, split, save

CLEF_BASES=[30,18,24,22,37,11,23,25,26]
DIM=dict(rest=2,typ=8,dots=4,ratio=len(RATIOS),alter=5,clef=len(CLEF_BASES),grace=2)
WIDTH=256


def packed_indices(indices,batches):
    counts=torch.bincount(indices[:,0],minlength=batches)
    width=int(counts.max())
    order=indices[:,0].argsort(stable=True)
    columns=torch.arange(len(indices),device=indices.device)-(counts.cumsum(0)-counts)[indices[order,0]]
    return order,indices[order,0],columns,width


def records(ids):
    entries=[]
    for sample in ids:
        prepare(sample)
        with np.load(cached(sample)) as d:
            for k in d.files:
                if k.startswith("im"):
                    entries.append((sample,k,d[k],d["y"+k[2:]]))
    return entries


def header(im):
    img=np.zeros((128,160),np.uint8)
    n=min(160,im.shape[1])
    img[:,:n]=im[:,:n]
    return img


class Headers:
    def __init__(self):
        from pathlib import Path
        from transformers import AutoModel
        path=next((Path.home()/".cache/huggingface/hub/models--facebook--dinov2-small/snapshots").iterdir())
        self.net=AutoModel.from_pretrained(path,local_files_only=True).cuda().eval()

    @torch.inference_mode()
    def encode(self,images):
        x=torch.tensor(np.stack([header(im) for im in images]),device="cuda")[:,None].float()/255
        x=F.interpolate(1-x,(140,168),mode="bilinear",align_corners=False)
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
        std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        z=self.net(pixel_values=(x-mean)/std).last_hidden_state
        tokens=z[:,1:].reshape(len(images),10,12,384)
        memory=F.adaptive_avg_pool2d(tokens.permute(0,3,1,2),(2,4)).flatten(2).transpose(1,2).contiguous()
        return memory,z[:,0]

    def __call__(self,images):
        return self.encode(images)[0]


def layer(c1,c2,k=3,stride=1,dilation=1):
    return nn.Sequential(nn.Conv2d(c1,c2,k,stride,padding=(k//2)*dilation,dilation=dilation,bias=False),
                         nn.BatchNorm2d(c2),nn.SiLU())


class AsymmetricNotationBlock(nn.Module):
    """Combine causal left context, vertical staff context, and local glyph shape."""
    def __init__(self):
        super().__init__()
        self.left=nn.Conv2d(40,14,(1,7),bias=False)
        self.vertical=nn.Conv2d(40,13,(7,1),padding=(3,0),bias=False)
        self.local=nn.Conv2d(40,13,3,padding=1,bias=False)
        self.norm=nn.BatchNorm2d(40)

    def forward(self,x):
        left=self.left(F.pad(x,(6,0,0,0)))
        return F.silu(self.norm(torch.cat((left,self.vertical(x),self.local(x)),dim=1)))


class CausalMusicalScan(nn.Module):
    """Header-initialized left-to-right gated state propagation on each staff row."""
    def __init__(self,channels=88,state=32):
        super().__init__()
        self.reduce=nn.Conv2d(channels,state,1)
        self.gate=nn.Conv2d(state,state,1)
        self.update=nn.Conv2d(state,state,1)
        self.initial=nn.Linear(384,state)
        self.reset=nn.Conv1d(channels,1,1)
        nn.init.constant_(self.gate.bias,2.)
        nn.init.constant_(self.reset.bias,-4.)

    def forward(self,x,header_tokens):
        features=self.reduce(x)
        reset=self.reset(x.mean(2)).sigmoid()[:,:,None]
        gate=self.gate(features).sigmoid()*(1-reset)
        update=(1-gate)*self.update(features).tanh()
        # Each column is an affine map of the previous state. Compose prefixes
        # in log(width) parallel steps without dividing by small gate products.
        stride=1
        while stride<gate.shape[-1]:
            tail=gate[...,stride:]
            update=torch.cat((update[...,:stride],update[...,stride:]+tail*update[...,:-stride]),-1)
            gate=torch.cat((gate[...,:stride],tail*gate[...,:-stride]),-1)
            stride*=2
        initial=self.initial(header_tokens.mean(1)).tanh()[:,:,None,None]
        return update+gate*initial


class SparseEventInteraction(nn.Module):
    """Two relative-coordinate attention layers over candidate events per tile."""
    def __init__(self,channels=80,heads=4,onset_consistency=False,depth=2):
        super().__init__()
        self.heads=heads
        self.onset_consistency=onset_consistency
        self.head_dim=channels//heads
        self.input=nn.Linear(channels,channels)
        self.qkv=nn.ModuleList(nn.Linear(channels,channels*3) for _ in range(depth))
        self.project=nn.ModuleList(nn.Linear(channels,channels) for _ in range(depth))
        self.norm1=nn.ModuleList(nn.LayerNorm(channels) for _ in range(depth))
        self.norm2=nn.ModuleList(nn.LayerNorm(channels) for _ in range(depth))
        self.ffn=nn.ModuleList(nn.Sequential(nn.Linear(channels,channels*2),nn.GELU(),
                                            nn.Linear(channels*2,channels)) for _ in range(depth))
        self.dx_bias=nn.Embedding(33,heads)
        self.dy_bias=nn.Embedding(17,heads)
        if onset_consistency:
            self.onset_projection=nn.Sequential(nn.LayerNorm(channels),nn.Linear(channels,channels))
            self.onset_gate=nn.Linear(channels,1)
            nn.init.zeros_(self.onset_projection[-1].weight)
            nn.init.zeros_(self.onset_projection[-1].bias)
            nn.init.constant_(self.onset_gate.bias,-2.)

    def forward(self,features,indices,batches,*,confidence=None):
        if not len(indices):
            return features
        if self.onset_consistency:
            onset=torch.div(indices[:,2],2,rounding_mode="floor")
            keys=torch.stack((indices[:,0],onset),dim=1)
            _,inverse=torch.unique(keys,dim=0,return_inverse=True)
            pooled=features.new_zeros((int(inverse.max())+1,features.shape[1]))
            pooled.index_add_(0,inverse,features)
            counts=torch.bincount(inverse,minlength=len(pooled)).to(features.dtype).clamp_min(1)[:,None]
            context=self.onset_projection(pooled/counts)[inverse]
            features=features+self.onset_gate(features).sigmoid()*context
        order,batch,slot,width=packed_indices(indices,batches)
        channels=features.shape[1]
        values=features.new_zeros((batches,width,channels))
        values[batch,slot]=features[order]
        coords=indices.new_zeros((batches,width,2))
        coords[batch,slot]=indices[order][:,[2,1]]
        valid=indices.new_zeros((batches,width),dtype=torch.bool)
        valid[:,0]=True
        valid[batch,slot]=True
        dx=(coords[:,:,None,0]-coords[:,None,:,0]).clamp(-16,16)+16
        dy=(coords[:,:,None,1]-coords[:,None,:,1]).clamp(-8,8)+8
        bias=(self.dx_bias(dx)+self.dy_bias(dy)).permute(0,3,1,2)
        if confidence is not None:
            scores=features.new_ones((batches,width))
            scores[batch,slot]=confidence[order]
            bias=bias+scores.clamp_min(.06).log()[:,None,None,:]
        bias=bias.masked_fill(~valid[:,None,None,:],float("-inf"))
        values=self.input(values)
        for qkv_layer,project,norm1,norm2,ffn in zip(
                self.qkv,self.project,self.norm1,self.norm2,self.ffn):
            q,k,v=qkv_layer(values).reshape(batches,width,3,self.heads,self.head_dim).permute(2,0,3,1,4)
            attended=F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
            values=norm1(values+project(attended.transpose(1,2).reshape(batches,width,channels)))
            values=norm2(values+ffn(values))
        return values[batch,slot][order.argsort()]


class EventNet(nn.Module):
    def __init__(self,phase_film=False,anisotropic=False,causal_scan=False,
                 sparse_events=False,pitch_grammar=False,style_film=False,aligned_native=False,
                 staff_context=False, original_staff_pixels=False, original_pixels_residual=False,
                 rhythm_residual=False):
        super().__init__()
        self.phase_film=phase_film
        self.anisotropic=anisotropic
        self.causal_scan=causal_scan
        self.sparse_events=sparse_events
        self.pitch_grammar=pitch_grammar
        self.aligned_native=aligned_native
        self.style_film=style_film
        self.staff_context=staff_context
        self.original_staff_pixels=original_staff_pixels
        self.original_pixels_residual=original_pixels_residual
        if rhythm_residual and not staff_context:
            raise ValueError("Rhythm residual requires staff context")
        if original_pixels_residual and not (staff_context and original_staff_pixels):
            raise ValueError("Original-pixel residual requires staff context and original pixels")
        self.staff_context_confidence=True
        self.staff_context_native=True
        if staff_context and not sparse_events:
            raise ValueError("Staff context requires sparse event attention")
        self.visual=nn.Sequential(layer(1,16,5,2),layer(16,24),layer(24,40,3,2))
        self.local=(AsymmetricNotationBlock() if anisotropic else
                    nn.Sequential(layer(40,40),layer(40,40),layer(40,40,dilation=2)))
        self.context=nn.Sequential(layer(40,48,3,2),layer(48,48,dilation=2),layer(48,48,dilation=2))
        if phase_film:
            self.phase=nn.Sequential(nn.Linear(5,64),nn.SiLU(),nn.Linear(64,80))
            nn.init.zeros_(self.phase[-1].weight)
            nn.init.zeros_(self.phase[-1].bias)
        if style_film:
            self.style_layers=nn.ModuleList(nn.Linear(384,2*width) for width in (16,24,40))
            for projection in self.style_layers:
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)
        if not causal_scan:
            self.memory=nn.Linear(384,32)
            self.query=nn.Conv2d(88,32,1)
        self.fuse=layer(88+32+(0 if phase_film else 1),80)
        self.heat=nn.Conv2d(80,1,1)
        nn.init.constant_(self.heat.bias,-3.)
        self.attrs=nn.Conv2d(80,sum(DIM.values()),1)
        if causal_scan:
            self.scan=CausalMusicalScan()
        if sparse_events:
            self.event_interaction=SparseEventInteraction()
        if pitch_grammar:
            table=torch.zeros(7,15,dtype=torch.long)
            for index,letter in enumerate("FCGDAEB",1):
                table[LETTERS.index(letter),7+index:]=1
            for index,letter in enumerate("BEADGCF",1):
                table[LETTERS.index(letter),:8-index]=-1
            self.register_buffer("signature_alter",F.one_hot(table+2,5).float())
            self.register_buffer("clef_bases",torch.tensor(CLEF_BASES))
            self.key_head=nn.Conv2d(80,15,1)
            self.alter_gate=nn.Linear(80,1)
        if sparse_events or pitch_grammar:
            self.native_stem=nn.Sequential(nn.Conv2d(1,16,3,stride=2,padding=1,bias=False),
                                           nn.BatchNorm2d(16),nn.SiLU())
            self.native_projection=nn.Sequential(nn.Linear(16*15,80),nn.SiLU())
            nn.init.zeros_(self.native_projection[0].weight)
            nn.init.zeros_(self.native_projection[0].bias)
        if original_pixels_residual:
            self.original_projection=nn.Linear(16*15,80,bias=False)
            nn.init.zeros_(self.original_projection.weight)
        if rhythm_residual:
            self.rhythm_residual=nn.Linear(80,len(RATIOS),bias=False)
            nn.init.zeros_(self.rhythm_residual.weight)

    def visual_features(self,x,style):
        features=x
        for index,block in enumerate(self.visual):
            features=block(features)
            if self.style_film:
                gamma,beta=self.style_layers[index](style).chunk(2,dim=-1)
                features=features*(1+gamma[:,:,None,None])+beta[:,:,None,None]
        return features

    def pitch_distribution(self,clef_logits,key_logits,local,gate,rows):
        steps=torch.round((MID+2*SPACE-rows*4)/ (SPACE/2)).long()
        letters=(self.clef_bases[None]+steps[:,None])%7
        prior_by_letter=torch.einsum("nk,lka->nla",key_logits.softmax(-1),self.signature_alter)
        prior=prior_by_letter.gather(1,letters[...,None].expand(-1,-1,5))
        alter=gate[:,None]*local[:,None]+(1-gate[:,None])*prior
        return clef_logits.log_softmax(-1)[...,None]+alter.clamp_min(1e-8).log()

    def signature_conditioned_alteration(self,features,local_logits,rows,clef_base,key_fifths):
        letters=(clef_base+(MID+2*SPACE)//4-rows)%7
        prior=self.signature_alter[letters,key_fifths+7]
        gate=self.alter_gate(features).sigmoid()
        return gate*local_logits.softmax(-1)+(1-gate)*prior

    def sample_native_features(self,native_features,indices,native_scale=1,projection=None):
        if native_features is None or not len(indices):
            return None
        offsets=native_features.new_tensor([(dx,dy) for dy in (-6,0,6) for dx in (-12,-6,0,6,12)])
        # The native stem has stride 2, while event coordinates are on the
        # stride-4 event grid.
        xy=(indices[:,None,[2,1]].to(native_features.dtype)*2+offsets[None]/2)*native_scale
        grid=torch.stack((2*xy[:,:,0]/(native_features.shape[-1]-1)-1,
                          2*xy[:,:,1]/(native_features.shape[-2]-1)-1),dim=-1)
        batches=native_features.shape[0]
        order,batch,slot,width=packed_indices(indices,batches)
        packed_grid=grid.new_zeros((batches,width,len(offsets),2))
        packed_grid[batch,slot]=grid[order]
        values=F.grid_sample(native_features,packed_grid,padding_mode="zeros",align_corners=True)
        sampled=values.transpose(1,2)[batch,slot][order.argsort()]
        projection = self.native_projection if projection is None else projection
        return projection(sampled.flatten(1))

    def event_attributes(self,features,indices,native_features=None,*,signature=None,native_scale=1,
                         attention_indices=None,confidence=None,original_features=None):
        event_features=features[indices[:,0],:,indices[:,1],indices[:,2]]
        if self.staff_context and not self.staff_context_native:
            native_features=None
        sampled=self.sample_native_features(native_features,indices,native_scale)
        if sampled is not None:
            event_features=event_features+sampled
        if original_features is not None and self.staff_context_native:
            residual=self.sample_native_features(original_features,indices,2,self.original_projection)
            if residual is not None:
                event_features=event_features+residual
        if self.sparse_events:
            groups=features.shape[0]
            if attention_indices is not None:
                indices_for_attention,groups=attention_indices,1
            else:
                indices_for_attention=indices
            event_features=self.event_interaction(event_features,indices_for_attention,groups,
                                                  confidence=(confidence if self.staff_context_confidence else None))
        flat_weight=self.attrs.weight.flatten(1)
        values=F.linear(event_features,flat_weight,self.attrs.bias)
        attrs=dict(zip(DIM,torch.split(values,list(DIM.values()),dim=-1)))
        if hasattr(self,"rhythm_residual"):
            attrs["ratio"]=attrs["ratio"]+self.rhythm_residual(event_features)
        if signature is not None:
            probabilities=self.signature_conditioned_alteration(
                event_features,attrs["alter"],indices[:,1],*signature)
            attrs["alter"]=probabilities.clamp_min(1e-8).log()
        elif self.pitch_grammar:
            key_logits=self.key_head(features)[indices[:,0],:,indices[:,1],indices[:,2]]
            local=attrs["alter"].softmax(-1)
            gate=torch.sigmoid(self.alter_gate(event_features))
            attrs["pitch"]=self.pitch_distribution(attrs["clef"],key_logits,local,gate,indices[:,1])
            attrs["alter"]=attrs["pitch"].logsumexp(1)
            attrs["key"]=key_logits
        return attrs,event_features

    def forward(self,x,header_tokens,return_features=False,style=None,event_indices=None,native=None):
        if self.style_film and style is None:
            raise ValueError("style_film requires a DINOv2 CLS style vector")
        glyph=self.visual_features(x,style) if self.style_film else self.visual(x)
        if self.phase_film:
            # Staff normalization fixes line spacing at 8 px and the center line at y=64.
            staff_y=(torch.arange(glyph.shape[-2],device=x.device,dtype=x.dtype)*4-64)/8
            phase=torch.stack((staff_y/8,torch.sin(2*torch.pi*staff_y),
                               torch.cos(2*torch.pi*staff_y),torch.sin(torch.pi*staff_y),
                               torch.cos(torch.pi*staff_y)),dim=-1)
            gamma,beta=self.phase(phase).chunk(2,dim=-1)
            glyph=glyph*(1+gamma.transpose(0,1)[None,:,:,None])+beta.transpose(0,1)[None,:,:,None]
        glyph=glyph+self.local(glyph)
        coarse=self.context(glyph)
        visual=torch.cat([glyph,F.interpolate(coarse,size=glyph.shape[-2:],mode="bilinear",align_corners=False)],1)
        b,_,h,w=visual.shape
        if self.causal_scan:
            context=self.scan(visual,header_tokens)
        else:
            q=self.query(visual).flatten(2).transpose(1,2)
            mem=self.memory(header_tokens)
            weights=(q@mem.transpose(1,2)/32**.5).softmax(-1)
            context=(weights@mem).transpose(1,2).reshape(b,32,h,w)
        fused=[visual,context]
        if not self.phase_film:
            pos=torch.linspace(-1,1,h,device=x.device)[None,None,:,None].expand(b,1,h,w)
            fused.append(pos)
        h=self.fuse(torch.cat(fused,1))
        heat=self.heat(h)[:,0]
        native_features=self.native_stem(native) if native is not None and hasattr(self,"native_stem") else None
        if event_indices is not None:
            attrs,event_features=self.event_attributes(h,event_indices,native_features)
            return heat,attrs,event_features
        scores=(heat,dict(zip(DIM,self.attrs(h).split(list(DIM.values()),1))))
        if return_features:
            return (*scores,h,native_features) if hasattr(self,"native_stem") else (*scores,h)
        return scores


def training_batch(entries,embeddings,rng,n=24,*,augment=True,native_input=False,key_targets=False,
                   width=WIDTH):
    images=[]; native=[]; memory=[]; style=[]; indices=[]; attrs=[]
    has_style=isinstance(embeddings,tuple)
    memories,styles=embeddings if has_style else (embeddings,None)
    for i,j in enumerate(rng.integers(len(entries),size=n)):
        _,_,im,events,*extra=entries[j]
        start=int(rng.integers(max(1,im.shape[1]-width+1)))
        patch=im[:,start:start+width]
        if patch.shape[1]<width:
            patch=np.pad(patch,((0,0),(0,width-patch.shape[1])))
        if rng.random()<.35:
            sigma=rng.uniform(.25,.85)
            if augment:
                patch=cv2.GaussianBlur(patch,(3,3),sigma)
        if rng.random()<.2:
            kernel=np.ones((2,2),np.uint8)
            dilate=rng.random()<.5
            if augment:
                patch=cv2.dilate(patch,kernel) if dilate else cv2.erode(patch,kernel)
        images.append(patch)
        if native_input:
            high=extra[0][:,2*start:2*(start+width)]
            native.append(np.pad(high,((0,0),(0,2*width-high.shape[1]))))
        memory.append(memories[j])
        if has_style:
            style.append(styles[j])
        for x,y,rest,typ,dots,ratio,alter,base,key,grace in events[(events[:,0]>=start)&(events[:,0]<start+width)]:
            col=int(np.clip(round((x-start)/4),0,width//4-1))
            indices.append([i,min(HEIGHT//4-1,round(y/4)),col])
            attributes=[rest,typ,dots,ratio,alter,CLEF_BASES.index(base) if base in CLEF_BASES else -1,grace]
            if key_targets:
                attributes.append(int(key)+7 if -7<=key<=7 else -1)
            attrs.append(attributes)
    device="cuda"
    X=torch.tensor(np.stack(images),device=device)[:,None].float()/255
    if augment:
        X=(X*torch.empty((n,1,1,1),device=device).uniform_(.65,1.25)+torch.randn_like(X)*.025).clamp(0,1)
    batch=(X,torch.stack(memory),torch.as_tensor(np.asarray(indices,dtype=np.int64),device=device).reshape(-1,3).T,
           torch.as_tensor(np.asarray(attrs,dtype=np.int64),device=device).reshape(-1,8 if key_targets else 7))
    if has_style or native_input:
        batch+=(torch.stack(style) if has_style else None,)
    if native_input:
        batch+=(torch.as_tensor(np.stack(native),device=device)[:,None].float()/255,)
    return batch


def training_context(logits, indices, query_indices=None):
    confidence=logits.detach().sigmoid()
    nearby=torch.zeros_like(confidence)
    nearby[tuple(indices)]=1
    nearby=F.max_pool2d(nearby[:,None],(1,3),1,(0,1))[:,0].bool()
    peaks=confidence>=F.max_pool2d(confidence[:,None],(1,5),1,(0,2))[:,0]
    distractors=confidence.masked_fill(~peaks | nearby,0).flatten(1)
    scores,locations=distractors.topk(32,dim=1)
    batch,rank=torch.where(scores>.06)
    location=locations[batch,rank]
    width=logits.shape[-1]
    extra=torch.stack((batch,location//width,location%width))
    queries=indices if query_indices is None else query_indices
    candidates=torch.cat((queries,extra),dim=1)
    return candidates.T, confidence[tuple(candidates)]


def loss_for(model,data,*,supervise_heat=True,event_jitter=0):
    x,h,idx,labels=data[:4]
    style=data[4] if len(data)>4 else None
    event_mode=model.sparse_events or model.pitch_grammar
    if model.staff_context:
        source = data[5] if len(data) > 5 else x
        native_input=x if model.original_pixels_residual else source
        logits,_,features,native=model(x,h,style=style,return_features=True,native=native_input)
        original_features=model.native_stem(source) if model.original_pixels_residual and source is not x else None
        query_indices=idx
        if event_jitter:
            query_indices=idx.clone()
            query_indices[1:]=query_indices[1:]+torch.randint(
                -event_jitter,event_jitter+1,query_indices[1:].shape,device=idx.device)
            query_indices[1].clamp_(0,HEIGHT//4-1)
            query_indices[2].clamp_(0,x.shape[-1]//4-1)
        candidates,confidence=training_context(logits,idx,query_indices=query_indices)
        pred,_=model.event_attributes(features,candidates,native,confidence=confidence,
                                      native_scale=native_input.shape[-1]//x.shape[-1],
                                      original_features=original_features)
        pred={name: values[:len(labels)] for name,values in pred.items()}
    elif event_mode:
        logits,pred,_=model(x,h,style=style,event_indices=idx.T,
                             native=x if hasattr(model,"native_stem") else None)
    else:
        logits,pred=model(x,h,style=style)
    b,y,col=idx
    if hasattr(model,"rhythm_residual") and model.rhythm_residual.weight.requires_grad:
        # The MusicXML ratios 3:2 and 6:4 denote the same duration multiplier.
        triplets=[i for i,(actual,normal) in enumerate(RATIOS) if 3*normal==2*actual]
        canonical=triplets[0]
        ratio=pred["ratio"]
        target=labels[:,3]
        valid=target>=0
        is_triplet=torch.isin(target,target.new_tensor(triplets))
        target=torch.where(is_triplet,canonical,target)
        columns=list(ratio.unbind(1))
        columns[canonical]=ratio[:,triplets].logsumexp(1)
        for equivalent in triplets[1:]:
            columns[equivalent]=torch.full_like(columns[equivalent],-torch.inf)
        adjusted=torch.stack(columns,1)
        objective=F.cross_entropy(adjusted[valid],target[valid],reduction="none")
        weights=1+is_triplet[valid].float()
        return (objective*weights).sum()/weights.sum().clamp_min(1)
    loss=logits.sum()*0
    if supervise_heat:
        pos=torch.zeros_like(logits)
        pos[b,y,col]=1
        prob=logits.sigmoid()
        # Adjacent horizontal cells may correspond to the same head center.
        near=F.max_pool2d(pos[:,None],(1,3),1,(0,1))[:,0]-pos
        loss=(F.softplus(-logits)*(1-prob).square()*pos+F.softplus(logits)*prob.square()*(1-pos-.85*near)).sum()/max(1,len(b))
    for i,(name,weight) in enumerate(zip(DIM,[.45,1,.5,.28,.7,.8,.18])):
        target=labels[:,i]
        active=target>=0
        if active.any() and not (model.pitch_grammar and name=="alter"):
            if event_mode:
                selected=pred[name][active]
            else:
                selected=pred[name].permute(0,2,3,1)[b[active],y[active],col[active]]
            loss=loss+weight*F.cross_entropy(selected,target[active])
    if model.pitch_grammar:
        active=(labels[:,0]==0)&(labels[:,4]>=0)&(labels[:,5]>=0)
        if active.any():
            target=labels[active,5]*5+labels[active,4]
            loss=loss+.7*F.cross_entropy(pred["pitch"][active].flatten(1),target)
        active=(labels[:,0]==0)&(labels[:,7]>=0)
        if active.any():
            loss=loss+.25*F.cross_entropy(pred["key"][active],labels[active,7])
    return loss


def attrs_to_event(row,y):
    rest,typ,dots,ratio,alter,clef,grace=map(int,row)
    diatonic=CLEF_BASES[clef]+round((MID+2*SPACE-y)/(SPACE/2))
    pitch="R" if rest else f"{LETTERS[diatonic%7]}{alter-2}@{diatonic//7}"
    a,b=RATIOS[ratio]
    duration=Fraction(2)**(typ-4)*(2-Fraction(1,2**dots))*Fraction(b,a) if not grace else Fraction(0)
    return pitch,duration


@torch.inference_mode()
def predict_strip(model,im,mem,feature_threshold=None,trace=None,anchor_xy=None,style=None,native_image=None):
    # Overlap tiles, retaining their central region so that context is available at seams.
    continuous=model.causal_scan
    width=((im.shape[1]+7)//8)*8 if continuous else WIDTH
    starts=[0] if continuous else list(range(0,im.shape[1],WIDTH-64))
    border=0 if continuous else 32
    pad=np.pad(im,((0,0),(border,width)))
    tiles=np.stack([pad[:,s:s+width] for s in starts])
    inp=torch.tensor(tiles,device="cuda")[:,None].float()/255
    aligned = native_image is None and model.aligned_native
    if native_image is None and hasattr(model,"native_stem") and not aligned:
        native_image=im
    native=inp if aligned else None
    if native_image is not None:
        right=max(0,2*(starts[-1]+width)-native_image.shape[1])
        padded=np.pad(native_image,((0,0),(2*border,right)))
        native=torch.as_tensor(np.stack([padded[:,2*s:2*(s+width)] for s in starts]),
                               device=inp.device)[:,None].float()/255
    need_features=feature_threshold is not None or model.sparse_events or model.pitch_grammar
    tile_style=None if style is None else style.expand(len(starts),-1)
    original_features=None
    if model.original_pixels_residual:
        if native_image is not None and model.original_staff_pixels:
            original_features=model.native_stem(native)
        native=inp
    output=model(inp,mem.expand(len(starts),-1,-1),return_features=need_features,
                 style=tile_style,native=native)
    logits,attrs=output[:2]
    conf=logits.sigmoid()
    peaks=conf>=F.max_pool2d(conf[:,None],(1,5),1,(0,2))[:,0]
    if trace is not None:
        trace(dict(starts=np.asarray(starts), width=np.asarray(im.shape[1]),
                   object_logits=logits.cpu().numpy(), confidence=conf.cpu().numpy(),
                   local_peak=peaks.cpu().numpy(),
                   **{name+"_logits":value.cpu().numpy() for name,value in attrs.items()}))
    if not continuous:
        peaks[:,:,:8]=False
        peaks[:,:,-8:]=False
    mask=peaks&(conf>.06)
    if feature_threshold is not None:
        mask &= conf>=feature_threshold
    attention_indices=None
    confidence=None
    if model.staff_context:
        tile_x=torch.as_tensor(starts,device=conf.device)
        grid_x=torch.arange(conf.shape[-1],device=conf.device)*4
        global_x=tile_x[:,None]+grid_x[None]-border
        mask &= (global_x[:,None]>=0)&(global_x[:,None]<im.shape[1])
        tile,row,col=torch.where(mask)
        attention_indices=torch.stack((torch.zeros_like(tile),row,global_x[tile,col]//4),dim=1)
        confidence=conf[tile,row,col]
        ids=(tile,row,col)
    else:
        ids=torch.nonzero(mask,as_tuple=True)
    index_matrix=torch.stack(ids,dim=1)
    if model.sparse_events or model.pitch_grammar:
        native_scale=2 if model.original_staff_pixels and native_image is not None and not model.original_pixels_residual else 1
        event_attrs,event_hidden=model.event_attributes(output[2],index_matrix,
                                                        output[3] if len(output)>3 else None,
                                                        attention_indices=attention_indices,confidence=confidence,
                                                        native_scale=native_scale,original_features=original_features)
        attr=torch.stack([event_attrs[name].argmax(-1) for name in DIM],1).cpu().numpy()
        if model.pitch_grammar:
            joint=event_attrs["pitch"].flatten(1).argmax(-1)
            attr[:,4]=(joint%5).cpu().numpy()
            attr[:,5]=(joint//5).cpu().numpy()
    else:
        event_attrs=None
        event_hidden=None
        attr=torch.stack([a.argmax(1)[ids] for a in attrs.values()],1).cpu().numpy()
    scores=conf[ids].cpu().numpy()
    tile,rr,cc=(v.cpu().numpy() for v in ids)
    if feature_threshold is not None:
        x=np.asarray(starts)[tile]+cc*4-border
        keep=(x>=0)&(x<im.shape[1])
        if event_attrs is not None:
            raw=torch.cat([event_attrs[name] for name in DIM],1)
            h=event_hidden
        else:
            raw=torch.cat([attrs[name].permute(0,2,3,1)[ids] for name in DIM],1)
            h=output[2].permute(0,2,3,1)[ids]
        result=dict(xy=np.stack([x[keep],rr[keep]*4],1),confidence=scores[keep],
                    logits=raw.cpu().numpy()[keep],hidden=h.cpu().numpy()[keep],attrs=attr[keep])
        if model.pitch_grammar:
            result["joint_pitch"] = event_attrs["pitch"].exp().cpu().numpy()[keep]
        if anchor_xy is not None:
            grid=np.rint(np.asarray(anchor_xy).reshape(-1,2)/4).astype(int)
            grid[:,0]=grid[:,0].clip(0,(im.shape[1]-1)//4)
            grid[:,1]=grid[:,1].clip(0,conf.shape[1]-1)
            gx,gy=grid.T
            stride=(WIDTH-64)//4
            location=(np.zeros_like(gx),gy,gx) if continuous else (gx//stride,gy,gx%stride+8)
            ai=tuple(torch.as_tensor(v,device=conf.device) for v in location)
            result["anchor_hidden"]=output[2].permute(0,2,3,1)[ai].cpu().numpy()
            result["anchor_xy"]=grid*4
        return result
    out=[]
    for t,r,c,score,row in zip(tile,rr,cc,scores,attr):
        x=starts[t]+c*4-border
        if 0<=x<im.shape[1]:
            p,d=attrs_to_event(row,r*4)
            out.append((float(score),p,d,int(x),int(r*4),row.tolist()))
    return out


def gold_counts(path):
    from rebuttal_metrics import musicxml_element_events,xml_root
    return Counter((e.pitch,e.duration) for e in musicxml_element_events(xml_root(path),implicit_rest=False))


def validation(model,entries,embeddings,ids,styles=None):
    model.eval()
    by_sample={s:[] for s in ids}
    for i,(s,k,im,_) in enumerate(entries):
        by_sample[s]+=predict_strip(model,im,embeddings[i:i+1],style=None if styles is None else styles[i:i+1])
    gold={s:gold_counts(CORPUS/(s+".musicxml")) for s in ids}
    scores=[]
    for t in [.12,.2,.3,.4,.5,.6,.7]:
        m=n=g=0
        for s,ev in by_sample.items():
            counts=Counter((p,d) for conf,p,d,*_ in ev if conf>=t)
            m+=sum((counts&gold[s]).values()); n+=counts.total();g+=gold[s].total()
        scores.append((2*m/(n+g),t))
    return max(scores)


def train(steps,variant="baseline"):
    torch.manual_seed(77141);torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rng=np.random.default_rng(77141)
    sets=split()
    train_data,dev_data=records(sets["train"]),records(sets["validation"])
    net=Headers()
    def embed(data):
        return torch.cat([net([v[2] for v in data[start:start+32]]) for start in range(0,len(data),32)])
    tr,dev=embed(train_data),embed(dev_data)
    del net
    model=EventNet(phase_film=variant=="phase_film").cuda()
    out=OUT if variant=="baseline" else OUT/variant
    out.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.0016)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00015)
    best=0
    log=[]
    for step in range(1,steps+1):
        model.train()
        loss=loss_for(model,training_batch(train_data,tr,rng))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step();schedule.step()
        if step%100==0 or step==steps:
            f,t=validation(model,dev_data,dev,sets["validation"])
            log.append(dict(step=step,val_event_f1=100*f,threshold=t,loss=float(loss.detach())))
            if f>best:
                best=f
                torch.save(dict(model=model.state_dict(),threshold=t,step=step,dev_f1=100*f,
                                variant=variant),out/"best.pt")
            save(out/"training.json",log)
            print(log[-1],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=1400)
    parser.add_argument("--variant",choices=["baseline","phase_film"],default="baseline")
    args=parser.parse_args()
    train(args.steps,args.variant)
