"""Attribute-only rereading of native image pixels at frozen staff-query centers."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from staff_query_data import OUT
from staff_query_model import DIM,attrs_to_event,predict_strip

DEST=OUT/"native_glimpse"
MODES=("fixed","attention","adaptive","attribute","gated")
ALL_MODES=("normalized",*MODES)
SIDE=160
SIZES=(DIM["alter"],DIM["clef"],5,DIM["typ"],DIM["dots"])


def original_ink(gray,white_ink=False):
    if white_ink:
        return gray
    if np.percentile(gray,75)<245:
        background=cv2.dilate(gray,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)))
        return np.uint8(np.clip((background.astype(np.float32)-gray)*1.8,0,255))
    return 255-gray


def acquire(model,im,memory,threshold,ink,geometry):
    data=predict_strip(model,im,memory,feature_threshold=threshold)
    xy=data["xy"]
    left,mid,scale,warp=geometry
    sx=np.rint(left+xy[:,0]/scale).astype(int)
    shift=0 if warp is None else warp[xy[:,0]]
    sy=np.rint(mid+(xy[:,1]+shift-64)/scale).astype(int)
    windows=np.zeros((len(xy),SIDE,SIDE),np.uint8)
    height,width=ink.shape
    for k,(x,y) in enumerate(zip(sx,sy)):
        l,t=x-SIDE//2,y-SIDE//2
        x0,y0=max(l,0),max(t,0)
        x1,y1=min(width,l+SIDE),min(height,t+SIDE)
        if x1>x0 and y1>y0:
            windows[k,y0-t:y1-t,x0-l:x1-l]=ink[y0:y1,x0:x1]
    data.update(pixels=windows,spacing=np.full(len(xy),8/scale,np.float32))
    return data


def conv(c1,c2,stride=2):
    return nn.Sequential(nn.Conv2d(c1,c2,3,stride,1,bias=False),nn.GroupNorm(4,c2),nn.SiLU())


class Glimpse(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.p3=nn.Sequential(conv(1,8),conv(8,16),conv(16,24))
        self.p4=conv(24,24)
        self.p5=conv(24,24)
        self.embed=nn.Sequential(nn.Linear(80+sum(DIM.values())+7+2,48),nn.SiLU(),nn.Linear(48,32))
        self.attribute=nn.Embedding(3,32)
        self.controller=nn.Linear(32,7)
        self.keys=nn.Linear(24,32)
        self.values=nn.Linear(24,32)
        self.combine=nn.Sequential(nn.Linear(64,64),nn.SiLU())
        self.deltas=nn.ModuleList(nn.Linear(64,k) for k in SIZES)
        self.gates=nn.ModuleList(nn.Linear(64+k,1) for k in SIZES)
        for head in self.deltas:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        gy,gx=torch.meshgrid(torch.linspace(-1,1,5),torch.linspace(-1,1,5),indexing="ij")
        self.register_buffer("grid",torch.stack([gx,gy],-1))

    def forward(self,d):
        attrs=dict(zip(DIM,d["logits"].split(list(DIM.values()),1)))
        entropy=[]
        for z in attrs.values():
            logp=z.log_softmax(1)
            entropy.append(-(logp.exp()*logp).sum(1))
        context=self.embed(torch.cat([d["hidden"],d["logits"],torch.stack(entropy,1),
                                     d["xy"][:,1:2]/64-1,d["spacing"][:,None]/24],1))
        q=context[:,None,:]+self.attribute.weight[None]
        if self.mode not in ("attribute","gated"):
            q=q.mean(1,keepdim=True).expand(-1,3,-1)
        opts=self.controller(q)
        dynamic=self.mode in ("adaptive","attribute","gated")
        center=.6*opts[:,:,:2].tanh() if dynamic else torch.zeros_like(opts[:,:,:2])
        radius=.18+.74*opts[:,:,2:4].sigmoid() if dynamic else torch.full_like(center,.58)
        grid=center[:,:,None,None]+radius[:,:,None,None]*self.grid
        pixels=d["pixels"][:,None].float()/255
        if self.mode=="normalized":
            # Matched information-loss control: low-pass/downsample to eight
            # pixels per staff space, then restore the same native crop extent.
            sizes=(SIDE*8/d["spacing"]).round().clamp(8,SIDE).int()
            reduced=torch.empty_like(pixels)
            for size in sizes.unique().tolist():
                mask=sizes==size
                low=F.interpolate(pixels[mask],size=(size,size),mode="bilinear",align_corners=False,antialias=True)
                reduced[mask]=F.interpolate(low,size=(SIDE,SIDE),mode="bilinear",align_corners=False)
            pixels=reduced
        p3=self.p3(pixels)
        p4=self.p4(p3)
        pyramids=(p3,p4,self.p5(p4))
        reads=[]
        for p in pyramids:
            reads.append(F.grid_sample(p,grid.flatten(1,2),align_corners=False).reshape(len(q),24,3,25).permute(0,2,3,1))
        tokens=torch.stack(reads,2)
        if self.mode in ("fixed","normalized"):
            weights=torch.ones_like(tokens[...,:1])/25
        else:
            weights=((self.keys(tokens)*q[:,:,None,None]).sum(-1,keepdim=True)/32**.5).softmax(3)
        level=opts[:,:,4:].softmax(-1) if dynamic else torch.ones_like(opts[:,:,4:])/3
        evidence=((weights*self.values(tokens)).sum(3)*level[...,None]).sum(2)
        features=self.combine(torch.cat([evidence,q],-1))
        neutral=torch.zeros((len(q),5),device=q.device)
        neutral[:,2]=1.
        base=[attrs["alter"],attrs["clef"],neutral,attrs["typ"],attrs["dots"]]
        updated=[]
        for j,r in enumerate((0,0,0,1,2)):
            correction=self.deltas[j](features[:,r])
            if self.mode=="gated":
                disagreement=(base[j]+correction).softmax(1)-base[j].softmax(1)
                correction=correction*self.gates[j](torch.cat([features[:,r],disagreement],1)).sigmoid()
            updated.append(base[j]+correction)
        return base,updated


def decode(d,heads):
    attrs=d["attrs"].clone()
    for j,col in [(0,4),(1,5),(3,1),(4,2)]:
        attrs[:,col]=heads[j].argmax(1)
    shift=heads[2].argmax(1)-2
    return attrs.cpu().numpy(),shift.cpu().numpy()


def event_value(row,y,shift):
    return attrs_to_event(row,int(y)-4*int(shift))


class NativeReader:
    def __init__(self,mode):
        self.nets={}
        for domain in ("print","hand"):
            c=torch.load(DEST/f"{domain}_{mode}.pt",weights_only=True,map_location="cuda")
            net=Glimpse(mode).cuda().eval()
            net.load_state_dict(c["weights"])
            self.nets[domain]=(net,c["strength"])

    def strip(self,model,im,memory,threshold,ink,geometry,scanned):
        data=acquire(model,im,memory,threshold,ink,geometry)
        net,strength=self.nets["hand" if scanned else "print"]
        result=[]
        for start in range(0,len(data["xy"]),96):
            d={k:torch.as_tensor(v[start:start+96],device="cuda") for k,v in data.items()}
            old,new=net(d)
            row,shift=decode(d,[a+(b-a)*strength for a,b in zip(old,new)])
            for i,(x,y) in enumerate(data["xy"][start:start+96]):
                p,duration=event_value(row[i],y,shift[i])
                result.append((float(data["confidence"][start+i]),p,duration,int(x),int(y),row[i].tolist()))
        return result
