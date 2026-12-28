"""Inputs, independent decoder and selector for actual subthreshold staff-query peaks."""
import cv2
import numpy as np
import torch
from torch import nn
from staff_query_data import OUT, native_staff_image
from staff_query_model import DIM, predict_strip, attrs_to_event

DEST = OUT/"weak_peak"
SIZES = [*DIM.values(), 5]
INPUTS = ("detail","wide","hidden","header","geometry")


def inputs(model, im, mem, threshold, raw, transform, staff, nstaff, labels=None, *, candidates=None):
    centers=None if labels is None else labels[:,:2]
    d = candidates
    if d is None:
        native = native_staff_image(raw, im.shape, transform) if model.original_staff_pixels else None
        d = predict_strip(model, im, mem, feature_threshold=.0, anchor_xy=centers, native_image=native)
    xy=d["xy"]
    score=d["confidence"]
    high=score>=threshold
    old=d["attrs"].astype(np.int8)
    hidden=d["hidden"]
    if centers is not None:
        xy=np.concatenate([xy,d["anchor_xy"]])
        hidden=np.concatenate([hidden,d["anchor_hidden"]])
    n=len(xy)
    left,mid,scale,warp=transform
    detail=np.zeros((n,24,24),np.uint8)
    wide=np.zeros((n,32,32),np.uint8)
    # Sample in batches with a shared remap so borders use zero ink.
    for dst,src,span,native in [(detail,raw,20,True),(wide,im,80,False)]:
        axis=(np.arange(dst.shape[1],dtype=np.float32)+.5)/dst.shape[1]-.5
        dx,dy=np.meshgrid(axis*span,axis*span)
        for start in range(0,n,128):
            chunk=xy[start:start+128]
            xx=(chunk[:,0,None,None]+dx).astype(np.float32)
            yy=(chunk[:,1,None,None]+dy).astype(np.float32)
            if native:
                shifts=0 if warp is None else np.interp(xx,np.arange(len(warp)),warp)
                yy=(mid+(yy+shifts-64)/scale).astype(np.float32)
                xx=(left+xx/scale).astype(np.float32)
            dst[start:start+len(chunk)]=cv2.remap(src,xx.reshape(-1,len(axis)),yy.reshape(-1,len(axis)),
                                               cv2.INTER_LINEAR).reshape(-1,len(axis),len(axis))
    position=np.column_stack([xy[:,0]/im.shape[1],(xy[:,1]-64)/32,np.full(n,staff/max(1,nstaff)),
                              np.full(n,8/scale/24)]).astype(np.float32)
    relation=np.ones((n,3),np.float32)*3
    if high.any():
        delta=(xy[:,None,:]-d["xy"][None,high,:])/np.array([12,4])
        dist=np.linalg.norm(delta,axis=2)
        nearest=dist.argmin(1)
        relation[:,:2]=delta[np.arange(n),nearest].clip(-3,3)
        relation[:,2]=dist.min(1).clip(0,3)
    result = dict(detail=detail,wide=wide,hidden=hidden.astype(np.float16),
                header=np.repeat(mem.mean(1).cpu().numpy().astype(np.float16),n,axis=0),
                geometry=position,relation=relation,xy=xy.astype(np.int16),
                score=np.pad(score,(0,n-len(score))),old=np.pad(old,((0,n-len(old)),(0,0))),
                kind=np.r_[high.astype(np.int8),np.full(n-len(high),2,np.int8)])
    if "joint_pitch" in d:
        result["joint_pitch"] = d["joint_pitch"]
        result["event_logits"] = d["logits"]
    return result


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        def cnn():
            return nn.Sequential(nn.Conv2d(1,12,3,2,1),nn.SiLU(),nn.Conv2d(12,24,3,2,1),nn.SiLU(),
                                 nn.AdaptiveAvgPool2d((3,3)),nn.Flatten())
        self.detail=cnn()
        self.wide=cnn()
        self.header=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,32),nn.SiLU())
        self.read=nn.Sequential(nn.Linear(432+80+32+4,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.attrs=nn.Linear(96,sum(SIZES))
        self.select=nn.Sequential(nn.Linear(100,48),nn.SiLU(),nn.Linear(48,3))

    def forward(self,d):
        z=self.read(torch.cat([self.detail(d["detail"][:,None].float()/255),self.wide(d["wide"][:,None].float()/255),
                               d["hidden"].float(),self.header(d["header"].float()),d["geometry"].float()],1))
        heads=self.attrs(z).split(SIZES,1)
        state=self.select(torch.cat([z,d["relation"],d["score"][:,None]],1))
        return z,heads,state


def quality_features(z,heads,state,d):
    return torch.cat([z,state.softmax(1),*[a.softmax(1) for a in heads],d["relation"],d["score"][:,None]],1)


def tokens(rows,xy):
    events=[]
    for row,(_,y) in zip(rows,xy):
        p,d=attrs_to_event(row[:7],int(y)+(int(row[7])-2)*4)
        events.append((p,str(d)))
    return events

class WeakReader:
    def __init__(self,base):
        self.base=base
        self.networks={}
        self.accidental=None
        for domain in ("hand","print"):
            ck=torch.load(DEST/f"{domain}.pt",map_location="cuda",weights_only=True)
            net=Branch().cuda().eval()
            net.load_state_dict(ck["net"])
            head=nn.Linear(ck["mean"].numel(),1).cuda().eval()
            head.load_state_dict(ck["quality"])
            self.networks[domain]=(net,head,ck)

    @torch.inference_mode()
    def predict_modes(self,image,modes=("full",)):
        from staff_query_glimpse import original_ink
        from staff_query_data import strips
        gray=cv2.imread(str(image),0)
        scan=self.base.hand is not None and np.percentile(gray,75)<245
        model,threshold=(self.base.hand,self.base.hand_threshold) if scan else (self.base.model,self.base.threshold)
        net,quality,ck=self.networks["hand" if scan else "print"]
        use_accidental=any(m in ("accidental","audit_alter") for m in modes)
        if use_accidental and self.accidental is None:
            from staff_query_accidental import AccidentalReader
            self.accidental=AccidentalReader()
        sections=strips(image,True,scan,with_warp=True)
        out={k:[] for k in modes}
        if not sections:
            return out
        raw=original_ink(gray)
        mem=self.base.header([im for im,g in sections])
        for j,(im,g) in enumerate(sections):
            d=inputs(model,im,mem[j:j+1],threshold,raw,g,j+1,len(sections))
            low=np.flatnonzero(d["kind"]==0)
            selected={};decoded={};alters={}
            for part in range(0,len(low),256):
                idx=low[part:part+256]
                batch={k:torch.as_tensor(d[k][idx],device="cuda") for k in (*INPUTS,"relation","score")}
                z,heads,state=net(batch)
                q=quality((quality_features(z,heads,state,batch)-ck["mean"])/ck["scale"])[:,0].sigmoid()
                values=torch.stack([a.argmax(1) for a in heads],1).tolist()
                if use_accidental:
                    from staff_query_model import CLEF_BASES
                    old=d["old"][idx]
                    letter=(np.asarray(CLEF_BASES)[old[:,5]]+(80-d["xy"][idx,1])//4)%7
                    a=self.accidental.predict(d,idx,torch.as_tensor(letter,device="cuda"),"hand" if scan else "print",
                                              torch.as_tensor(old[:,4],device="cuda"))
                    alters.update(zip(idx,a.tolist()))
                for i,row,sel,quality_score in zip(idx,values,state.softmax(1)[:,2].tolist(),q.tolist()):
                    selected[i]=(sel,quality_score)
                    decoded[i]=row
            for i,(x,y) in enumerate(d["xy"]):
                high=d["kind"][i]==1
                for mode in modes:
                    if not high and (mode=="base" or (mode in ("select","accidental") and selected[i][0]<ck["select"]) or
                                     (mode=="full" and selected[i][1]<ck["full"])):
                        continue
                    score=float(d["score"][i])
                    row=d["old"][i].tolist()
                    pitch_y=int(y)
                    if not high and mode in ("accidental","audit_alter") and not row[0]:
                        row[4]=alters[i]
                    if not high and mode=="accidental":
                        score=selected[i][0]
                    if not high and mode in ("full","select","inspect"):
                        score=selected[i][int(mode!="select")]
                        if mode!="select":
                            row=decoded[i][:7]
                            pitch_y+=4*(decoded[i][7]-2)
                    p,duration=attrs_to_event(row,pitch_y)
                    left,mid,scale,warp=g
                    offset=float(warp[x]) if not high and warp is not None else 0.
                    e=dict(staff=j+1,x=int(x),y=int(y),source_x=x/scale+left,source_y=(y+offset-64)/scale+mid,
                           pitch=p,duration=str(duration),confidence=score,attributes=row)
                    if not high:
                        e["peak_confidence"]=float(d["score"][i])
                    out[mode].append(e)
        return out
