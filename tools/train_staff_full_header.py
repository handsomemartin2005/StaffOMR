"""Fit only the header readout on work-disjoint source splits."""
import json
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from staff_query_data import save
from staff_query_model import CLEF_BASES
from staff_query_weak import DEST as WEAK
from prepare_staff_weak import pages
from staff_header_marks import page_marks,local_marks
from staff_full_header import DEST,TREBLE,BASS,native_crop,fit_canvas,KeyNet,keylog


def dataset(group):
    path=DEST/(group+"_marks.npz")
    if path.is_file():
        with np.load(path) as d:return {k:torch.as_tensor(v,device="cuda") for k,v in d.items()}
    sets=json.loads((WEAK/"source_split.json").read_text())
    rows=[]
    for dom in ("hand","print"):
        for name in sets[dom][group]:
            raw,secs=pages(dom,name)
            marks=page_marks(name) if dom=="hand" else []
            for im,g,labels,_,_ in secs:
                if not len(labels):continue
                labels=np.asarray(labels)
                first=labels[np.argmin(labels[:,0])]
                key=int(first[8]);base=int(first[7])
                if abs(key)>7 or base not in CLEF_BASES:continue
                crop,end=native_crop(raw,im,g)
                img,w=fit_canvas(crop,96,512)
                table=TREBLE if base==30 else BASS if base==18 else {}
                slots=np.full(7,-1,int)
                if key and table:
                    slots[:abs(key)]=np.array(table[np.sign(key)][:abs(key)])+3
                xpos=np.full(7,-1,int)
                for j,(x,_,right) in enumerate(local_marks(marks,g,key,float(first[0]))):
                    if 0<=x and right<=end:
                        xpos[j]=min(63,int(x/end*w/8))
                rows.append((img,w,key,CLEF_BASES.index(base),slots,int(dom=="hand"),end,float(first[0]),xpos))
    data={k:np.stack(v) for k,v in zip(("im","w","key","clef","pos","hand","end","first","xpos"),zip(*rows))}
    np.savez_compressed(path,**data)
    return {k:torch.as_tensor(v,device="cuda") for k,v in data.items()}


def train():
    DEST.mkdir(parents=True,exist_ok=True);torch.manual_seed(8807);torch.set_num_threads(2);cv2.setNumThreads(1)
    tr=dataset("train");dev=dataset("calib")
    net=KeyNet().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0012)
    buckets=[torch.where((tr["key"]==k)&(tr["hand"]==h))[0] for k in range(-7,8) for h in (0,1)]
    buckets=[b for b in buckets if len(b)]
    rng=np.random.default_rng(8807);best=-1;log=[]
    for step in range(1,901):
        ids=torch.cat([b[torch.randint(len(b),(3,),device="cuda")] for b in buckets])
        x=tr["im"][ids].float()
        if rng.random()<.55:x=F.avg_pool2d(x[:,None],3,1,1)[:,0]
        x=(x*rng.uniform(.55,1.4)+torch.randn_like(x)*rng.uniform(0,9)).clamp(0,255)
        s,c,clef,pos,att=net(x,tr["w"][ids]);k=tr["key"][ids];targets=tr["pos"][ids]
        loss=F.cross_entropy(s,k.sign()+1)+F.cross_entropy(c,k.abs())+.45*F.cross_entropy(clef,tr["clef"][ids])
        if (targets>=0).any():loss+=.4*F.cross_entropy(pos.flatten(0,1),targets.flatten(),ignore_index=-1)
        xpos=tr["xpos"][ids]
        if (xpos>=0).any():
            loss+=.35*F.nll_loss(att.transpose(1,2).clamp_min(1e-8).log().reshape(-1,att.shape[1]),xpos.flatten(),ignore_index=-1)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%150==0:
            with torch.inference_mode():
                preds=torch.cat([keylog(net(dev["im"][i:i+32],dev["w"][i:i+32])).argmax(1)-7 for i in range(0,len(dev["im"]),32)])
                score=float(np.mean([float((preds[dev["hand"]==h]==dev["key"][dev["hand"]==h]).float().mean()) for h in (0,1)]))
            log.append(dict(step=step,score=score))
            if score>best:
                best=score;torch.save(dict(weights=net.state_dict(),step=step),DEST/"head.pt")
            print(log[-1],flush=True)
    save(DEST/"training.json",dict(seed=8807,n=len(tr["im"]),validation=len(dev["im"]),history=log))

if __name__=="__main__":train()
