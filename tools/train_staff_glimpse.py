"""Train the five native-resolution ablations using source works and writers only."""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from staff_query_data import ROOT,OUT,CORPUS,split,strips,derive,save
from staff_query_model import CLEF_BASES,DIM,attrs_to_event
from staff_query_hand import read_page
from staff_query_evaluate import Transcriber
from staff_query_glimpse import DEST,MODES,Glimpse,acquire,original_ink,decode,event_value


def source_pages(domain,group):
    if domain=="hand":
        names=json.loads((OUT/"hand_split.json").read_text())[group]
        for name in names:
            data=ROOT/"data/muscima_pp"
            pages=read_page(data/"MUSCIMA-pp_v2.0/v2.0/data/annotations"/(name+".xml"),with_geometry=True)
            raw=cv2.imread(str(data/"CVC_MUSCIMA_PP_Annotated-Images/fulls"/(name+".png")),0)
            yield raw,[(im,geometry,labels) for _,_,im,labels,geometry in pages]
    else:
        for name in split()[group]:
            path=CORPUS/(name+".png")
            staffs=strips(path,with_warp=True)
            labels=derive(CORPUS/(name+".musicxml"),staffs)
            if labels:
                yield original_ink(cv2.imread(str(path),0)),[(s,g,y) for (s,g),y in zip(staffs,labels)]


def targets(xy,labels):
    labels=np.asarray(labels,dtype=np.float32).reshape(-1,10)
    truth=np.full((len(xy),5),-1,np.int64)
    if len(xy) and len(labels):
        delta=xy[:,None]-labels[None,:,:2]
        cost=np.linalg.norm(delta,axis=2)
        cost[(np.abs(delta)>8).any(2)]=1e4
        i,j=linear_sum_assignment(cost)
        ok=cost[i,j]<1e4
        i,j=i[ok],j[ok]
        clef=[CLEF_BASES.index(b) if b in CLEF_BASES else -1 for b in labels[j,7]]
        truth[i]=np.stack([labels[j,6],clef,np.rint(delta[i,j,1]/4).clip(-2,2)+2,labels[j,3],labels[j,4]],1)
    return truth


def prepare(base,domain,group):
    cache=DEST/f"dataset_{domain}_{group}.npz"
    if cache.exists():
        with np.load(cache) as records:
            return dict(records)
    samples=[]
    model,threshold=(base.hand,base.hand_threshold) if domain=="hand" else (base.model,base.threshold)
    for raw,sections in source_pages(domain,group):
        if not sections:
            continue
        mem=base.header([im for im,_,_ in sections])
        for i,(im,geometry,labels) in enumerate(sections):
            d=acquire(model,im,mem[i:i+1],threshold,raw,geometry)
            t=targets(d["xy"],labels)
            matched=t[:,3]>=0
            if matched.any():
                sample={k:v[matched] for k,v in d.items()}
                sample["target"]=t[matched]
                samples.append(sample)
    joined={k:np.concatenate([r[k] for r in samples]) for k in samples[0]}
    del samples
    np.savez(cache,**joined)
    print("cached",domain,group,len(joined["xy"]),flush=True)
    return joined


def fit_loss(old,new,target):
    loss=0
    for j,w in enumerate([.7,.7,.5,1.,.55]):
        good=target[:,j]>=0
        initial,pred,label=old[j][good],new[j][good],target[good,j]
        if not len(label):
            continue
        loss+=w*F.cross_entropy(pred,label)
        preserve=initial.argmax(1)==label
        if preserve.any():
            loss+=.10*F.kl_div(pred[preserve].log_softmax(1),initial[preserve].softmax(1),reduction="batchmean")
    return loss


@torch.inference_mode()
def validation(net,data):
    net.eval()
    stats=Counter()
    for i in range(0,len(data["xy"]),96):
        d={k:torch.as_tensor(v[i:i+96],device="cuda") for k,v in data.items()}
        old,new=net(d)
        truth=d["target"]
        eligible=(truth>=0).all(1)
        for strength in [.25,.5,1.]:
            outputs=[(a+strength*(b-a)).argmax(1) for a,b in zip(old,new)]
            joint=(torch.stack(outputs,1)==truth).all(1)
            stats[strength]+=int((joint&eligible).sum())
    return max((hits,-strength) for strength,hits in stats.items())


def train(mode,domain,data,dev,steps):
    torch.manual_seed(9187)
    rng=np.random.default_rng(9187)
    net=Glimpse(mode).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0012)
    best=-1
    log=[]
    for step in range(1,steps+1):
        idx=rng.integers(len(data["xy"]),size=80)
        d={k:torch.as_tensor(v[idx],device="cuda") for k,v in data.items()}
        net.train()
        p=d["pixels"][:,None].float()
        if domain=="hand":
            # Vary paper contrast, pen thickness and softness on source pages.
            if rng.random()<.45:
                p=F.max_pool2d(p,3,1,1) if rng.random()<.5 else -F.max_pool2d(-p,3,1,1)
            if rng.random()<.5:
                p=F.avg_pool2d(p,3,1,1)
        d["pixels"]=(p[:,0]*rng.uniform(.65,1.2)+torch.randn_like(p[:,0])*4).clamp(0,255)
        old,new=net(d)
        loss=fit_loss(old,new,d["target"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        if step%100==0 or step==steps:
            hits,negative=validation(net,dev)
            strength=-negative
            log.append(dict(step=step,correct_attributes=hits,strength=strength))
            if hits>best:
                best=hits
                torch.save(dict(weights=net.state_dict(),strength=strength,step=step),DEST/f"{domain}_{mode}.pt")
    save(DEST/f"{domain}_{mode}_training.json",log)
    print("trained",domain,mode,best,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=400)
    parser.add_argument("--domains",nargs="+",default=["hand","print"])
    parser.add_argument("--modes",nargs="+",default=["normalized",*MODES],choices=["normalized",*MODES])
    args=parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    base=Transcriber()
    for domain in args.domains:
        dev=prepare(base,domain,"validation")
        data=prepare(base,domain,"train")
        for mode in args.modes:
            train(mode,domain,data,dev,args.steps)
        del data,dev
