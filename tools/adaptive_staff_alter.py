"""Choose between signature and local spellings on source-trained, bar-bounded visual features."""
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import cv2
import joblib
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingClassifier
from staff_query_repaired import DEST,OUT,CORPUS,RepairedReader
from staff_query_data import ROOT,split,strips
from staff_query_hand import read_page
from staff_query_model import attrs_to_event,CLEF_BASES
from train_repaired_experts import load


def signature(p,key):
    if p=="R":return p
    a=int(p[0] in "FCGDAEB"[:max(0,key)])-int(p[0] in "BEADGCF"[:max(0,-key)])
    return p[0]+str(a)+"@"+p.split("@")[1]


def features(events,keys,sections):
    rows=[]
    for s,(im,_) in enumerate(sections,1):
        cuts=np.flatnonzero((im[48:81]>48).mean(0)>.94)
        # Reset same-spelling history at each visually continuous vertical stroke spanning the staff.
        last={}
        ids=sorted((i for i,e in enumerate(events) if e["staff"]==s and e["pitch"]!="R"),key=lambda i:events[i]["x"])
        for i in ids:
            e=events[i];p=e["pitch"];k=signature(p,keys[s-1]);x,y=e["x"],e["y"]
            bar=int(cuts.searchsorted(x-3))
            name=p[0],p.split("@")[1],bar
            prev=last.get(name)
            if p!=k:
                ink=cv2.getRectSubPix(im,(28,32),(float(x-14),float(y)))
                patch=cv2.resize(ink,(7,8),interpolation=cv2.INTER_AREA).flatten()/255
                other=float(prev is not None and prev[1]==p)
                feat=[keys[s-1],e["confidence"],int(p[1:p.index("@")]),int(k[1:k.index("@")]),(y-64)/32,
                      int(prev is not None),other,min(x-prev[0],160)/160 if prev else 1.]
                rows.append((i,k,np.r_[feat,patch]))
            last[name]=(x,p)
    return rows


@lru_cache(maxsize=1)
def gate():
    return joblib.load(DEST/"gate.joblib")


def apply_gate(events,keys,path,hand):
    sec=strips(path,True,hand,True)
    rows=features(events,keys,sec)
    if rows:
        local=gate().predict(np.stack([f for i,k,f in rows]))
        for (i,k,f),keep in zip(rows,local):
            if not keep:
                events[i]["pitch"]=k
                events[i]["attributes"][4]=int(k[1:k.index("@")])+2
    return events


def truths(name,hand,sections):
    gt=defaultdict(list)
    if hand:
        ann=ROOT/"data/muscima_pp/MUSCIMA-pp_v2.0/v2.0/data/annotations"/(name+".xml")
        for _,_,_,labels,(left,mid,scale,_) in read_page(ann,True):
            if not sections:continue
            s=min(range(len(sections)),key=lambda i:abs(sections[i][1][1]-mid))
            l,m,z,warp=sections[s][1]
            for x,y,r,t,d,q,a,b,key,grace in labels:
                if r or b not in CLEF_BASES:continue
                xp=(left+x/scale-l)*z
                yp=64+(mid+(y-64)/scale-m)*z-(np.interp(xp,np.arange(len(warp)),warp) if warp is not None else 0)
                p,_=attrs_to_event([r,t,d,q,a,CLEF_BASES.index(b),grace],y)
                gt[s+1].append((xp,yp,p))
    else:
        for _,key,_,labels in load([name],True):
            for x,y,r,t,d,q,a,b,k,grace in labels:
                if r or b not in CLEF_BASES:continue
                p,_=attrs_to_event([r,t,d,q,a,CLEF_BASES.index(b),grace],y)
                gt[int(key[2:])+1].append((x,y,p))
    return gt


def samples(rd,name,path,hand):
    events,hs,_=rd.read(path,expert="hand" if hand else "print")
    sections=strips(path,True,hand,True)
    refs=truths(name,hand,sections)
    valid={}
    for s,gs in refs.items():
        idx=[i for i,e in enumerate(events) if e["staff"]==s]
        if not idx:continue
        d=cdist([[events[i]["x"],events[i]["y"]] for i in idx],[[x,y] for x,y,p in gs])
        for ii,j in enumerate(d.argmin(1)):
            if d[ii,j]<=5 and ii==d[:,j].argmin() and np.min(np.delete(d[ii],j),initial=np.inf)>d[ii,j]+.5:
                valid[idx[ii]]=gs[j][2]
    return [(f,int(events[i]["pitch"]==valid[i])) for i,k,f in features(events,[h["C"] for h in hs],sections)
            if i in valid and valid[i] in (k,events[i]["pitch"])]


def train():
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.set_float32_matmul_precision("high")
    rd=RepairedReader()
    sets=split();hs=json.loads((OUT/"hand_split.json").read_bytes())
    manifest=json.loads((OUT/"all_local_test/manifest.json").read_bytes())
    hp={r["sample"]:ROOT/r["image"] for r in manifest if r["dataset"]=="MUSCIMA++"}
    parts={}
    for group in ("train","validation"):
        pages=[(n,CORPUS/(n+".png"),False) for n in sets[group]]+[(n,hp[n],True) for n in hs[group]]
        data=[item for n,p,h in pages for item in samples(rd,n,p,h)]
        parts[group]=(np.stack([f for f,y in data]),np.array([y for f,y in data]))
    x,y=parts["train"];vx,vy=parts["validation"]
    log=[];best=-1
    for leaves in (5,11):
        clf=HistGradientBoostingClassifier(max_leaf_nodes=leaves,max_iter=80,min_samples_leaf=25,l2_regularization=2,random_state=813)
        clf.fit(x,y)
        ok=int((clf.predict(vx)==vy).sum())
        log.append(dict(leaves=leaves,train=len(y),val=len(vy),val_correct=ok,local_correct=int(vy.sum()),key_correct=int((1-vy).sum())))
        if ok>best:
            joblib.dump(clf,DEST/"gate.joblib")
            best=ok
    (DEST/"gate_training.json").write_text(json.dumps(log,indent=2))
    print(log,flush=True)


if __name__=="__main__":train()
