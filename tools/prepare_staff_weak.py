"""Build source supervision with instance matching before attribute comparison."""
import json
from collections import Counter
from xml.etree import ElementTree as ET
import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from staff_query_data import ROOT,OUT,CORPUS,split,strips,derive,save
from staff_query_hand import read_page
from staff_query_glimpse import original_ink
from staff_query_evaluate import Transcriber
from staff_query_model import CLEF_BASES
from staff_query_weak import DEST,inputs


def assign(d,labels,complete,protected):
    xy=d["xy"]
    state=np.full(len(xy),-1,np.int8)
    owner=np.full(len(xy),-1,int)
    dist=np.abs(xy[:,None,:]-labels[None,:,:2])
    valid=(dist[:,:,0]<=8)&(dist[:,:,1]<=4)
    cost=np.hypot(dist[:,:,0]/8,dist[:,:,1]/4)
    covered=set()
    for kind in (1,0):
        peaks=np.flatnonzero(d["kind"]==kind)
        ids=np.array(sorted(set(range(len(labels)))-covered),int)
        if len(peaks) and len(ids):
            eligible=valid[np.ix_(peaks,ids)]
            matrix=np.where(eligible,cost[np.ix_(peaks,ids)],1e6)
            i,j=linear_sum_assignment(matrix)
            ok=eligible[i,j]
            for pi,lj in zip(peaks[i[ok]],ids[j[ok]]):
                covered.add(lj)
                # Near ties among instances are unsafe for both state and attribute supervision.
                if np.sum(valid[pi]&(abs(cost[pi]-cost[pi,lj])<.18))>1:
                    continue
                state[pi]=2 if kind==0 else 1
                owner[pi]=lj
        if kind==1:
            base_covered=set(covered)
    for i in np.flatnonzero((d["kind"]==0)&(owner<0)):
        near=np.flatnonzero(valid[i])
        if len(near)==1 and near[0] in covered:
            state[i]=1
            owner[i]=near[0]
        elif not len(near) and complete and abs(xy[i,1]-64)<=40:
            if not len(protected) or not ((np.abs(protected-xy[i])<=[13,7]).all(1)).any():
                state[i]=0
    anchors=np.flatnonzero(d["kind"]==2)
    owner[anchors]=np.arange(len(labels))
    target=np.full((len(xy),8),-1,np.int8)
    active=owner>=0
    g=labels[owner[active]]
    target[active]=np.column_stack([g[:,2:7], [CLEF_BASES.index(b) if b in CLEF_BASES else -1 for b in g[:,7]],
                         g[:,9],np.rint((g[:,1]-xy[active,1])/4).clip(-2,2)+2])
    d.update(target=target,state=state)


def pages(domain,name):
    if domain=="hand":
        data=ROOT/"data/muscima_pp"
        path=data/"MUSCIMA-pp_v2.0/v2.0/data/annotations"/(name+".xml")
        sec=read_page(path,with_geometry=True)
        raw=cv2.imread(str(data/"CVC_MUSCIMA_PP_Annotated-Images/fulls"/(name+".png")),0)
        nodes=ET.parse(path).getroot()
        centers=np.array([(float(n.findtext("Left"))+float(n.findtext("Width"))/2,
                           float(n.findtext("Top"))+float(n.findtext("Height"))/2) for n in nodes
                          if n.findtext("ClassName").startswith(("rest","notehead"))]).reshape(-1,2)
        return raw,[(im,g,y,True,(centers-[g[0],g[1]])*g[2]+[0,64]) for _,_,im,y,g in sec]
    path=CORPUS/(name+".musicxml")
    staffs=strips(path.with_suffix(".png"),with_warp=True)
    ys=derive(path,staffs,visible_only=True)
    wanted=Counter(int(n.findtext("staff","1")) for n in ET.parse(path).findall(".//part/measure/note")
                   if n.get("print-object")!="no" and (n.find("rest") is not None or n.find("pitch") is not None))
    truth=[]
    for (_,g),y in zip(staffs,ys):
        coords=np.asarray(y).reshape(-1,10)[:,:2]
        truth.extend((coords-[0,64])/g[2]+[g[0],g[1]])
    centers=np.asarray(truth).reshape(-1,2)
    return original_ink(cv2.imread(str(path.with_suffix(".png")),0)),[
        (im,g,y,len(y)==wanted[i+1],(centers-[g[0],g[1]])*g[2]+[0,64]) for i,((im,g),y) in enumerate(zip(staffs,ys))]


def prepare():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    trans=Transcriber()
    sets={}
    for domain in ("hand","print"):
        src=json.loads((OUT/"hand_split.json").read_text()) if domain=="hand" else split()
        dv=src["validation"]
        if domain=="hand":
            calib=[n for n in dv if n.split("_")[2] in ("N-18","N-15")]
        else:
            works=sorted({n.split("/")[1] for n in dv})
            calib=[n for n in dv if n.split("/")[1] in works[::2]]
        sets[domain]=dict(train=src["train"],calib=calib,dev=[n for n in dv if n not in calib])
    save(DEST/"source_split.json",sets)
    for domain,groups in sets.items():
        model,thr=(trans.hand,trans.hand_threshold) if domain=="hand" else (trans.model,trans.threshold)
        for group,names in groups.items():
            folder=DEST/"cache"/domain/group
            folder.mkdir(parents=True,exist_ok=True)
            for idx,name in enumerate(names):
                path=folder/f"{idx:04}.npz"
                if path.exists():
                    continue
                raw,sections=pages(domain,name)
                rows=[]
                if sections:
                    mem=trans.header([s[0] for s in sections])
                    for j,(im,g,y,complete,protected) in enumerate(sections):
                        labels=np.asarray(y,np.float32).reshape(-1,10)
                        d=inputs(model,im,mem[j:j+1],thr,raw,g,j+1,len(sections),labels)
                        assign(d,labels,complete,protected)
                        rows.append(d)
                data={k:np.concatenate([r[k] for r in rows]) for k in rows[0]} if rows else {}
                tmp=path.with_suffix(".tmp.npz")
                np.savez(tmp,**data)
                tmp.replace(path)
                if idx%100==0:
                    print(domain,group,idx,len(names),flush=True)

if __name__=="__main__":
    prepare()
