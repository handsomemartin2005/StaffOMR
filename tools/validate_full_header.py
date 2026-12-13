"""Source-held-out header readouts, fixed matched notes, and historical pitch diagnostics."""
from collections import Counter,defaultdict
import json
import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from staff_query_model import attrs_to_event,CLEF_BASES
from staff_query_evaluate import Transcriber,write_csv
from staff_query_data import OUT
from staff_query_weak import DEST as WEAK
from staff_header_reader import HeaderReader,MODES
from prepare_staff_weak import pages
from staff_full_header import DEST


def matches(ev,y):
    remaining=list(range(len(y))); pairs=[]
    for kind in (True,False):
        ids=[i for i,e in enumerate(ev) if e["kept"]==kind]
        if not ids or not remaining:continue
        xy=np.array([[ev[i]["x"],ev[i]["y"]] for i in ids])
        delta=np.abs(xy[:,None]-y[remaining,:2])/[8,4]
        cost=np.where((delta<=1).all(2),np.linalg.norm(delta,axis=2),1e6)
        rr,cc=linear_sum_assignment(cost)
        new=[(ids[i],remaining[j]) for i,j in zip(rr,cc) if cost[i,j]<1e6]
        pairs.extend(new);used={j for i,j in new};remaining=[j for j in remaining if j not in used]
    return pairs


def run():
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high");cv2.setNumThreads(1)
    base=Transcriber();rd=HeaderReader(base)
    split=json.loads((WEAK/"source_split.json").read_text())
    heads=[];notes=[];scores=[]
    for dom,groups in split.items():
        for name in groups["dev"]:
            raw,sections=pages(dom,name)
            if not sections:continue
            model,threshold=(base.hand,base.hand_threshold) if dom=="hand" else (base.model,base.threshold)
            ev,hs=rd.sections([(im,g) for im,g,*_ in sections],raw,model,threshold,dom)
            for j,(_,g,lab,_,_) in enumerate(sections):
                y=np.asarray(lab).reshape(-1,10)
                if not len(y):continue
                k=int(y[np.argmin(y[:,0]),8])
                h=hs[j];heads.append(dict(domain=dom,page=name,staff=j+1,gold=k,**h))
                per={m:[e for e in ev[m] if e["staff"]==j+1] for m in MODES}
                valid=(y[:,5]>=0)&np.isin(y[:,7],CLEF_BASES)
                labels=[]
                for x,yy,r,t,d,q,a,b,key,grace in y[valid]:
                    p,dur=attrs_to_event([r,t,d,q,a,CLEF_BASES.index(b),grace],yy)
                    labels.append((p,str(dur)))
                gold=Counter(labels)
                for m in MODES:
                    predicted=Counter((e["pitch"],e["duration"]) for e in per[m] if e["kept"])
                    scores.append(dict(domain=dom,page=name,staff=j+1,mode=m,pred=predicted.total(),gold=gold.total(),joint=(gold&predicted).total()))
                for i,q in matches(per["base"],y[valid]):
                    p,dur=labels[q];truth=y[valid][q]
                    notes.append(dict(domain=dom,page=name,staff=j+1,kept=per["base"][i]["kept"],key=int(truth[8]),clef=int(truth[7]),
                                     gold=p,duration_ok=dur==per["base"][i]["duration"],**{m:per[m][i]["pitch"] for m in MODES}))
    write_csv(DEST/"validation_headers.csv",heads);write_csv(DEST/"validation_notes.csv",notes)
    write_csv(DEST/"validation_content.csv",scores)
    grouped=[]
    for dim in ("all","key","clef"):
        for dom in split:
            for group in sorted({r.get(dim,"all") for r in notes if r["domain"]==dom}):
                a=[r for r in notes if r["domain"]==dom and r.get(dim,"all")==group and r["gold"]!="R"]
                for m in MODES:
                    d=dict(domain=dom,dimension=dim,group=group,mode=m,n=len(a),pitch=sum(r["gold"]==r[m] for r in a))
                    for tag,sign in [("flat",-1),("natural",0),("sharp",1)]:
                        s=[r for r in a if np.sign(int(r["gold"][1:r["gold"].index("@")]))==sign]
                        d[tag+"_n"]=len(s);d[tag+"_correct"]=sum(r[m]==r["gold"] for r in s)
                    grouped.append(d)
    write_csv(DEST/"validation_groups.csv",grouped)

if __name__=="__main__":run()
