"""Fine-tune on handwritten symbols with inferred event labels; split by writer and score."""
import json
from collections import Counter
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import torch

from staff_query_data import OUT,ROOT,SPACE,MID,HEIGHT,save
from staff_query_model import EventNet,Headers,attrs_to_event,CLEF_BASES,training_batch,loss_for,predict_strip


def read_page(xml,with_geometry=False,*,use_c_line=False):
    page=ET.parse(xml).getroot()
    nodes={int(n.findtext("Id")):n for n in page}
    image=ROOT/"data/muscima_pp/CVC_MUSCIMA_PP_Annotated-Images/fulls"/(xml.stem+".png")
    ink=cv2.imread(str(image),0)
    items=[]
    def kind(n):
        return n.findtext("ClassName")
    def links(n,tag):
        return [nodes[int(i)] for i in n.findtext(tag,"").split()]
    def center(n):
        return (int(n.findtext("Left"))+int(n.findtext("Width"))/2,
                int(n.findtext("Top"))+int(n.findtext("Height"))/2)
    for staff in (v for v in nodes.values() if kind(v)=="staff"):
        lines=sorted(center(n)[1] for n in links(staff,"Outlinks") if kind(n)=="staffLine")
        if len(lines)!=5 or lines[4]<=lines[0]:
            continue
        middle=np.mean(lines)
        scale=SPACE*4/(lines[4]-lines[0])
        left,width=(int(staff.findtext(k)) for k in ("Left","Width"))
        m=np.float32([[scale,0,-left*scale],[0,scale,MID-middle*scale]])
        im=cv2.warpAffine(ink,m,(max(32,round(width*scale)),HEIGHT))
        associated=links(staff,"Inlinks")
        clefs=[]
        for n in associated:
            sign=kind(n)
            if sign in ("gClef","fClef","cClef"):
                cx,cy=center(n)
                base={"gClef":30,"fClef":18,"cClef":24}[sign]
                if use_c_line and sign=="cClef":
                    base=28-2*(4-int(np.argmin(np.abs(np.asarray(lines)-cy))))
                clefs.append((cx,sign,base))
        clefs.sort()
        if not clefs:
            continue
        signatures=[kind(v) for n in associated if kind(n)=="keySignature" for v in links(n,"Outlinks")]
        fifths=signatures.count("accidentalSharp")-signatures.count("accidentalFlat")
        if abs(fifths)>7:
            fifths=0
        rows=[]
        for n in associated:
            cls=kind(n)
            rest=cls.startswith("rest")
            if not rest and not cls.startswith("notehead"):
                continue
            xx,yy=center(n)
            x,y=(xx-left)*scale,MID+(yy-middle)*scale
            if not (0<=x<im.shape[1] and 3<y<HEIGHT-3):
                continue
            _,_,base=max((v for v in clefs if v[0]<=xx),default=clefs[0])
            family=[kind(v) for v in links(n,"Outlinks")]
            if rest:
                typ={"rest64th":0,"rest32nd":1,"rest16th":2,"rest8th":3,"restQuarter":4,"restHalf":5,
                     "restWhole":6,"restDoubleWhole":7}.get(cls)
                if typ is None:
                    continue
            elif "Whole" in cls:
                typ=6
            elif "Half" in cls:
                typ=5
            else:
                flags=[i for k,i in [("8th",1),("16th",2),("32nd",3),("64th",4)]
                       if any("flag" in v and k in v for v in family)]
                typ=max(0,4-max(flags+[family.count("beam")]))
            p=base+round((MID+2*SPACE-y)/(SPACE/2))
            letter="CDEFGAB"[p%7]
            alter=int(letter in "FCGDAEB"[:max(0,fifths)])-int(letter in "BEADGCF"[:max(0,-fifths)])
            for sign,shift in [("accidentalSharp",1),("accidentalFlat",-1),("accidentalNatural",0)]:
                if sign in family:
                    alter=shift
            rows.append([x,y,int(rest),typ,min(3,family.count("augmentationDot")),0,2 if rest else 2+alter,base,
                         fifths,int("Small" in cls)])
        if rows:
            record=(xml.stem,str(len(items)),im,np.float32(rows))
            items.append((*record,(left,middle,scale,None)) if with_geometry else record)
    return items


def validate(model,rows,memory):
    model.eval()
    thresholds=[.08,.12,.18,.25,.35,.5,.65]
    stats=np.zeros((len(thresholds),3))
    for j,(_,_,im,labels) in enumerate(rows):
        gold=Counter(attrs_to_event([rest,typ,dots,ratio,alter,CLEF_BASES.index(base),grace],y)
                     for x,y,rest,typ,dots,ratio,alter,base,key,grace in labels)
        events=predict_strip(model,im,memory[j:j+1])
        for i,threshold in enumerate(thresholds):
            pred=Counter((p,d) for conf,p,d,*_ in events if conf>=threshold)
            stats[i]+=[(pred&gold).total(),pred.total(),gold.total()]
    scores=200*stats[:,0]/(stats[:,1]+stats[:,2])
    idx=scores.argmax()
    return scores[idx],thresholds[idx]


def train():
    torch.manual_seed(632)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    files=sorted((ROOT/"data/muscima_pp/MUSCIMA-pp_v2.0/v2.0/data/annotations").glob("*.xml"))
    # Both the writer and the underlying copied score of a validation page are held out.
    def ids(p):
        pieces=p.stem.split("_")
        return int(pieces[1].split("-")[1]),int(pieces[2].split("-")[1])
    dev=[p for p in files if ids(p)[0]%5==0 and ids(p)[1]%3==0]
    train=[p for p in files if ids(p)[0]%5!=0 and ids(p)[1]%3!=0]
    save(OUT/"hand_split.json",{"train":[p.stem for p in train],"validation":[p.stem for p in dev]})
    tr=[x for f in train for x in read_page(f)]
    val=[x for f in dev for x in read_page(f)]
    h=Headers()
    def embed(rows):
        return torch.cat([h([r[2] for r in rows[i:i+32]]) for i in range(0,len(rows),32)])
    tm,vm=embed(tr),embed(val)
    del h
    rng=np.random.default_rng(632)
    model=EventNet().cuda()
    model.load_state_dict(torch.load(OUT/"best.pt",weights_only=True)["model"])
    opt=torch.optim.AdamW(model.parameters(),lr=.0006)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,800,eta_min=.0001)
    best=-1;log=[]
    for step in range(1,801):
        model.train()
        loss=loss_for(model,training_batch(tr,tm,rng))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();schedule.step()
        if step%100==0:
            score,threshold=validate(model,val,vm)
            log.append(dict(step=step,f1=float(score),threshold=threshold,train_strips=len(tr),val_strips=len(val)))
            if score>best:
                best=score
                torch.save(dict(model=model.state_dict(),threshold=threshold,step=step),OUT/"hand.pt")
            save(OUT/"hand_training.json",log)
            print(log[-1],flush=True)


if __name__=="__main__":
    train()
