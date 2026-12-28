"""Evaluate the frozen four readouts on the persistent ten-page panel and historical diagnostics."""
import argparse,json,re
from collections import Counter,defaultdict
from fractions import Fraction
import cv2
import numpy as np
import torch
from staff_query_model import attrs_to_event,CLEF_BASES
from staff_query_hand import read_page
from staff_query_data import ROOT,OUT,save,strips
from staff_query_evaluate import Transcriber,score_xml
from staff_full_header import DEST
from staff_header_reader import HeaderReader,MODES
from staff_ten_per_dataset import panel
from rebuttal_metrics import xml_root,musicxml_element_events,kern_events,normalized_kern
from prepare_pitch_audit import read
from score_cycle_evaluate import write_csv


def reference(item):
    path=ROOT/item["reference"];fmt=item["format"];keys=[]
    if fmt=="xml":
        root=xml_root(path);ev=musicxml_element_events(root,implicit_rest=False)
        for part in root.findall("part"):
            first=part.find("measure")
            k=first.findtext("attributes/key/fifths")
            n=int(first.findtext("attributes/staves","1"))
            keys.extend([None if k is None else int(k)]*n)
        return Counter((e.pitch,str(e.duration)) for e in ev),keys
    if fmt=="ekern":
        text=path.read_text(encoding="utf-8-sig")
        text=re.sub(r"(?<!\S)([A-Ga-g]+[#n-]*[LJ]*q)(?!\S)",r"8\1",normalized_kern(text))  # beamed grace notes may omit the reciprocal
        ev,missing=kern_events(text,grace_zero=True)
        if missing:raise ValueError((path,missing))
        line=next((l for l in text.splitlines() if "*k[" in l),"")
        ks=[k.count("#")-k.count("-") for k in re.findall(r'\*k\[([^\]]*)\]',line)]
        # Full pages: use a global key only when explicitly constant across spines and changes.
        allk=[k.count("#")-k.count("-") for k in re.findall(r'\*k\[([^\]]*)\]',text)]
        return Counter((e.pitch,str(e.duration)) for e in ev),([ks[0]] if ks and len(set(allk))==1 else [])
    if fmt=="muscima":
        c=Counter()
        for _,_,_,labels in read_page(path):
            keys.append(int(labels[0,8]))
            for x,y,r,t,d,q,a,base,k,grace in labels:
                p,du=attrs_to_event([r,t,d,q,a,CLEF_BASES.index(base),grace],y);c[p,str(du)]+=1
        return c,keys
    return None,[]


def symbol_keys(item,headers):
    anns=json.loads((ROOT/item["reference"]).read_text())
    true=sorted([a for a in anns if a["label"]=="staff"],key=lambda a:a["bbox"][1])
    if not true:return []
    _,secs=zip(*strips(ROOT/item["image"],True,False,with_warp=True)) if headers else ([],[])
    keys=[]
    for g in secs:
        mid=g[1]
        matches=[a["bbox"] for a in true if a["bbox"][1]<=mid<=a["bbox"][3]]
        if len(matches)!=1:keys.append(None);continue
        x,y,X,Y=matches[0]
        signs=[a["label"] for a in anns if a["label"] in ("keyFlat","keySharp","keyNatural") and
               y-(Y-y)/2<=(a["bbox"][1]+a["bbox"][3])/2<=Y+(Y-y)/2 and x<=a["bbox"][0]<=x+.25*(X-x)]
        keys.append(None if "keyNatural" in signs or len(signs)>7 else signs.count("keySharp")-signs.count("keyFlat"))
    return keys


def flat(p):
    return None if p=="R" else int(p[1:p.index("@")])


def counts(gold,ev,old):
    pred=Counter((e["pitch"],e["duration"]) for e in ev)
    def pitches(h):
        out=Counter()
        for (p,d),v in h.items():out[p]+=v
        return out
    gp=pitches(gold);pp=pitches(pred);over=gp&pp
    d=dict(gold=gold.total(),pred=pred.total(),joint=(gold&pred).total(),pitch=over.total(),
           retained=(gold&pred&old).total(),base_tp=(gold&old).total())
    for sign,k in [(-1,"flat"),(0,"natural"),(1,"sharp")]:
        keys=[p for p in gp if p!="R" and np.sign(flat(p))==sign]
        d[k+"_n"]=sum(gp[p] for p in keys);d[k+"_tp"]=sum(over[p] for p in keys)
    return d


def run():
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high");cv2.setNumThreads(1)
    rows=panel()
    # Historical ten are a separate diagnostic, never mixed with the permanent panel.
    for p in json.loads((ROOT/"outputs/score_cycle_ten/split.json").read_text())["test"]:
        rows.append(dict(dataset="historical",page=p["name"],items=[dict(image=p["image"],reference=p["reference"],format="xml")]))
    rd=HeaderReader(Transcriber());summ=[];header_rows=[];fixed=[]
    fixed_refs=read(OUT/"weak_peak/fixed_232.csv")
    for row in rows:
        dataset,name=row["dataset"],row["page"]
        totals={m:Counter() for m in MODES}
        all_headers=[];has_gold=True
        for j,item in enumerate(row["items"]):
            path=ROOT/item["image"]
            ev,h=rd.image(path)
            gold,keys=reference(item)
            if item["format"]=="symbols":keys=symbol_keys(item,h)
            if item["format"]=="ekern" and len(keys)==1:keys*=len(h)
            if len(keys)!=len(h):keys=[None]*len(h)
            for i,(v,key) in enumerate(zip(h,keys)):
                header_rows.append(dict(dataset=dataset,page=name,system=j,strip=i+1,gold=key,**v))
            old=Counter((e["pitch"],e["duration"]) for e in ev["base"] if e["kept"])
            for m in MODES:
                kept=[e for e in ev[m] if e["kept"]]
                assert [(e["staff"],e["x"],e["y"],e["duration"],e["confidence"]) for e in kept]==[(e["staff"],e["x"],e["y"],e["duration"],e["confidence"]) for e in ev["base"] if e["kept"]]
                dest=DEST/"predictions"/dataset/name/f"{j:02}_{m}.musicxml"
                dest.parent.mkdir(parents=True,exist_ok=True)
                score_xml(kept).write(dest,encoding="utf-8",xml_declaration=True)
                check=Counter((e.pitch,str(e.duration)) for e in musicxml_element_events(xml_root(dest),implicit_rest=False))
                assert check==Counter((e["pitch"],e["duration"]) for e in kept)
                if gold is not None:totals[m].update(counts(gold,kept,old))
                else:has_gold=False
                if dataset=="historical":
                    lookup={(e["staff"],e["x"],e["y"]):e for e in ev[m]}
                    for r in fixed_refs:
                        if r["image"]!=name:continue
                        s,t,y,c=map(int,r["weak_cell"].split("."));e=lookup[s,t*192+c*4-32,y*4]
                        assert e["duration"]==r["old_duration"] and (m!="base" or e["pitch"]==r["old_pitch"])
                        fixed.append(dict(image=name,ref=r["ref"],mode=m,gold=r["gold_pitch"],pred=e["pitch"],old=r["old_pitch"],
                                          duration_ok=e["duration"]==r["gold_duration"]))
        for m in MODES:summ.append(dict(dataset=dataset,page=name,mode=m,scorable=int(has_gold),**totals[m]))
        print(dataset,name,len(row["items"]),flush=True)
    def dump(name,rows):
        fields=list(dict.fromkeys(k for r in rows for k in r))
        write_csv(DEST/name,[{k:r.get(k,"") for k in fields} for r in rows])
    dump("pages.csv",summ);dump("headers.csv",header_rows);dump("fixed.csv",fixed)
    sr=[]
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        for m in MODES:
            grp=[r for r in summ if r["dataset"]==ds and r["mode"]==m]
            hs=[r for r in header_rows if r["dataset"]==ds and r["gold"] is not None and m!="base"]
            sums={k:sum(r.get(k,0) for r in grp) for k in ("joint","gold","pred","pitch","retained","base_tp","flat_tp","flat_n","natural_tp","natural_n","sharp_tp","sharp_n")}
            def ratio(a,b):return 100*a/b if b else None
            sr.append(dict(dataset=ds,mode=m,pages=len(grp),**sums,event_f1=ratio(2*sums["joint"],sums["gold"]+sums["pred"]),
                pitch_f1=ratio(2*sums["pitch"],sums["gold"]+sums["pred"]),retention=ratio(sums["retained"],sums["base_tp"]),
                **{k+"_recall":ratio(sums[k+"_tp"],sums[k+"_n"]) for k in ("flat","natural","sharp")},
                keys=len(hs),key_exact=ratio(sum(r[m]==r["gold"] for r in hs),len(hs)),
                key_count=ratio(sum(abs(r[m])==abs(r["gold"]) for r in hs),len(hs)),
                key_direction=ratio(sum(np.sign(r[m])==np.sign(r["gold"]) for r in hs),len(hs))))
    dump("summary.csv",sr)

if __name__=="__main__":run()
