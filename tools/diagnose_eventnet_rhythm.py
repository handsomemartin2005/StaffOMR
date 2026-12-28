"""Directional ablation on development predictions. No further learning.

The first two panels motivated these diagnostics. Decisions for dev120 are
fixed before loading that panel. No test predictions enter this analysis.
"""
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from acl_cohorts import D, ROOT, load, save, sha
from eventnet_dual_dev import DEV, MODELS, OUT, baseline
from eventnet_dual_rhythm import MODEL, PROTOCOL, derive, marks, revise, strips
from eventnet_rhythm_holdout import SPEC
from score_eventnet_dual import sc, totals, csv_rows
from score_eventnet_rhythm import values

RULES = ("base", "rhythm", "remove", "add", "guard")
PARTS = ("dev30", "dev70", "dev120")


def components(im):
    _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(im>96))
    for x,y,w,h,n in stats[1:]:
        if 5<=w<=9 and 8<=h<=12 and 15<=n<=45:
            crop = cv2.resize(im[y:y+h,x:x+w], (10,14),interpolation=cv2.INTER_LINEAR)
            u = crop.astype(np.float32).ravel()
            u -= u.mean()
            yield x+w/2,y+h/2,u/max(float(np.linalg.norm(u)),1e-6)


def template(support):
    m = load(D/"manifest.json")
    candidates = []
    for i in support:
        r = m["rows"][i]
        xml = ROOT/r["reference"]
        cache = ROOT/r["cache"]
        assert not r["test"] and sha(xml)==r["reference_sha256"] and sha(cache)==r["cache_sha256"]
        notes = ET.parse(xml).findall("part/measure/note")
        with np.load(cache) as z:
            images = [(z[f"im{j}"],None) for j in range(len(z.files)//2)]
            mapping = []
            derive(xml,images,visible_only=True,note_indices=mapping)
            for j,(im,_) in enumerate(images):
                u = marks(notes,mapping[j],z[f"labels{j}"])
                if u:
                    candidates.extend(vec for x,y,vec in components(im)
                                      if abs(y-64)>19 and min(abs(x-v) for v in u)<6)
    # Choose a representative glyph near the conditional median of the crops.
    matrix = np.stack(candidates)
    center = int(np.argmax(np.median(matrix@matrix.T,axis=1)))
    return matrix[center],len(matrix)


def decisions(change, near):
    add = change[3]=="1/3"
    assert {change[2],change[3]}=={"1/2","1/3"}
    return dict(base=False, rhythm=True, remove=not add, add=add, guard=add==near)


def summarize(arm, panel, blocks):
    table,detail = [],[]
    for rule in RULES:
        groups = blocks[rule]
        total = totals(list(groups.values()))
        summary = dict(panel=panel,arm=arm,method=rule,pages=len(groups),**total)
        for k in ("gold_third","pred_third","hits_third","added","removed"):
            summary[k]=sum(v[k] for v in groups.values())
        summary["negative_pages"]=sum(not v["gold_third"] for v in groups.values())
        summary["false_on_negative"]=sum(v["pred_third"] for v in groups.values() if not v["gold_third"])
        gaps = defaultdict(int)
        for pg,v in groups.items():
            ref = blocks["base"][pg]
            assert all(v[k]==ref[k] for k in ("predicted","reference","pitch_matches","inputs","tokens"))
            diff = v["matches"]-ref["matches"]
            gaps[pg.split("/")[1]]+=diff
            detail.append(dict(panel=panel,arm=arm,method=rule,page=pg,**totals([v]),
                               difference=diff,**{k:v[k] for k in ("added","removed","gold_third",
                                                                 "pred_third","hits_third")}))
        summary.update(works=len(gaps),work_wins=sum(d>0 for d in gaps.values()),
                       work_ties=sum(d==0 for d in gaps.values()),work_losses=sum(d<0 for d in gaps.values()))
        table.append(summary)
        print(arm,panel,rule,*[round(summary[k],3) for k in
              ("event_f1","duration_f1","ser","hits_third","false_on_negative","added","removed")],flush=True)
    return table,detail


def run():
    cv2.setNumThreads(1)
    dev=load(DEV)
    later=load(SPEC)
    assert later["dev"]==sha(DEV) and later["rhythm"]==sha(PROTOCOL)
    assert later["decision"]==sha(Path(__file__)) and later["checkpoint"]==sha(MODEL)
    dev["dev120"]=later["rows"]
    prototype,count=template(dev["support"])
    print("Support glyph candidates",count,flush=True)
    cfg=dict(development=sha(DEV), last=sha(SPEC), code=sha(Path(__file__)), base=sha(PROTOCOL),
             scorer=sha(ROOT/"tools/score_eventnet_rhythm.py"), rules=list(RULES),
             candidates=count, correlation=.85, horizontal=42, vertical=72)
    earlier={(r["panel"],r["arm"],r["method"]):r for r in csv_rows(OUT/"scores.csv")}
    all_rows,all_pages = [],[]
    for panel in PARTS:
        members=dev[panel]
        locations={}
        for r in members:
            assert r["panel"]==panel
            assert sha(ROOT/r["image"])==r["image_sha256"] and sha(ROOT/r["reference"])==r["reference_sha256"]
            assert sha((ROOT/r["reference"]).with_suffix(".lmx"))==r["lmx_sha256"]
            sc.R[r["id"]]=r
            for j,(im,_) in enumerate(strips(ROOT/r["image"],True,False,True)):
                locations[r["id"],j]=[(x,y) for x,y,v in components(im) if v@prototype>=cfg["correlation"]]
        for arm in MODELS:
            path=OUT/panel/arm
            source=path/"hvsm4.json" if panel=="dev120" else baseline(panel,arm)
            log=load(path/"edits.json")
            assert log["source"]==sha(source) and log["model"]==sha(MODEL)
            inputs=load(source)
            assert set(inputs)=={r["id"] for r in members}
            edits=defaultdict(list)
            for change in log["edits"]:
                edits[change[0]].append(change)
            blocks={k:defaultdict(Counter) for k in RULES}
            for r in members:
                i=r["id"]
                original=inputs[i]
                selected={k:[] for k in RULES}
                for v in edits[i]:
                    _,n,a,b,p=v
                    e=original[n]
                    assert e[2]==a and revise(e,p)[2]==b
                    near=any(abs(x-e[4])<=cfg["horizontal"] and abs(y-e[5])<=cfg["vertical"]
                             for x,y in locations[i,e[3]])
                    for k,take in decisions(v,near).items():
                        if take:
                            selected[k].append((n,p))
                cache={}
                for k,changes in selected.items():
                    signature=tuple(changes)
                    if signature not in cache:
                        updated=list(original)
                        for n,p in changes:
                            updated[n]=revise(original[n],p)
                        v=values(i,updated)
                        v.update(added=sum(updated[n][2]=="1/3" for n,_ in changes),
                                 removed=sum(updated[n][2]=="1/2" for n,_ in changes))
                        cache[signature]=v
                    blocks[k][r["page"]].update(cache[signature])
            part,details=summarize(arm,panel,blocks)
            for item in part:
                if (panel,arm,item["method"]) in earlier:
                    old=earlier[panel,arm,item["method"]]
                    assert all(float(old[k])==item[k] for k in item if k not in ("arm","panel","method"))
            all_rows.extend(part)
            all_pages.extend(details)
    assert len(all_rows)==30 and len(all_pages)==3750
    sc.table(OUT/"directions.csv",all_rows)
    sc.table(OUT/"directions_pages.csv",all_pages)
    save(OUT/"directions.json",dict(**cfg, scores=sha(OUT/"directions.csv"),pages=sha(OUT/"directions_pages.csv")))


if __name__=="__main__":
    run()
