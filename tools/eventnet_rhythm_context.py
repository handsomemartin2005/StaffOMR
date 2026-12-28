"""Development-only 50-page check of onset context in the two staves.

One fit on support. Attribute ratios are labels or decision eligibility only.
Feature extraction sees no durations, tuplets, voices or reference alignment.
The second rule combines context with previously frozen local image edits.
"""
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
import math
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acl_cohorts import D, OL, ROOT, load, save, sha, validate
from eventnet_dual_dev import DEV, OUT as PREV, SEED, MODELS, baseline
from eventnet_dual_rhythm import TRIPLET, EIGHTH, UNCHANGED, eligible, revise, strips
from eventnet_rhythm_holdout import SPEC
from score_eventnet_rhythm import values
from score_eventnet_dual import sc
from summarize_eventnet_dual import (DEV as PARTS, DEV_FIELDS, RAW, metrics, write, rows, index)

OUT = PREV.parent / "rhythm_context"
CHECKPOINT = OUT / "context.pt"
PROTOCOL = OUT / "protocol.json"
WINDOW, BATCH, STEPS = 8, 64, 750
VARIANTS = 4
RULES = ("context", "joint")
# Decouple feature construction from the events used for supervision / editing.
def visible(notes):
    return [(k, int(e[3]), float(e[4]), float(e[5]), int(e[-1][0]),
             int(e[-1][1]), int(e[-1][2]), int(e[-1][-1])) for k,e in enumerate(notes)]


def summarize(col):
    notes = [e for e in col if not e[7]] or col
    kinds = [e[5] for e in notes]
    ys = [e[3] for e in notes]
    # Eight fields describing the symbols, independent of any ratio.
    return [min(1.,len(notes)/4),sum(e[4] for e in notes)/len(notes),
            float(EIGHTH in kinds),float(EIGHTH-1 in kinds),float(EIGHTH+1 in kinds),
            float(max(kinds)>EIGHTH+1),float(any(e[6] for e in notes)),
            (sum(ys)/len(ys)-64)/32]


def onset_windows(notes, widths, rng=None):
    """Neighbors +/-8 within one staff. Cross-staff coordinates use relative x."""
    staff = defaultdict(list)
    for e in visible(notes):
        staff[e[1]].append(e)
    assert set(staff) <= set(range(len(widths)))
    onsets = {}
    for j, row in staff.items():
        columns = []
        for e in sorted(row, key=lambda a:a[2]):
            if not columns or e[2]-columns[-1][0][2]>6:
                columns.append([])
            columns[-1].append(e)
        onsets[j] = [(sum(e[2] for e in col)/len(col)+(rng.uniform(-2,2) if rng else 0.),
                      summarize(col),[e[0] for e in col]) for col in columns]
    result = {}
    for j, cols in onsets.items():
        coords = [c[0] for c in cols]
        other = sorted((x*widths[j]/widths[k], feat)
                       for k in onsets if k!=j for x,feat,ids in onsets[k]
                       if rng is None or rng.random()>.08)
        xs = [x for x, _ in other]
        seq = []
        for t,(x, feat, ids) in enumerate(cols):
            pre = x-coords[t-1] if t else 0
            nex = coords[t+1]-x if t+1<len(cols) else 0
            assert min(pre,nex)>=0
            obs = [1.,min(4.,pre/36),min(4.,nex/36),math.log((pre+8)/(nex+8)),
                   float(pre==0),float(nex==0),*feat]
            if xs:
                i = bisect_left(xs,x)
                d, k = min((abs(xs[a]-x),a) for a in (i-1,i) if 0<=a<len(xs))
                left = bisect_left(xs,x-6)-1
                right = bisect_left(xs,x+6)
                l = (x-xs[left]) if left>=0 else 0.
                r = (xs[right]-x) if right<len(xs) else 0.
                inside = (x>xs[0]+6 and x<xs[-1]-6 and d>6)
                sync = [1.,float(d<=6),min(d/36,3.),max(-2.,min(2.,(xs[k]-x)/36)),
                        min(l/48,3.),min(r/48,3.),float(inside),l/(r+l) if inside else 0.,
                        float(inside and abs(l-r)<6),float(inside and min(abs(2*l-r),abs(2*r-l))<6)]
                obs.extend([*sync,*other[k][1]])
            else:
                obs.extend([0.]*18)
            assert len(obs)==32
            seq.append(obs)
        padded = np.pad(np.array(seq,dtype=np.float32), ((WINDOW,WINDOW),(0,0)))
        for t,(_,_,ids) in enumerate(cols):
            for k in ids:
                result[k] = padded[t:t+2*WINDOW+1]
    assert len(result)==len(notes)
    return result


class RhythmContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(32,40), nn.SiLU(), nn.Dropout(.15))
        self.sequence = nn.GRU(40,32,bidirectional=True,batch_first=True)
        self.tag = nn.Sequential(nn.LayerNorm(64),nn.Dropout(.25),nn.Linear(64,1))

    def forward(self, x):
        if self.training:
            mask = torch.rand(*x.shape[:2],1,device=x.device)
            mask[:,WINDOW] = 1
            x = x*(mask>.06)
        y = self.sequence(self.project(x))[0]
        return self.tag(y[:,WINDOW])[:,0]


def training(support):
    import random
    rng = random.Random(SEED)
    manifest = load(D / "manifest.json")
    assert support==sum(manifest["supports"][OL][str(SEED)],[]) and len(support)==184
    assert len({manifest["rows"][i]["page"] for i in support})==50
    xs,ys,positive = [],[],set()
    for i in support:
        r = manifest["rows"][i]
        assert not r["test"] and r["split"]=="support"
        validate(r)
        cache = ROOT/r["cache"]
        assert sha(cache)==r["cache_sha256"]
        with np.load(cache) as z:
            widths = [z[f"im{j}"].shape[1] for j in range(sum(k.startswith("im") for k in z.files))]
            notes = [(None,None,None,j,row[0],row[1],row[[2,3,4,5,6,7,9]].astype(int).tolist())
                     for j in range(len(widths)) for row in z[f"labels{j}"]]
        versions = [onset_windows(notes,widths,rng if v else None) for v in range(VARIANTS)]
        blank = [(*e[:6],[*e[-1][:3],0,*e[-1][4:]]) for e in notes]
        assert visible(blank)==visible(notes)
        for k,e in enumerate(notes):
            if not eligible(e[-1]):
                continue
            y = int(e[-1][3] in TRIPLET)
            if y:
                positive.add(r["work"])
            xs.append(np.stack([v[k] for v in versions]))
            ys.append(y)
    assert Counter(ys)=={0:4060,1:1199}
    print("Training on",len(xs),"eighth notes,",len(positive),"positive works",flush=True)
    return torch.tensor(np.stack(xs)),torch.tensor(ys,dtype=torch.float32),len(positive)


def fit(support):
    t = time.monotonic()
    x,y,positive = training(support)
    # CPU avoids contention with the held-out source-size runs.
    torch.manual_seed(SEED)
    net = RhythmContext().train()
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0001)
    seq = torch.cat([torch.randperm(len(x)) for _ in range(math.ceil(STEPS*BATCH/len(x)))])
    seq = seq[:STEPS*BATCH].view(STEPS,BATCH)
    losses = []
    for idx in seq:
        opt.zero_grad(set_to_none=True)
        logits = net(x[idx,torch.randint(VARIANTS,(BATCH,))])
        loss = F.binary_cross_entropy_with_logits(logits,y[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        losses.append(float(loss))
    assert len(seq.unique())==len(x) and np.isfinite(losses).all()
    torch.save(net.state_dict(),CHECKPOINT)
    save(OUT/"fit.json",dict(checkpoint=sha(CHECKPOINT),protocol=sha(PROTOCOL),positive_works=positive,
                             parameters=sum(p.numel() for p in net.parameters()), seconds=time.monotonic()-t,
                             seen=len(seq.unique()), positives=int(y.sum()), losses=losses))


def prior(part,arm):
    return baseline(part,arm) if part!="dev120" else PREV/part/arm/"hvsm4.json"


def freeze(dev):
    assert len({r["id"] for p in PARTS for r in dev[p]})==1438
    assert len({r["work"] for p in PARTS for r in dev[p]})==100
    assert sha(PREV/"directions_pages.csv")==load(PREV/"directions.json")["pages"]
    assert sha(ROOT/"tools/score_eventnet_rhythm.py")==load(PREV/"directions.json")["scorer"]
    for f in ("staff_query_lmx.py","acl_rescore.py","staff_query_evaluate.py"):
        assert sha(ROOT/"tools"/f)==load(OUT.parent/"supplement/scored/protocol.json")["code"][f]
    cfg = dict(driver=sha(Path(__file__)), development=sha(DEV), last=sha(SPEC),
               source=sha(PREV/"directions.json"), seed=SEED, steps=STEPS, batch=BATCH,
               window=WINDOW, variants=VARIANTS, retain=list(UNCHANGED), models=list(MODELS),
               features="onsets, intervals, chord size, note types, dots, height, cross-staff timing",
               primary="context alone on dual, combined dev. Joint and shared are secondary diagnostics.",
               conditions="Event-F1 above both original and remove. At least original hits at 1/3, "
                          "fewer 1/3 predictions on negative pages than original.",
               joint="Add when context > .75 and local adds. Undo if context < .25, or context < .50 "
                     "and local removes. Keep other ratios.",
               parts=list(PARTS),rules=list(RULES),code={f:sha(ROOT/"tools"/(f+".py")) for f in
               ("eventnet_dual_rhythm","staff_query_data","staff_query_model","eventnet_dual_dev")},
               origin={p+"/"+a:[sha(prior(p,a)),sha(PREV/p/a/"edits.json")] for p in PARTS for a in MODELS})
    if PROTOCOL.exists():
        assert cfg==load(PROTOCOL)
    else:
        save(PROTOCOL,cfg)


@torch.inference_mode()
def evaluate(net,part,arm,members,refs,widths):
    path = OUT/part/arm
    source = prior(part,arm)
    pred = load(source)
    local = load(PREV/part/arm/"edits.json")
    assert local["source"]==sha(source)
    origin = load(PROTOCOL)["origin"][part+"/"+arm]
    assert origin[0]==sha(source) and origin[1]==sha(PREV/part/arm/"edits.json")
    marker = path/"complete.json"
    if marker.exists():
        done = load(marker)
        assert sha(path/"pages.csv")==done["pages"] and sha(path/"edits.json")==done["edits"]
        assert done["protocol"]==sha(PROTOCOL) and done["model"]==sha(CHECKPOINT)
        return rows(path/"pages.csv")
    byid = {r["id"]:r for r in members}
    assert pred.keys()==byid.keys()
    proposed = {(i,k):b for i,k,a,b,s in local["edits"]}
    ids,xs = [],[]
    for i, raw in pred.items():
        windows = onset_windows(raw,widths[i])
        for k,e in enumerate(raw):
            if eligible(e[-1]):
                ids.append((i,k))
                xs.append(windows[k])
    assert len(ids)==local["candidates"]
    scores = torch.cat([net(block).sigmoid() for block in torch.tensor(np.stack(xs)).split(512)])
    assert len(scores)==len(xs) and scores.isfinite().all()
    by_system = defaultdict(list)
    for (i,k),score in zip(ids,scores.tolist(),strict=True):
        by_system[i].append((k,score))
    changes, result = [],[]
    for rule in RULES:
        groups = defaultdict(Counter)
        for i,raw in pred.items():
            new = list(raw)
            for k,score in by_system[i]:
                e = raw[k]
                prob = score
                if rule=="joint":
                    agreement = proposed.get((i,k))
                    if e[2]=="1/2" and agreement!="1/3":
                        continue
                    if e[2]=="1/3" and score<.5 and agreement=="1/2":
                        prob = 0.
                f = revise(e,prob)
                if f!=e:
                    assert {e[2],f[2]}=={"1/2","1/3"} and f[:2]==e[:2] and f[3:6]==e[3:6]
                    changes.append([rule,i,k,e[2],f[2],score])
                    new[k] = f
            page = byid[i]["page"]
            vals = values(i,new)
            for e,f in zip(raw,new,strict=True):
                if e!=f:
                    vals["added" if f[2]=="1/3" else "removed"]+=1
            groups[page].update(vals)
        for page, c in groups.items():
            old = refs[part,arm,page]
            assert all(int(old[k])==c[k] for k in ("inputs","pitch_matches","predicted","reference","tokens","gold_third"))
            assert c["pred_third"]==int(old["pred_third"])+c["added"]-c["removed"]
            result.append(dict(panel=part,arm=arm,method=rule,page=page,**{k:c[k] for k in DEV_FIELDS},
                               **metrics(c),difference=c["matches"]-int(old["matches"])))
    save(path/"edits.json",dict(candidates=len(ids),edits=changes))
    write(path/"pages.csv",result)
    save(marker,dict(pages=sha(path/"pages.csv"),edits=sha(path/"edits.json"),
                     model=sha(CHECKPOINT),protocol=sha(PROTOCOL)))
    print(part,arm,len(ids),"candidates,",len(changes),"changes across two rules",flush=True)
    return result


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    dev = load(DEV)
    dev["dev120"] = load(SPEC)["rows"]
    freeze(dev)
    if not (OUT/"fit.json").exists():
        assert not CHECKPOINT.exists()
        fit(dev["support"])
    meta = load(OUT/"fit.json")
    assert meta["checkpoint"]==sha(CHECKPOINT) and meta["protocol"]==sha(PROTOCOL)
    net = RhythmContext().eval()
    net.load_state_dict(torch.load(CHECKPOINT,weights_only=True,map_location="cpu"))
    refs = index([r for r in rows(PREV/"directions_pages.csv") if r["method"]=="base"],"panel","arm","page")
    output = []
    for part in PARTS:
        widths = {}
        for r in dev[part]:
            validate(r)
            assert r["panel"]==part and sha((ROOT/r["reference"]).with_suffix(".lmx"))==r["lmx_sha256"]
            sc.R[r["id"]] = r
            widths[r["id"]] = [a.shape[1] for a,b in strips(ROOT/r["image"],True,False,True)]
        for arm in MODELS:
            output.extend(evaluate(net,part,arm,dev[part],refs,widths))
    assert len(output)==1500
    write(OUT/"pages.csv",output)
    save(OUT/"complete.json",dict(pages=sha(OUT/"pages.csv"),protocol=sha(PROTOCOL),fit=sha(OUT/"fit.json"),
                                  pieces={p+"/"+a:sha(OUT/p/a/"complete.json") for p in PARTS for a in MODELS}))
    print("Completed 1,500 dev page records. No test predictions used.",flush=True)


if __name__=="__main__":
    run()
