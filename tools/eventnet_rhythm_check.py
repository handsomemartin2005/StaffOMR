"""One frozen post-study check. Only undo low-confidence triplet eighths.

The error pattern was observed on test. This is exploratory and must stay
separate from the locked endpoints. No new training or threshold selection.
"""
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch

from acl_cohorts import D, ROOT, load, sha, save
from eventnet_dual_dev import OUT as DEV, MODELS
from eventnet_dual_panels import SPEC, rows as members
from eventnet_dual_rhythm import (MODEL, PROTOCOL, UNCHANGED, LocalRhythm, eligible,
                                  example, revise, strips)
from score_eventnet_dual import AUDIT, TEST, sc
from score_eventnet_rhythm import values
from summarize_eventnet_dual import DATA, RAW, DEV_FIELDS, metrics, write, total, numbers

OUT = DATA/"rhythm_check_v2"


def baseline(panel, arm):
    path = AUDIT/panel/"fifty"/arm/"hvsm4.json"
    record = load(path)
    ref = record["source"]
    assert ref["protocol"] == sha(AUDIT/"protocol.json")
    assert ref["sha256"] == sha(ROOT/ref["file"]) and float(ref["threshold"])==.25
    return path, ROOT/ref["file"]


def freeze():
    assert sha(PROTOCOL)==load(DEV/"fit.json")["protocol"]
    assert sha(MODEL)==load(DEV/"fit.json")["checkpoint"]
    assert sha(ROOT/"tools/eventnet_dual_rhythm.py")==load(PROTOCOL)["driver"]
    for f in ("acl_rescore.py","staff_query_lmx.py","score_eventnet_dual.py"):
        assert sha(ROOT/"tools"/f)==load(AUDIT/"protocol.json")["code"][f]
    assert sha(DEV/"directions.csv")==load(DEV/"directions.json")["scores"]
    assert sha(ROOT/"tools/score_eventnet_rhythm.py")==load(DEV/"directions.json")["scorer"]
    targets = {f"{p}/{a}":[sha(path) for path in baseline(p,a)] for p in TEST for a in MODELS}
    assert UNCHANGED[0]==.25
    cfg = dict(driver=sha(Path(__file__)), source=sha(SPEC), net=sha(MODEL),
               training=sha(PROTOCOL), development=sha(DEV/"directions.json"),
               rule="remove only at p < 0.25 on eligible predicted eighth triplets. No adding or pruning.",
               selection="simplest one-direction correction consistent on all development groups",
               status="exploratory follow-up to errors observed on test, not a fresh blind test",
               names=list(MODELS), threshold=UNCHANGED[0], predictions=targets, opencv=cv2.__version__,
               primary="Event-F1", secondary=["duration F1","hits_third","false_on_negative","SER"])
    lock = OUT/"protocol.json"
    if lock.exists():
        assert cfg==load(lock)
    else:
        save(lock,cfg)
    return sha(lock)


def images(r, original):
    if r["panel"]=="main":
        path = ROOT/original["cache"]
        assert sha(path)==original["cache_sha256"]
        with np.load(path) as z:
            return [z["im"+str(j)] for j in range(sum(k.startswith("im") for k in z.files))]
    return [im for im,_ in strips(ROOT/r["image"],True,False,True)]


@torch.inference_mode()
def edit(model, inputs, group, orig):
    examples, ids, edits = [], [], []
    for r in group:
        i = r["id"]
        candidates = [j for j,e in enumerate(inputs[i]) if e[2]=="1/3" and eligible(e[-1])]
        if not candidates:
            continue
        pics = images(r,orig.get(i))
        for j,pic in enumerate(pics):
            events = [(e[4],e[5],e[-1]) for e in inputs[i] if e[3]==j]
            for n in candidates:
                e = inputs[i][n]
                if e[3]==j:
                    examples.append(example(pic,events,(e[4],e[5],e[-1])))
                    ids.append((i,n))
    assert len(ids)==sum(e[2]=="1/3" and eligible(e[-1]) for events in inputs.values() for e in events)
    for start in range(0,len(ids),128):
        x,spacing,y = [torch.as_tensor(np.stack(t),device="cuda") for t in zip(*examples[start:start+128])]
        prob = model(x[:,None].float()/255,spacing,y)[0].sigmoid()
        assert torch.isfinite(prob).all()
        for (i,n),p in zip(ids[start:start+128],prob.tolist(),strict=True):
            if p<UNCHANGED[0]:
                edits.append([i,n,p])
    return dict(eligible=len(ids),edits=edits)


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    lock = freeze()
    model = LocalRhythm().cuda().eval()
    model.load_state_dict(torch.load(MODEL,weights_only=True,map_location="cpu"))
    data = load(D/"manifest.json")
    assert sha(D/"manifest.json")==load(SPEC)["source"]
    details, summaries = [], []
    for panel in TEST:
        group = [r for r in members() if r["panel"]==panel]
        for r in group:
            i = r["id"]
            sc.R[i] = r
            assert sha(ROOT/r["image"])==r["image_sha256"]
            assert sha(ROOT/r["reference"])==r["reference_sha256"]
            assert sha((ROOT/r["reference"]).with_suffix(".lmx"))==r["lmx_sha256"]
        for arm in MODELS:
            path, src = baseline(panel,arm)
            scores = load(path)["systems"]
            pred = {i:[e for e in items if e[0]>=.25] for i,items in load(src).items()}
            assert scores.keys()==pred.keys()=={r["id"] for r in group}
            out = OUT/panel/(arm+".json")
            if not out.exists():
                save(out,dict(protocol=lock,source=sha(src),**edit(model,pred,group,data["rows"])))
            done = load(out)
            assert done["protocol"]==lock and done["source"]==sha(src)
            changes = defaultdict(list)
            for i,n,p in done["edits"]:
                assert p<.25
                changes[i].append((n,p))
            by_page = {s:defaultdict(Counter) for s in ("base","remove")}
            for r in group:
                i = r["id"]
                events = pred[i]
                stats = values(i,events)
                assert all(stats[k]==scores[i][k] for k in stats if k in RAW)
                page = r["page"]
                by_page["base"][page].update(stats)
                if i in changes:
                    for n,p in changes[i]:
                        e = events[n]
                        revised = revise(e,p)
                        assert e[2]=="1/3" and revised[2]=="1/2"
                        assert revised[0:2]==e[0:2] and revised[3:6]==e[3:6]
                        events[n] = revised
                    stats = values(i,events)
                    stats["removed"]=len(changes[i])
                by_page["remove"][page].update(stats)
            for method, block in by_page.items():
                head = dict(panel=panel,arm=arm,method=method)
                for pg,v in block.items():
                    assert all(v[k]==by_page["base"][pg][k] for k in ("predicted","reference","tokens","pitch_matches"))
                    details.append(dict(**head,page=pg,**numbers(v,DEV_FIELDS),**metrics(v)))
                c = total(block.values(),DEV_FIELDS)
                assert c["removed"]==(len(done["edits"]) if method=="remove" else 0)
                summaries.append(dict(**head,pages=len(block),eligible=done["eligible"],edits_file=sha(out),**c,**metrics(c)))
                print(panel,arm,method,round(metrics(c)["event_f1"],3),c["removed"],c["hits_third"],flush=True)
            write(OUT/"pages.csv",details)
            write(OUT/"scores.csv",summaries)
    assert len(details)==407*4 and len(summaries)==16
    save(OUT/"complete.json",dict(protocol=lock,pages=sha(OUT/"pages.csv"),scores=sha(OUT/"scores.csv")))


if __name__=="__main__":
    run()
