"""Freeze the development decision before checking 50-page HVSM4 predictions.

Forensic follow-up on a previously examined test set. No test examples go into
training. Only predicted events and staff widths are passed to the tagger.
"""
from collections import Counter,defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from acl_cohorts import ROOT, D, sha, save, load, validate
from eventnet_dual_panels import SPEC, rows as members
from eventnet_rhythm_context import (RhythmContext, OUT as CONTEXT, CHECKPOINT, eligible, revise,
                                     UNCHANGED, onset_windows, PROTOCOL)
from eventnet_rhythm_check import baseline, images
from score_eventnet_rhythm import values
from score_eventnet_dual import sc
from summarize_eventnet_dual import (DATA, DEV_FIELDS, RAW, ARMS, TEST, rows, index, numbers, write, metrics)

OUT = DATA/"context_check"


def freeze():
    spec = load(CONTEXT/"complete.json")
    assert spec["protocol"]==sha(PROTOCOL)
    assert spec["fit"]==sha(CONTEXT/"fit.json")
    assert spec["pages"]==sha(CONTEXT/"pages.csv")
    assert sha(CHECKPOINT)==load(CONTEXT/"fit.json")["checkpoint"]
    assert sha(ROOT/"tools/eventnet_rhythm_context.py")==load(PROTOCOL)["driver"]
    assert list(UNCHANGED)==[.25,.75]
    development = index(rows(CONTEXT/"comparison.csv",32),"panel","arm","method")
    b,c,t = (development["combined","dual",m] for m in ("base","context","remove"))
    assert float(c["event_f1"])>max(float(b["event_f1"]),float(t["event_f1"]))
    assert int(c["hits_third"])>=int(b["hits_third"])
    assert int(c["false_on_negative"])<int(b["false_on_negative"])
    assert load(SPEC)["source"]==sha(D/"manifest.json")
    hashes = load(DATA/"supplement/scored/protocol.json")["code"]
    for f in ("acl_rescore.py","staff_query_evaluate.py","staff_query_lmx.py"):
        assert sha(ROOT/"tools"/f)==hashes[f]
    config = dict(driver=sha(Path(__file__)),panels=sha(SPEC),model=sha(CHECKPOINT),
                  development=sha(CONTEXT/"complete.json"),decision=sha(CONTEXT/"comparison.csv"),
                  rule="frozen two-staff context only. Always evaluate the four original architectures.",
                  primary="Event-F1 on dual, uniform 50-page HVSM4, unchanged event count and pitches",
                  secondary="1/3 hits, 1/3 predictions on negatives, F1 on positive pages, LMX SER",
                  scope="exploratory follow-up after earlier tests, no test fitting or threshold changes",
                  threshold=list(UNCHANGED),inputs={p+"/"+a:[sha(v) for v in baseline(p,a)] for p in TEST for a in ARMS},
                  dependencies={f:sha(ROOT/"tools"/(f+".py")) for f in
                       ("eventnet_rhythm_check","eventnet_dual_rhythm","score_eventnet_rhythm","eventnet_rhythm_context")})
    path = OUT/"protocol.json"
    if path.exists():
        assert load(path)==config
    else:
        save(path,config)
    return sha(path)


@torch.inference_mode()
def tag(net,raw,widths):
    ids, xs = [], []
    for i,events in raw.items():
        features = onset_windows(events,widths[i])
        for n,e in enumerate(events):
            if eligible(e[-1]):
                ids.append((i,n))
                xs.append(features[n])
    prob = torch.cat([net(x).sigmoid() for x in torch.tensor(np.stack(xs)).split(512)])
    assert len(prob)==len(ids) and prob.isfinite().all()
    changes = []
    for (i,n),s in zip(ids,prob.tolist(),strict=True):
        e = raw[i][n]
        f = revise(e,s)
        if e!=f:
            changes.append([i,n,e[2],f[2],s])
    return dict(eligible=len(ids),edits=changes)


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    lock = freeze()
    net = RhythmContext().eval()
    net.load_state_dict(torch.load(CHECKPOINT,map_location="cpu",weights_only=True))
    orig = load(D/"manifest.json")["rows"]
    result, markers = [],{}
    for panel in TEST:
        group = {r["id"]:r for r in members() if r["panel"]==panel}
        widths = {}
        for i,r in group.items():
            validate(r)
            assert sha((ROOT/r["reference"]).with_suffix(".lmx"))==r["lmx_sha256"]
            widths[i] = [im.shape[1] for im in images(r,orig.get(i))]
            sc.R[i]=r
        for arm in ARMS:
            path, src = baseline(panel,arm)
            meta = load(path)["systems"]
            raw = {i:[e for e in events if e[0]>=.25] for i,events in load(src).items()}
            assert raw.keys()==group.keys()==meta.keys()
            record = OUT/panel/(arm+".json")
            if not record.exists():
                save(record,dict(protocol=lock,source=sha(src),**tag(net,raw,widths)))
            info = load(record)
            assert info["protocol"]==lock and info["source"]==sha(src)
            assert info["eligible"]==sum(eligible(e[-1]) for notes in raw.values() for e in notes)
            edits, changes = defaultdict(dict), Counter()
            for i,n,old,new,s in info["edits"]:
                assert i in raw and 0<=n<len(raw[i]) and n not in edits[i]
                e = raw[i][n]
                f = revise(e,s)
                assert e[2]==old and f[2]==new and {old,new}=={"1/2","1/3"}
                assert f[:2]==e[:2] and e[3:6]==f[3:6]
                edits[i][n]=f
                changes["added" if new=="1/3" else "removed"]+=1
            counts = defaultdict(Counter)
            for i,v in raw.items():
                target = list(v)
                for n,f in edits[i].items():
                    target[n]=f
                c = values(i,target)
                assert all(c[k]==meta[i][k] for k in ("pitch_matches","reference","predicted","inputs","tokens"))
                c["added"] = sum(e[2]=="1/3" for e in edits[i].values())
                c["removed"] = len(edits[i])-c["added"]
                counts[group[i]["page"]].update(c)
            for name in ("added","removed"):
                assert sum(c[name] for c in counts.values())==changes[name]
            markers[panel+"/"+arm] = dict(edits=sha(record),candidates=info["eligible"],modified=len(info["edits"]))
            for pg,c in counts.items():
                result.append(dict(panel=panel,arm=arm,method="context",page=pg,**numbers(c,DEV_FIELDS),**metrics(c)))
            print(panel,arm,"F1",round(metrics(sum(counts.values(),Counter()))["event_f1"],3),
                  "candidates",info["eligible"],"changes",dict(changes),flush=True)
    assert len(result)==1628
    write(OUT/"pages.csv",result)
    save(OUT/"complete.json",dict(protocol=lock,pages=sha(OUT/"pages.csv"),markers=markers))


if __name__=="__main__":
    run()
