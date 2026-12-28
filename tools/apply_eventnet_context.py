"""Opt-in rhythm correction for the 50-page EventNet experiment.

Use within the original project. Inputs are the two JSON maps
{system_id: [[conf,pitch,duration,staff,x,y,attrs],...]} after thresholding
and {system_id: [staff0_width,staff1_width,...]} in strip coordinates.
Outputs new predictions at a new path. Never edits the source file.
"""
import argparse
import json
import math
from pathlib import Path

import torch

from eventnet_context_check import (tag, CHECKPOINT, RhythmContext, CONTEXT, PROTOCOL,
                                    eligible, revise, load, sha, ROOT)


def model():
    fit=load(CONTEXT/"fit.json")
    if sha(CHECKPOINT)!=fit["checkpoint"] or sha(PROTOCOL)!=fit["protocol"]:
        raise ValueError("Context checkpoint or protocol has changed")
    if sha(ROOT/"tools/eventnet_rhythm_context.py")!=load(PROTOCOL)["driver"]:
        raise ValueError("Unexpected context implementation")
    net=RhythmContext()
    net.load_state_dict(torch.load(CHECKPOINT,map_location="cpu",weights_only=True))
    return net.eval()


def correct(events,widths,net=None):
    """Keep notes, order, pitch, staff, coordinates and confidence intact."""
    if not isinstance(events,dict) or not isinstance(widths,dict) or events.keys()!=widths.keys():
        raise ValueError("Both JSON objects must have identical system IDs")
    any_eligible=False
    for i,notes in events.items():
        ws=widths[i]
        if not isinstance(ws,list) or any(type(w) is not int or w<=0 for w in ws):
            raise ValueError(f"Use positive integer strip widths for {i}")
        if not isinstance(notes,list):
            raise ValueError(f"Use a list of events for {i}")
        for j,e in enumerate(notes):
            if (not isinstance(e,list) or len(e)!=7 or not isinstance(e[6],list) or len(e[6])!=7
                    or type(e[3]) is not int or not 0<=e[3]<len(ws)
                    or not isinstance(e[1],str) or not isinstance(e[2],str)
                    or any(type(e[t]) not in (int,float) or not math.isfinite(e[t]) for t in (0,4,5))
                    or not .25<=e[0]<=1 or any(type(v) is not int for v in e[6])):
                raise ValueError(f"Invalid or unfiltered EventNet record {i} #{j}")
            if eligible(e[6]):
                any_eligible=True
                if revise(e,.5)!=e:
                    raise ValueError(f"Event and attributes disagree at {i} #{j}")
    result={i:list(notes) for i,notes in events.items()}
    trace=tag(net if net is not None else model(),events,widths) if any_eligible else dict(eligible=0,edits=[])
    for i,j,old,new,prob in trace["edits"]:
        e=events[i][j]
        f=revise(e,prob)
        if (old!=e[2] or new!=f[2] or {old,new}!={"1/2","1/3"}
                or f[:2]!=e[:2] or f[3:6]!=e[3:6] or f[6][:3]+f[6][4:]!=e[6][:3]+e[6][4:]):
            raise ValueError(f"Unexpected edit {i} #{j}")
        result[i][j]=f
    return result,trace


def check():
    from eventnet_context_check import (baseline, members, images, D, OUT)
    m=load(D/"manifest.json")["rows"]
    widths={r["id"]:[im.shape[1] for im in images(r,m.get(r["id"]))] for r in members() if r["panel"]=="main"}
    net=model()
    assert correct({"a":[]},{"a":[100]},net)==({"a":[]},{"eligible":0,"edits":[]})
    for bad in ({},{"a":[0]},{"a":["100"]}):
        try:
            correct({"a":[]},bad,net)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid widths accepted")
    for arm in ("dual","shared","grammar","grammar_modern"):
        path=baseline("main",arm)[1]
        orig={i:[e for e in ev if e[0]>=.25] for i,ev in load(path).items()}
        snapshot=json.dumps(orig)
        result,trace=correct(orig,widths,net)
        frozen=load(OUT/"main"/(arm+".json"))
        assert sha(path)==frozen["source"] and snapshot==json.dumps(orig)
        assert frozen["eligible"]==trace["eligible"]
        assert [(i,j,a,b) for i,j,a,b,_ in trace["edits"]]==[(i,j,a,b) for i,j,a,b,_ in frozen["edits"]]
        assert len(trace["edits"])==sum(e!=f for i in orig for e,f in zip(orig[i],result[i],strict=True))
        print(arm,len(result),"systems",trace["eligible"],"eligible",len(trace["edits"]),"matched edits")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    for flag in ("events","widths","out"):
        p.add_argument("--"+flag,type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.check:
        check()
    else:
        if None in (a.events,a.widths,a.out):
            p.error("Use --events PRED.json --widths WIDTHS.json --out NEW.json or --check")
        if a.out.exists():
            p.error("Specify a new output path.")
        result,trace=correct(load(a.events),load(a.widths))
        payload=json.dumps(result,ensure_ascii=False,allow_nan=False)
        with a.out.open("x",encoding="utf-8") as f:
            f.write(payload)
        print(len(result),"systems",trace["eligible"],"eligible",len(trace["edits"]),"edits")
