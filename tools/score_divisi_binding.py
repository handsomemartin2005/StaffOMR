"""Attribute-blind spatial matching and exact pitch-duration diagnostics."""
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import argparse
import numpy as np
from scipy.optimize import linear_sum_assignment
from acl_cohorts import D, ROOT, load, save, sha
from score_folds import token
from summarize_eventnet_dual import TEST, write

BASE=D/"eventnet_dual"
OUT=BASE/"binding"
REF=OUT/"reference"


def match(notes,points):
    """Maximum cardinality, then minimum total distance. No attribute input."""
    if not len(notes) or not len(points):
        return {}
    staff,dx,dy=np.abs(np.asarray(notes)[:,None,:]-np.asarray(points)[None,:,:]).transpose(2,0,1)
    allowed=(staff==0)&(dx<=8)&(dy<=4)
    cost=np.where(allowed,np.hypot(dx,dy),10*(min(allowed.shape)+1))
    r,c=linear_sum_assignment(cost)
    return {int(i):int(j) for i,j in zip(r,c) if allowed[i,j]}


def cases(gold,assignment):
    groups=defaultdict(list)
    for n in assignment:
        _,_,_,pitch,duration,onset,_=gold[n]
        groups["repeat",pitch].append(n)
        if duration!="0":
            groups["simul",onset].append(n)
    pairs={"repeat":[],"simul":[]}
    for (kind,_),ids in groups.items():
        for a,b in combinations(ids,2):
            if gold[a][4]==gold[b][4]:
                continue
            if kind=="repeat" and gold[a][5]==gold[b][5]:
                continue
            pairs[kind].append((a,b))
    return pairs


def count(gold,pred,assignment,pairs):
    c=Counter(matched=len(assignment),proposals=len(pred))
    pitch,dur={},{}
    for n,k in assignment.items():
        p,d=token(*pred[k][3:5])
        pitch[n]=str(p)==gold[n][3]
        dur[n]=str(d)
        c["pitch"]+=int(pitch[n])
        c["duration"]+=int(dur[n]==gold[n][4])
        c["joint"]+=int(pitch[n] and dur[n]==gold[n][4])
    for kind,pp in pairs.items():
        ids={n for pair in pp for n in pair}
        c[kind]=len(ids)
        c[kind+"_joint"]=sum(pitch[n] and dur[n]==gold[n][4] for n in ids)
        c[kind+"_pairs"]=len(pp)
        c[kind+"_swaps"]=sum(pitch[a] and pitch[b] and dur[a]==gold[b][4] and dur[b]==gold[a][4] for a,b in pp)
        c[kind+"_pitch_pairs"]=sum(pitch[a] and pitch[b] for a,b in pp)
    return c


def native(panel,arm):
    if arm in ("cnn_cnn","modern_modern"):
        base=BASE/"homogeneous/evaluation"/panel/"5"/arm
        path=base/"events.json"
        info=load(base/"result.json")
        assert sha(path)==info["predictions"]
    else:
        base=(BASE/"routing/evaluation/predictions"/panel/"joint5" if arm in ("late_mean","swap")
              else BASE/"joint_rests/predictions"/panel/"mixed5")/arm
        info=load(base/"read.json")
        path=base/"vsm.json"
        assert sha(path)==info["reads"]["vsm"]["sha"]
    assert info["checkpoint"]==load(OUT/"protocol.json")["weights"][arm]
    return {i:[[j,x,y,p,d] for _,p,d,j,x,y,_ in events] for i,events in load(path).items()}


def rates(c):
    v={k+"_acc":100*c[k]/max(c["matched"],1) for k in ("pitch","duration","joint")}
    for k in ["repeat","simul"]:
        v[k+"_acc"]=100*c[k+"_joint"]/max(c[k],1)
    v["coverage"]=100*c["matched"]/c["notes"]
    v["located_recall"]=100*c["joint"]/c["notes"]
    return v


def evaluate(mode):
    protocol=load(OUT/"protocol.json")
    audit=load(REF/"audit.json")
    assert audit["frozen"]==protocol["manifest"]
    assert audit["projection"]==sha(ROOT/"tools/staff_query_data.py")
    assert audit["driver"]==sha(ROOT/"tools/divisi_note_locations.py")
    assert protocol["driver"]==sha(ROOT/"tools/divisi_fixed_candidates.py")
    page_rows=[]
    for panel in TEST:
        reference=REF/(panel+".json")
        assert sha(reference)==audit["counts"][panel]["sha"]
        tab=load(reference)
        folder=OUT/panel
        if mode=="fixed":
            coords=load(folder/"points.json")
            assignments={i:match([v[:3] for v in r["items"]],coords[i]) for i,r in tab.items()}
            save(folder/"matches.json",{i:list(m.items()) for i,m in assignments.items()})
        for arm in protocol["weights"]:
            if mode=="fixed":
                meta=load(folder/(arm+"_meta.json"))
                assert meta["protocol"]==sha(OUT/"protocol.json") and meta["coords"]==sha(folder/"points.json")
                path=folder/(arm+".json")
                assert sha(path)==meta["predictions"]
                preds=load(path)
            else:
                preds=native(panel,arm)
            assert preds.keys()==tab.keys()
            pages=defaultdict(Counter)
            for i,r in tab.items():
                gold=r["items"]
                pred=preds[i]
                points=[e[:3] for e in pred]
                if mode=="fixed":
                    assert points==coords[i]
                    matched=assignments[i]
                else:
                    matched=match([e[:3] for e in gold],points)
                c=count(gold,pred,matched,cases(gold,matched))
                c.update({k:r[k] for k in ("notes","projected","unique")})
                c["systems"]=1
                pages[r["page"]].update(c)
            page_rows.extend(dict(panel=panel,page=p,arm=arm,**c) for p,c in pages.items())
        print(mode,panel,"done",flush=True)
    write(OUT/(mode+"_pages.csv"),page_rows)
    summary=[]
    for split,npages in [("main",10),("full",407)]:
        for arm in protocol["weights"]:
            block=[r for r in page_rows if r["arm"]==arm and (split=="full" or r["panel"]=="main")]
            assert len(block)==len({r["page"] for r in block})==npages
            c=Counter()
            for row in block:
                c.update({k:v for k,v in row.items() if k not in ("panel","page","arm")})
            assert c["joint"]<=min(c["pitch"],c["duration"])<=c["matched"]<=c["unique"]<=c["notes"]
            summary.append(dict(split=split,arm=arm,**c,**rates(c)))
        if mode=="fixed":
            for key in ("matched","repeat","simul","proposals","repeat_pairs","simul_pairs"):
                assert len({r[key] for r in summary if r["split"]==split})==1
    write(OUT/(mode+"_scores.csv"),summary)
    save(OUT/(mode+"_audit.json"),dict(driver=sha(Path(__file__)),reference=sha(REF/"audit.json"),
         protocol=sha(OUT/"protocol.json"),pages=sha(OUT/(mode+"_pages.csv")),scores=sha(OUT/(mode+"_scores.csv")),
         rule="Same staff, abs(dx)<=8 and abs(dy)<=4. Maximum cardinality then minimum Euclidean distance."))
    for r in summary:
        print(r["split"],r["arm"],r["joint"],r["matched"],r["notes"],*(round(r[k],3) for k in
              ("joint_acc","repeat_acc","simul_acc","located_recall")),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["fixed","native"])
    evaluate(parser.parse_args().mode)
