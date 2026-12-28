"""Candidate alignment for the two smaller, zero-support training budgets.

Run in the original workspace. Preserve both original files and all original
scores. Count differences in kept candidates. To bound a rare off-target
duration change, rescore its system in memory with the original duration.
"""
from collections import Counter
from summarize_eventnet_dual import DATA, TEST, ARMS, EVENT, rows, index, sha, load, total, write
from score_eventnet_dual import sc
from eventnet_dual_panels import rows as members

BASE = DATA / "source_budget"
D = DATA.parent
SCORES = index(rows(BASE/"scores.csv",96),"panel","size","arm","setting")
TRAIN = index(rows(BASE/"training.csv",8),"size","arm")


def inputs(panel,size,arm,setting):
    row=SCORES[panel,size,arm,setting]
    seed=TRAIN[size,arm]["seed"]
    path=BASE/"predictions"/panel/size/arm
    meta=load(path/"result.json")
    assert meta["checkpoint"]==TRAIN[size,arm]["checkpoint"]
    assert meta["protocol"]==sha(BASE/"protocol.json")
    file=path/(setting+".json")
    if row["reuse"]=="1":
        suffix="OLiMPiC/"+seed+"_"+size+"/"+arm+"/source"
        if setting=="raw":
            if panel=="main":
                file=(D/"runs" if arm=="grammar" else BASE)/suffix/"OLiMPiC_predictions.json"
            else:
                assert arm=="grammar" and panel=="extra"
                file=D/"replication"/suffix/"predictions.json"
        else:
            assert arm=="grammar" and size=="240" and panel in ("main","extra")
            file=D/"ol_adapt_v2/low/240_0"/seed/(panel+".json")
    assert sha(file)==row["predictions"]==meta["hashes"][setting]
    return row,load(file)


def rescore(i,events):
    return sc.counts(Counter(sc.token(e[1],e[2]) for e in events),sc.gold(i))


def main():
    assert load(BASE/"complete.json")["scores"]==sha(BASE/"scores.csv")
    ids={p:set() for p in TEST}
    for r in members():
        if r["panel"] in TEST:
            i=r["id"]
            ids[r["panel"]].add(i)
            sc.R[i]=r
    result=[]
    for panel in TEST:
        for size in ("120","240"):
            for arm in ARMS:
                a,x=inputs(panel,size,arm,"raw")
                b,y=inputs(panel,size,arm,"vsm")
                assert x.keys()==y.keys()==ids[panel]
                assert a["threshold"]==b["threshold"]
                t=float(a["threshold"])
                n=Counter()
                max_diff=0.
                details=[]
                for i in sorted(x):
                    raw,post=([e for e in d[i] if e[0]>=t] for d in (x,y))
                    restored=list(post)
                    for j,(p,q) in enumerate(zip(raw,post,strict=True)):
                        assert p[3:6]==q[3:6], (panel,size,arm,i,j)
                        n["candidates"]+=1
                        n["pitch"]+=p[1]!=q[1]
                        n["conf"]+=p[0]!=q[0]
                        n["nonpitch_attributes"]+=(p[6][:4],p[6][6:])!=(q[6][:4],q[6][6:])
                        max_diff=max(max_diff,abs(p[0]-q[0]))
                        if p[2]!=q[2]:
                            details.append(i+"#"+str(j))
                            restored[j]=q[:2]+[p[2]]+q[3:]
                    if restored!=post:
                        cur,alt=rescore(i,post),rescore(i,restored)
                        assert all(cur[k]==alt[k] for k in ("predicted","reference","pitch_matches"))
                        for k in ("matches","duration_matches"):
                            n[k]+=alt[k]-cur[k]
                assert n["candidates"]==int(a["predicted"])==int(b["predicted"])
                combined=total([SCORES[p,size,arm,"vsm"] for p in TEST],EVENT)
                factor=200/(combined["reference"]+combined["predicted"])
                result.append(dict(panel=panel,size=size,arm=arm,systems=len(x),candidates=n["candidates"],
                                   pitch_changes=n["pitch"],confidence_changes=n["conf"],max_abs_conf=max_diff,
                                   nonpitch_attribute_changes=n["nonpitch_attributes"],duration_changes=len(details),
                                   locations="|".join(details),restore_delta_matches=n["matches"],
                                   restore_delta_duration_matches=n["duration_matches"],
                                   restore_delta_test_f1=factor*n["matches"],max_abs_delta_test_f1=factor*len(details),
                                   raw=a["predictions"],vsm=b["predictions"]))
                if details or n["conf"] or n["nonpitch_attributes"]:
                    print(result[-1],flush=True)
    assert sum(r["systems"] for r in result)==8*1493
    write(BASE/"drift.csv",result)
    print("Audited 32 pairs, candidate count",sum(v["candidates"] for v in result))


if __name__=="__main__":
    main()
