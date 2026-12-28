"""Check per-page context edits against the original event counts. No inference."""
import argparse
from collections import Counter
from pathlib import Path
from summarize_eventnet_dual import (DATA, TEST, DEV_FIELDS, ARMS, check_row, index, load, metrics,
                                     paired_counts, rows, sha, total, write, group)


def run(data=DATA):
    root = data/"context_check"
    cfg = load(root/"protocol.json")
    marker = load(root/"complete.json")
    assert marker["protocol"]==sha(root/"protocol.json") and marker["pages"]==sha(root/"pages.csv")
    assert cfg["decision"]==sha(data/"rhythm_context/comparison.csv")
    assert cfg["development"]==sha(data/"rhythm_context/complete.json")
    assert cfg["model"]==load(data/"rhythm_context/fit.json")["checkpoint"]
    known = rows(data/"rhythm_check_v2/pages.csv",1628) + rows(data/"rhythm_controls/pages.csv",3256)
    context = rows(root/"pages.csv",1628)
    assert len(index(context,"arm","page"))==1628
    groups = group(context,"arm","panel")
    for (a,p),items in groups.items():
        assert p in TEST and a in ARMS
        c = total(items,DEV_FIELDS)
        trace = marker["markers"][p+"/"+a]
        assert trace["modified"]==c["added"]+c["removed"]<=trace["candidates"]
    records = []
    base = index([r for r in known if r["method"]=="base"],"arm","page")
    for a in ARMS:
        pre = {k[1]:v for k,v in base.items() if k[0]==a}
        after = {v["page"]:v for v in context if v["arm"]==a}
        assert pre.keys()==after.keys() and len(pre)==407
        for i,r in after.items():
            v = check_row(r,DEV_FIELDS)
            b = check_row(pre[i],DEV_FIELDS)
            assert r["panel"]==pre[i]["panel"]
            assert all(b[k]==v[k] for k in ("reference","predicted","pitch_matches","inputs","tokens","gold_third"))
            assert b["pred_third"]+v["added"]-v["removed"]==v["pred_third"]
            assert 0<=v["hits_third"]<=min(v["gold_third"],v["pred_third"])
            assert abs(v["matches"]-b["matches"])<=v["added"]+v["removed"]
        for part in (*TEST,"test","positive","negative"):
            items = {i:r for i,r in after.items() if part==r["panel"] or part=="test" or
                     (part=="positive" and int(r["gold_third"])) or (part=="negative" and not int(r["gold_third"]))}
            assert len(items)==dict(main=10,extra=50,new42=116,other=231,test=407,positive=64,negative=343)[part]
            gaps = Counter()
            delta = []
            for i,r in items.items():
                d = int(r["matches"])-int(pre[i]["matches"])
                gaps[i.split("/")[1]]+=d
                delta.append(d)
            for method,t in (("base",pre),("context",after)):
                sub = [t[i] for i in items]
                c = total(sub,DEV_FIELDS)
                records.append(dict(arm=a,method=method,panel=part,works=len(gaps),pages=len(sub),**c,**metrics(c),
                              delta_matches=sum(delta) if method=="context" else 0,
                              negative_errors=sum(int(r["pred_third"]) for r in sub if not int(r["gold_third"])),
                              false_pages=sum(int(r["pred_third"])>0 for r in sub if not int(r["gold_third"])),
                              **paired_counts(gaps.values() if method=="context" else [0]*len(gaps),"work"),
                              **paired_counts(delta if method=="context" else [0]*len(delta),"page")))
                if part in ("main","test","positive"):
                    print(a,part,method,round(metrics(c)["event_f1"],4),c["hits_third"],records[-1]["negative_errors"],
                          "diff",records[-1]["delta_matches"],"SER",round(metrics(c)["ser"],3))
    write(root/"comparison.csv",records)
    print("Confirmed 1,628 pages across 4 architectures, 56 summaries.")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=DATA)
    run(p.parse_args().data)
