"""Standard-library reconstruction of the rhythm context diagnostic."""
import argparse
from collections import Counter
from pathlib import Path
from summarize_eventnet_dual import (DATA, DEV, DEV_FIELDS, check_row, index, load, metrics,
                                     numbers, paired_counts, rows, sha, total, write)


def run(data=DATA):
    path = data/"rhythm_context"
    tag = load(path/"complete.json")
    for f, key in (("fit.json","fit"),("pages.csv","pages"),("protocol.json","protocol")):
        assert sha(path/f)==tag[key]
    cfg = load(path/"protocol.json")
    prev = data/"rhythm_dev"
    assert cfg["source"]==sha(prev/"directions.json")
    assert load(prev/"directions.json")["pages"]==sha(prev/"directions_pages.csv")
    meta = load(path/"fit.json")
    assert meta["protocol"]==tag["protocol"] and (meta["seen"],meta["positives"])==(5259,1199)
    assert len(meta["losses"])==cfg["steps"]
    reference = index([v for v in rows(prev/"directions_pages.csv",3750)
                       if v["method"] in ("base","remove")],"arm","method","page")
    units = index(rows(path/"pages.csv",1500),"arm","method","page")
    out = []
    for a in cfg["models"]:
        expected = {i:r["panel"] for (arm,mode,i),r in reference.items() if arm==a and mode=="base"}
        assert len(expected)==375
        for m in ("base","remove",*cfg["rules"]):
            blocks = reference if m in ("base","remove") else units
            current = {}
            diffs = {}
            for i,p in expected.items():
                r = blocks[a,m,i]
                assert p==r["panel"]
                c = check_row(r,DEV_FIELDS)
                ref = numbers(reference[a,"base",i],DEV_FIELDS)
                for field in ("reference","pitch_matches","predicted","inputs","tokens","gold_third"):
                    assert c[field]==ref[field]
                assert c["pred_third"]==ref["pred_third"]+c["added"]-c["removed"]
                assert 0<=c["hits_third"]<=min(c["gold_third"],c["pred_third"])
                assert abs(c["matches"]-ref["matches"])<=c["added"]+c["removed"]
                diffs[i] = c["matches"]-ref["matches"]
                assert int(r["difference"])==diffs[i]
                current[i]=c
            for part in (*DEV,"combined"):
                sub = {i:v for i,v in current.items() if part=="combined" or part==expected[i]}
                pos = [r for r in sub.values() if r["gold_third"]]
                neg = [r for r in sub.values() if not r["gold_third"]]
                works = Counter()
                for i in sub:
                    works[i.split("/")[1]] += diffs[i]
                c = total(sub.values(),DEV_FIELDS)
                if part=="combined":
                    assert len(works)==100 and len(sub)==375
                    assert (c["inputs"],c["reference"],c["tokens"],c["gold_third"])==(1438,90731,378119,7371)
                out.append(dict(panel=part, arm=a,method=m,pages=len(sub),works=len(works),**c,**metrics(c),
                                negative_pages=len(neg),false_on_negative=sum(r["pred_third"] for r in neg),
                                positive_event_f1=metrics(total(pos))["event_f1"],
                                negative_event_f1=metrics(total(neg))["event_f1"],delta_matches=sum(works.values()),
                                **paired_counts(works.values(),"work")))
    write(path/"comparison.csv",out)
    look = index(out,"panel","arm","method")
    for r in out:
        if r["panel"]!="combined":
            continue
        b = look["combined",r["arm"],"base"]
        t = look["combined",r["arm"],"remove"]
        passes = r["event_f1"]>max(b["event_f1"],t["event_f1"]) and r["hits_third"]>=b["hits_third"] and (
            r["false_on_negative"]<b["false_on_negative"])
        print(r["arm"],r["method"],"F1",round(r["event_f1"],4),"1/3 hits",r["hits_third"],
              "on negative",r["false_on_negative"],"delta matches",r["delta_matches"],
              "passes" if passes else "-")
    print("Verified 1,500 development rows, 32 summaries.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=DATA)
    run(p.parse_args().data)
