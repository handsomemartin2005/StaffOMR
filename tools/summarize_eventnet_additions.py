"""Reconstruct additional development controls, sequence errors and replay results."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

from summarize_eventnet_dual import (DATA, DEV, TEST, DEV_FIELDS, EVENT, metrics, rows, check_row,
                                     index, group, paired_counts, numbers, total, write, load, sha)
from summarize_eventnet_matched import locked,reference

SETTINGS = {"matched":("shots","steps","setting"),"source_budget":("size","setting"),
            "replay":("mode","bank"),"one_page":("shots","bank")}
SIZES = {"matched":60,"source_budget":8,"one_page":6,"replay":14}
COUNTS = (*EVENT,"edit","tokens","inputs","empty","conversion_failed")


def controls(data):
    folder = data/"context_ablation"
    done = load(folder/"complete.json")
    assert done["protocol"]==sha(folder/"protocol.json") and done["pages"]==sha(folder/"pages.csv")
    cfg=load(folder/"protocol.json")
    assert cfg["parent"]==sha(data/"rhythm_context/complete.json")
    parent=load(data/"rhythm_context/fit.json")
    for mode,h in done["training"].items():
        p=folder/mode/"fit.json"
        m=load(p)
        assert sha(p)==h and m["protocol"]==done["protocol"]
        assert all(m[k]==parent[k] for k in ("parameters","seen","positive_works","positives"))
    base=[r for r in rows(data/"rhythm_dev/directions_pages.csv") if r["arm"]=="dual" and r["method"]=="base"]
    full=[r for r in rows(data/"rhythm_context/pages.csv") if r["arm"]=="dual" and r["method"]=="context"]
    conditions=group(base+full+rows(folder/"pages.csv",750),"method")
    old=index(base,"page")
    result=[]
    for name in ("base","center","one_staff","context"):
        cur=conditions[name,]
        assert old.keys()==index(cur,"page").keys() and len(cur)==375
        for r in cur:
            c=check_row(r,DEV_FIELDS)
            b=numbers(old[r["page"],],DEV_FIELDS)
            assert all(c[k]==b[k] for k in ("inputs","predicted","pitch_matches","reference","tokens","gold_third"))
            assert c["pred_third"]==b["pred_third"]+c["added"]-c["removed"]
            assert abs(c["matches"]-b["matches"])<=c["added"]+c["removed"]
        for p in (*DEV,"combined"):
            items=[r for r in cur if p=="combined" or r["panel"]==p]
            negative=[r for r in items if not int(r["gold_third"])]
            pos=[r for r in items if int(r["gold_third"])]
            c=total(items,DEV_FIELDS)
            result.append(dict(panel=p,method=name,pages=len(items),**c,**metrics(c),
                               positive_event_f1=metrics(total(pos))["event_f1"],
                               false_on_negative=sum(int(v["pred_third"]) for v in negative)))
            if p=="combined":
                print(name,"F1",round(result[-1]["event_f1"],4),"1/3 hits",c["hits_third"],
                      "negative errors",result[-1]["false_on_negative"])
    write(folder/"comparison.csv",result)


def sequences(data,name):
    base=data/name
    folder=data/"sequence"/name
    expected=SIZES[name]
    done=load(folder/"complete.json")
    assert done["protocol"]==sha(folder/"protocol.json")
    cfg=load(folder/"protocol.json")
    assert cfg["origin"]==sha(base/"complete.json")
    assert cfg["scorer"]==sha(data/"supplement/scored/protocol.json") and cfg["expected"]==4*expected
    for k in ("pages","scores"):
        assert done[k]==sha(folder/(k+".csv"))
        assert load(base/"complete.json")[k]==sha(base/(k+".csv"))
    spec=SETTINGS[name]
    def prep(r):
        return "_".join(r[k] for k in spec)
    prior={(r["panel"],r["arm"],prep(r),r["page"]):r for r in rows(base/"pages.csv")}
    sources={(r["panel"],r["arm"],prep(r)):r for r in rows(base/"scores.csv")}
    ref=index([r for r in rows(data/"supplement/scored/pages.csv") if r["case"]=="zero" and
               r["panel"]=="test" and r["arm"]=="dual" and r["setting"]=="vsm4"],"page")
    old=index(rows(folder/"scores.csv",4*expected),"panel","arm","setting")
    counts=group(rows(folder/"pages.csv",407*expected),"panel","arm","setting")
    assert old.keys()==counts.keys()
    table=[]
    for key,r in old.items():
        raw=counts[key]
        assert r["predictions"]==sources[key]["predictions"]
        assert total(raw,COUNTS)==numbers(r,COUNTS) and numbers(r,EVENT)==numbers(sources[key],EVENT)
        for x in raw:
            assert numbers(x,EVENT)==numbers(prior[*key,x["page"]],EVENT)
            assert all(x[f]==ref[x["page"],][f] for f in ("reference","inputs","tokens"))
            assert abs(float(x["ser"])-100*int(x["edit"])/int(x["tokens"]))<1e-8
    assert sum(int(v["conversion_failed"]) for v in old.values())==len(done["failures"])
    for (arm,setting),units in group(list(old.values()),"arm","setting").items():
        all_units=[v for p in TEST for v in counts[p,arm,setting]]
        assert index(all_units,"page").keys()==ref.keys()
        for part in ("main","test"):
            sub=all_units if part=="test" else counts[part,arm,setting]
            c=total(sub,COUNTS)
            assert c["tokens"]==(405104 if part=="test" else 7662)
            table.append(dict(panel=part,arm=arm,setting=setting,pages=len(sub),**c,**metrics(c)))
    assert len(table)==2*expected
    write(folder/"comparison.csv",table)
    print("Validated",name,len(old),"sequence scores,",407*expected,"pages,",len(done["failures"]),"failures.")
    return old,counts


def replay(data):
    root=data/"replay"
    cfg=locked(root)
    assert cfg["matched"]==sha(data/"matched/complete.json") and cfg["single"]==sha(data/"one_page/complete.json")
    train=index(rows(root/"training.csv",6),"arm","mode")
    for (a,m),r in train.items():
        assert int(r["source_tiles"])+int(r["target_tiles"])==2880
        assert int(r["target_tiles"])==(0 if m=="continue" else 720)
        assert r["parent"]==cfg["origin"][a+"/0"]
        assert r["support"]==r["seen_support"]==dict(mixed1="4",mixed5="14",**{"continue":"0"})[m]
        assert all(r[f]==train["dual",m][f] for f in ("stream","steps","batch","threshold","seed","seen_source"))
        assert int(r["steps"])==120 and int(r["batch"])==24 and float(r["threshold"])==.25
    ref=reference(data)
    allsets={}
    for name in ("matched","one_page","replay"):
        scores,groups=sequences(data,name)
        for (p,a,s),rows_ in groups.items():
            if a not in cfg["models"]:
                continue
            if name=="matched":
                if s not in ("0_0_vsm","1_120_vsm","5_120_vsm"):
                    continue
                k=s.split("_")[0]
                mode,bank=(("source","0") if k=="0" else ("target"+k,k))
            elif name=="one_page":
                mode,bank={"0_target":("source","1"),"1_source":("target1","0")}[s]
            else:
                mode,bank=s.split("_")
            key=a,mode,bank
            c=allsets.setdefault(key,{})
            for v in rows_:
                i=v["page"]
                assert i not in c and ref[i]==(p,int(v["reference"]),int(v["inputs"]))
                c[i]=numbers(v,COUNTS)
    assert len(allsets)==24
    result=[]
    for (a,mode,bank),units in allsets.items():
        assert units.keys()==ref.keys()
        base=allsets[a,mode,"0"]
        for i,v in units.items():
            assert all(base[i][f]==v[f] for f in ("inputs","reference","tokens","predicted","duration_matches"))
        for part in (*TEST,"test"):
            sub={i:r for i,r in units.items() if part=="test" or ref[i][0]==part}
            c=total(sub.values(),COUNTS)
            compare="target"+mode[-1] if mode.startswith("mixed") else "source"
            comp={i:allsets[a,compare,bank][i] for i in sub}
            gaps=defaultdict(lambda:[Counter(),Counter()])
            for i,v in sub.items():
                parts=gaps[i.split("/")[1]]
                parts[0].update(v)
                parts[1].update(comp[i])
            diffs=[metrics(x)["event_f1"]-metrics(y)["event_f1"] for x,y in gaps.values()]
            result.append(dict(panel=part,arm=a,mode=mode,bank=bank,pages=len(sub),works=len(gaps),**c,
                          **metrics(c),comparison=compare,delta_event_f1=metrics(c)["event_f1"]-metrics(total(comp.values(),COUNTS))["event_f1"],
                          **paired_counts(diffs,"work")))
            if part=="test" and a=="dual":
                print(a,mode,bank,round(metrics(c)["event_f1"],4),"SER",round(metrics(c)["ser"],4))
    assert len(result)==120
    write(root/"comparison.csv",result)
    print("Verified 24 replay and control configurations using 407 pages.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--only",choices=(*SETTINGS,"controls"))
    args=p.parse_args()
    if args.only in ("controls",None):
        controls(args.data)
    if args.only in ("source_budget",None):
        sequences(args.data,"source_budget")
    if args.only in ("replay",None):
        replay(args.data)
    if args.only in ("matched","one_page"):
        sequences(args.data,args.only)
