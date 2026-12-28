"""LMX error counts for the additional EventNet comparisons, without inference.

Reuse all previous system distances. For each newly scored prediction compute
event counts again and assert the frozen values agree before writing distances.
"""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

from acl_cohorts import ROOT, sha, load, save
from eventnet_dual_panels import SPEC, rows as members
from run_eventnet_dual import stage
from score_eventnet_dual import sc
from summarize_eventnet_dual import DATA, TEST, EVENT, numbers, total, rows, index, write

GROUPS = ("matched","one_page","source_budget","replay")
OUT=DATA/"sequence"
OLD=DATA/"supplement/scored"


def paths():
    known = {}
    for folder in ("eval","control","supplement/eventnet"):
        for r in rows(DATA/folder/"scores.csv"):
            known[r["sha256"]] = ROOT/r["path"]
    for k,n in ((0,0),(5,120),(50,720)):
        p=stage("swap",k,n==720)/"OLiMPiC_predictions.json"
        known[sha(p)] = p
    caches = {}
    for r in rows(OLD/"scores.csv"):
        if r["panel"]=="test" or r["arm"]=="zeus":
            continue
        path = OLD/r["panel"]/r["case"]/r["arm"]/(r["setting"]+".json")
        record = load(path)
        assert record["source"]["protocol"]==sha(OLD/"protocol.json")
        caches[record["source"]["sha256"]]=path
    return known,caches


def source(group,r,known):
    arm,p = r["arm"],r["panel"]
    top = DATA/group
    if group=="matched":
        k = r["shots"]+"_"+r["steps"]
        path = known.get(r["predictions"],top/p/arm/k/(r["setting"]+".json"))
        label = k+"_"+r["setting"]
    elif group=="one_page":
        path = top/p/arm/r["shots"]/(r["bank"]+".json")
        label = r["shots"]+"_"+r["bank"]
    elif group=="source_budget":
        path = top/"predictions"/p/r["size"]/arm/(r["setting"]+".json")
        label = r["size"]+"_"+r["setting"]
    else:
        path = top/"predictions"/p/arm/r["mode"]/(r["bank"]+".json")
        label = r["mode"]+"_"+r["bank"]
    assert sha(path)==r["predictions"],path
    return path,label


def fresh(pred,threshold,members):
    details = {}
    problems = []
    for i,values in pred.items():
        es=[e for e in values if e[0]>=threshold]
        p=Counter(sc.token(e[1],e[2]) for e in es)
        c=sc.counts(p,sc.gold(i))
        truth=sc.truth_seq(i)
        try:
            seq=sc.seq_from_events(es)
        except (ImportError,ModuleNotFoundError):
            raise
        except Exception as exc:
            problems.append([i,type(exc).__name__])
            c["conversion_failed"]=1
            seq=[]
        c.update(edit=sc.distance(seq,truth),tokens=len(truth),inputs=1,empty=int(not es))
        details[i]=c
    return details,problems


def run(group):
    folder = DATA/group
    out = OUT/group
    base = load(folder/"complete.json")
    assert sha(folder/"scores.csv")==base["scores"] and sha(folder/"pages.csv")==base["pages"]
    code = load(OLD/"protocol.json")["code"]
    for f in ("acl_rescore.py","staff_query_lmx.py","staff_query_evaluate.py"):
        assert code[f]==sha(ROOT/"tools"/f)
    assert code["Linearizer.py"]==sha(ROOT/".local-tools/olimpic-icdar24/app/linearization/Linearizer.py")
    bypart=defaultdict(dict)
    for r in members():
        if r["panel"] in TEST:
            i=r["id"]
            sc.R[i]=r
            path=ROOT/r["reference"]
            assert sha(path)==r["reference_sha256"] and sha(path.with_suffix(".lmx"))==r["lmx_sha256"]
            bypart[r["panel"]][i]=r["page"]
    known,caches = paths()
    table=[r for r in rows(folder/"scores.csv") if
          (group!="source_budget" or r["setting"]=="vsm4") and (group!="one_page" or r["bank"]!="raw")]
    assert len(table)==dict(matched=240,source_budget=32,one_page=24,replay=56)[group]
    cfg=dict(driver=sha(Path(__file__)),origin=sha(folder/"complete.json"),scorer=sha(OLD/"protocol.json"),
             corpus=sha(SPEC),scope=group,expected=len(table),rule="edit distance divided by all reference tokens")
    spec=out/"protocol.json"
    if spec.exists():
        assert load(spec)==cfg
    else:
        save(spec,cfg)
    pages,summary,problems=[],[],[]
    for r in table:
        arm,p=r["arm"],r["panel"]
        path,label=source(group,r,known)
        h=r["predictions"]
        t=float(r.get("threshold",.25))
        part=bypart[p]
        dest=out/"counts"/p/arm/(label+".json")
        if not dest.exists():
            if h in caches:
                old=load(caches[h])
                assert float(old["source"]["threshold"])==t and not old["failures"]
                details,issues=old["systems"],[]
            else:
                details,issues=fresh(load(path),t,part)
            assert details.keys()==part.keys()
            assert total(details.values(),EVENT)==numbers(r,EVENT)
            bypage=defaultdict(Counter)
            for i,v in details.items():
                bypage[part[i]].update(v)
            fields=(*EVENT,"inputs","edit","tokens","conversion_failed","empty")
            save(dest,dict(protocol=sha(spec),predictions=h,reuse=int(h in caches),issues=issues,
                           pages={i:numbers(c,fields) for i,c in bypage.items()}))
        data=load(dest)
        assert data["protocol"]==sha(spec) and data["predictions"]==h
        assert data["pages"].keys()==set(part.values())
        head=dict(panel=p,arm=arm,setting=label)
        cur=list(data["pages"].values())
        assert total(cur,EVENT)==numbers(r,EVENT)
        assert sum(v["inputs"] for v in cur)==len(part)
        c=total(cur,(*EVENT,"inputs","edit","tokens","conversion_failed","empty"))
        summary.append(dict(**head,pages=len(cur),predictions=h,reuse=data["reuse"],**c,ser=100*c["edit"]/c["tokens"]))
        for pg,vals in data["pages"].items():
            pages.append(dict(**head,page=pg,**vals,ser=100*vals["edit"]/vals["tokens"]))
        problems.extend([[p,arm,label,*b] for b in data["issues"]])
        if len(summary)%8==0 or len(summary)==len(table):
            print(group,len(summary),"/",len(table),p,arm,label,"SER",round(summary[-1]["ser"],3),flush=True)
    write(out/"scores.csv",summary)
    write(out/"pages.csv",pages)
    save(out/"complete.json",dict(protocol=sha(spec),scores=sha(out/"scores.csv"),
                                  pages=sha(out/"pages.csv"),failures=problems))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("group",choices=GROUPS,nargs="+")
    for group in parser.parse_args().group:
        run(group)
