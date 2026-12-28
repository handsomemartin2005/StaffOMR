"""Portable recount for all support-matched low-label mixed batches and timing."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import statistics
from summarize_eventnet_dual import (ARMS, TEST, DATA, DEV, index, group, rows, sha, load,
                                     numbers, total, metrics, write, paired_counts, check_row)
from summarize_eventnet_matched import locked,reference
from summarize_eventnet_additions import COUNTS


def compare(a,b,field):
    aggregate=defaultdict(lambda:[Counter(),Counter()])
    for pg,v in a.items():
        left,right=aggregate[pg.split("/")[1] if field=="work" else pg]
        left.update(v)
        right.update(b[pg])
    return paired_counts([metrics(v)["event_f1"]-metrics(w)["event_f1"] for v,w in aggregate.values()],field)


def timing(data):
    base=data/"timing"
    spec=load(base/"protocol.json")
    assert spec["source"]==sha(data/"matched/training.csv")
    for key,h in load(base/"complete.json").items():
        assert h==sha(base/(key+(".json" if key=="protocol" else ".csv")))
    blocks=group(rows(base/"blocks.csv",160),"batch","arm")
    for r in rows(base/"summary.csv",8):
        traces=blocks[r["batch"],r["arm"]]
        assert len(traces)==spec["blocks"]==20
        assert Counter(v["position"] for v in traces)=={str(i):5 for i in range(4)}
        ms=statistics.median(float(v["ms"]) for v in traces)
        assert ms==float(r["median_ms"]) and float(r["tiles_per_s"])==1000*int(r["batch"])/ms
    print("Verified 160 timing blocks.")


def dev_check(data):
    root=data/"replay_dev"
    cfg=load(root/"protocol.json")
    done=load(root/"complete.json")
    assert done["protocol"]==sha(root/"protocol.json")
    assert cfg["replay"]==sha(data/"replay_controls/complete.json")
    context=load(data/"rhythm_context/protocol.json")
    assert cfg["remaining"]==context["last"] and cfg["development"]==context["development"]
    assert all(done[f]==sha(root/(f+".csv")) for f in ("pages","scores"))
    prior=index(rows(data/"matched/training.csv",35),"arm","shots","steps")
    mixed=index(rows(data/"replay_controls/training.csv",20),"arm","shots")
    anchors=index([v for v in rows(data/"rhythm_dev/directions_pages.csv") if
                   v["arm"]=="dual" and v["method"]=="base"],"page")
    dev30=index([v for v in rows(data/"supplement/scored/pages.csv") if v["panel"]=="dev30"
                 and v["case"]=="five" and v["setting"]=="vsm"],"arm","page")
    test_works={i.split("/")[1] for i in reference(data)}
    dev_works={i.split("/")[1] for i, in anchors}
    assert len(test_works)==len(dev_works)==100 and not test_works & dev_works
    scores=index(rows(root/"scores.csv",30),"arm","mode","panel")
    pages=group(rows(root/"pages.csv",3750),"arm","mode","panel")
    tables={}
    out=[]
    for a in (*ARMS,"swap"):
        for mode in ("target","mixed"):
            ck=mixed[a,"5"] if mode=="mixed" else prior[a,"5","120"]
            block={}
            for p in DEV:
                record=scores[a,mode,p]
                pg=pages[a,mode,p]
                assert ck["checkpoint"]==cfg["checkpoints"][a+"/"+mode]==record["checkpoint"]
                assert int(record["pages"])==len(pg) and check_row(record,COUNTS)==total(pg,COUNTS)
                reuse=p=="dev30" and a in ARMS and mode=="target"
                assert int(record["reuse"])==int(reuse)
                for v in pg:
                    i=v["page"]
                    assert i not in block and all(v[f]==anchors[i,][f] for f in ("panel","inputs","tokens","reference"))
                    block[i]=check_row(v,COUNTS)
                    if reuse:
                        assert numbers(dev30[a,i],COUNTS)==block[i]
            assert {(i,) for i in block}==anchors.keys()
            c=total(block.values(),COUNTS)
            assert (c["reference"],c["tokens"],c["inputs"])==(90731,378119,1438)
            tables[a,mode]=block
            out.append(dict(arm=a,mode=mode,pages=len(block),works=len(dev_works),**c,**metrics(c)))
            print("Dev",mode,a,round(metrics(c)["event_f1"],4),round(metrics(c)["ser"],4))
    write(root/"comparison.csv",out)
    pairs=[]
    for a,m in [("dual","target"),*((arm,"mixed") for arm in ("grammar","grammar_modern","shared","swap"))]:
        x,y=tables["dual","mixed"],tables[a,m]
        left,right=[metrics(total(v.values(),COUNTS)) for v in (x,y)]
        pairs.append(dict(arm="dual",mode="mixed",comparison=a,other=m,
                          **{"delta_"+f:left[f]-right[f] for f in left},
                          **compare(x,y,"work"),**compare(x,y,"page")))
    write(root/"paired.csv",pairs)
    print("Verified 3750 development page rows. All 100 works disjoint from test.")


def run(data=DATA):
    timing(data)
    root=data/"replay_controls"
    cfg=locked(root)
    for k,h in cfg["parents"].items():
        assert sha(data/k/"complete.json")==h
    assert cfg["replay"]==sha(data/"replay/protocol.json")
    assert cfg["manifest"]==load(data/"audit.json")["manifest"]
    models=(*ARMS,"swap")
    sizes={"1":4,"5":14,"10":34,"20":70}
    assert cfg["sizes"]==sizes and set(cfg["models"])==set(models)
    sources=index(rows(data/"matched/training.csv",35),"arm","shots","steps")
    prior=index(rows(data/"replay/training.csv",6),"arm","mode")
    trained=index(rows(root/"training.csv",20),"arm","shots")
    anchors=reference(data)
    old=index(rows(data/"sequence/replay/pages.csv",5698),"arm","setting","page")
    previous=index(rows(data/"sequence/matched/pages.csv",24420),"arm","setting","page")
    scores=index(rows(root/"scores.csv",80),"arm","shots","panel")
    pieces=group(rows(root/"pages.csv",8140),"arm","shots","panel")
    assert pieces.keys()==scores.keys()
    assert sum(int(r["reuse"]) for r in scores.values())==16
    tables={}
    for k,n in sizes.items():
        for a in models:
            r=trained[a,k]
            assert r["parent"]==sources[a,"0","0"]["checkpoint"]==cfg["origin"][a]
            assert r["parameters"]==sources[a,k,"120"]["parameters"]
            assert r["support"]==r["seen_support"]==str(n) and r["source"]=="480"
            assert r["mode"]=="mixed"+k and int(r["steps"])==120 and int(r["batch"])==24
            assert r["source_tiles"]=="2160" and r["target_tiles"]=="720"
            assert float(r["lr"])==.00035 and float(r["threshold"])==.25 and int(r["seed"])==77142
            assert all(r[f]==trained["dual",k][f] for f in ("seen_source","stream"))
            reused=a+"/"+k in cfg["inherited"]
            if reused:
                assert all(r[f]==v for f,v in prior[a,"mixed"+k].items())
            target={}
            mixed={}
            for p in TEST:
                s=scores[a,k,p]
                assert s["checkpoint"]==r["checkpoint"] and int(s["reuse"])==int(reused)
                records=pieces[a,k,p]
                assert len(records)==int(s["pages"])
                assert check_row(s,COUNTS)==total(records,COUNTS)
                for v in records:
                    pg=v["page"]
                    assert pg not in mixed and anchors[pg]==(p,int(v["reference"]),int(v["inputs"]))
                    c=check_row(v,COUNTS)
                    b=numbers(previous[a,k+"_120_vsm",pg],COUNTS)
                    assert all(c[f]==b[f] for f in ("inputs","tokens","reference"))
                    if reused:
                        assert c==numbers(old[a,"mixed"+k+"_"+k,pg],COUNTS)
                    target[pg]=b
                    mixed[pg]=c
            assert mixed.keys()==anchors.keys()
            assert total(mixed.values(),COUNTS)["tokens"]==405104
            tables[k,a,"target"]=target
            tables[k,a,"mixed"]=mixed
    results=[]
    pairs=[]
    for (k,a,method),block in tables.items():
        for panel in (*TEST,"test"):
            use={pg:v for pg,v in block.items() if panel=="test" or anchors[pg][0]==panel}
            c=total(use.values(),COUNTS)
            score=metrics(c)
            label=dict(panel=panel,arm=a,shots=k,mode=method)
            results.append(dict(**label,works=len({pg.split("/")[1] for pg in use}),pages=len(use),**c,**score))
            links=[]
            if method=="mixed":
                links.append((a,"target"))
            if a=="dual":
                links.extend((other,method) for other in models if a!=other)
            for arm,m in links:
                comp={pg:tables[k,arm,m][pg] for pg in use}
                base=metrics(total(comp.values(),COUNTS))
                pairs.append(dict(**label,comparison=arm,other=m,
                                  **{"delta_"+f:score[f]-base[f] for f in score},
                                  **compare(use,comp,"work"),**compare(use,comp,"page")))
            if panel=="test" and method=="mixed":
                print(k,a,round(score["event_f1"],3),round(score["ser"],3))
    assert len(results)==200 and len(pairs)==260
    write(root/"comparison.csv",results)
    write(root/"paired.csv",pairs)
    print("Verified 16 new and four existing mixed fits, 8140 mixed page counts and 8140 original rows.")
    dev_check(data)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=DATA)
    run(p.parse_args().data)
