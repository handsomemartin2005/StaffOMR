"""Verify and reconstruct diagnostics from counts. No model code or data needed."""
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from summarize_eventnet_dual import (DATA, ARMS, TEST, EVENT, SHOTS, ENDPOINT,
                                     rows, index, group, numbers, check_row, total, load, sha,
                                     paired_counts, metrics, write)


def locked(folder):
    marker = load(folder / "complete.json")
    for name in ("training", "scores", "pages", "protocol"):
        path = folder / (name + (".json" if name=="protocol" else ".csv"))
        assert sha(path)==marker[name], path
    return load(folder/"protocol.json")


def reference(data):
    table = {}
    for r in rows(data/"supplement/scored/pages.csv",29540):
        if r["arm"]=="dual" and r["case"]=="zero" and r["setting"]=="vsm4" and r["panel"] in TEST:
            assert r["page"] not in table
            table[r["page"]] = (r["panel"],int(r["reference"]),int(r["inputs"]))
    assert len(table)==407 and sum(v[1] for v in table.values())==95369
    return table


def f1gap(a,b):
    x,y = numbers(a,EVENT),numbers(b,EVENT)
    return metrics(x)["event_f1"] - metrics(y)["event_f1"]


def audited_duration_deltas(base, summary):
    """Verify the single observed historical raw vs fresh VSM discrepancy.

    The prediction files predate this audit. Never modify either reading.
    All other pairs, all positions and all candidate totals remain strict.
    """
    drift = base/"drift.csv"
    assert sha(drift)=="bcabe29d3169451389b64874a9b782efc4c3ab7079658ac00b904966c11f88b8"
    table = index(rows(drift,32),"panel","arm","size")
    assert set(table)=={(p,a,n) for p in TEST for a in ARMS for n in ("120","240")}
    for (p,a,n), row in table.items():
        changed = (p,a,n)==("extra","grammar","120")
        for mode in ("raw","vsm"):
            r=summary[p,a,n,mode]
            assert r["predictions"]==row[mode] and r["predicted"]==row["candidates"]
            assert r["inputs"]==row["systems"]
        assert int(row["duration_changes"])==int(row["nonpitch_attribute_changes"])==int(changed)
        assert int(row["restore_delta_matches"])==int(row["restore_delta_duration_matches"])==-int(changed)
        if changed:
            assert row["locations"]=="samples_6569865_p2-s1#2"
            assert summary[p,a,n,"raw"]["reuse"]=="1" and summary[p,a,n,"vsm"]["reuse"]=="0"
            assert row["raw"]=="273ff52ed9835225ba72331271ecb5d9ec13985d039b351f4599974383fb10a0"
            assert row["vsm"]=="d420ec5bb2d0a5ed268d9c0b989370baa57f849105b6c8db2f1621229005d7c2"
    return {(("grammar","120","raw"),"samples/6569865/p2"):(252,253)}


def verify_grid(base, reference_pages, train, fields, designs, models):
    count = len(designs)
    summary = index(rows(base/"scores.csv",4*count), "panel",*fields)
    units = group(rows(base/"pages.csv",407*count),*fields)
    assert units.keys()==designs
    assert set(summary)=={(part,*key) for part in TEST for key in designs}
    outputs, works, by_unit = [], [], {}
    for key in sorted(designs):
        info = dict(zip(fields,key))
        training = train[key[:-1]]
        tabs = {p:summary[p,*key] for p in TEST}
        by_panel = group(units[key],"panel")
        by_work = defaultdict(Counter)
        pages = {}
        for p, r in tabs.items():
            assert r["threshold"]==training["threshold"]
            assert len(r["predictions"])==64 and r["reuse"] in ("0","1")
            assert check_row(r,EVENT)==total(by_panel[p,],EVENT)
            assert len(by_panel[p,])==int(r["pages"])
            assert sum(reference_pages[v["page"]][2] for v in by_panel[p,])==int(r["inputs"])
            for v in by_panel[p,]:
                i = v["page"]
                assert i not in pages and v["threshold"]==r["threshold"]
                assert reference_pages[i][:2]==(p,int(v["reference"]))
                pages[i] = check_row(v,EVENT)
                by_work[i.split("/")[1]].update(pages[i])
        assert pages.keys()==reference_pages.keys() and len(by_work)==100
        c = total(tabs.values(),EVENT)
        assert c==total(by_work.values(),EVENT)==total(pages.values(),EVENT)
        for work, v in sorted(by_work.items()):
            works.append(dict(**info,work=work,**v,**metrics(v)))
        assert sum(int(r["inputs"]) for r in tabs.values())==1493 and c["reference"]==95369
        outputs.append(dict(**info,panel="test",works=100,pages=407,inputs=1493,
                            threshold=training["threshold"],seed=training["seed"],
                            **c,**metrics(c),precision=100*c["matches"]/max(1,c["predicted"]),
                            recall=100*c["matches"]/c["reference"]))
        by_unit[key] = {"work":by_work,"page":pages}
    pairs = []
    lookup = index(outputs,*fields)
    for key, v in lookup.items():
        if v["arm"]!="dual":
            continue
        for arm in models:
            if arm=="dual":
                continue
            other = arm,*key[1:]
            a, b = by_unit[key], by_unit[other]
            record = dict(zip(fields,key))
            record["comparison"] = arm
            for label in ("work","page"):
                assert a[label].keys()==b[label].keys()
                diffs = [f1gap(a[label][i],b[label][i]) for i in a[label]]
                record.update(paired_counts(diffs,label))
            for metric in ("event_f1","pitch_f1","duration_f1","predicted","matches"):
                record["delta_"+metric]=v[metric]-lookup[other][metric]
            pairs.append(record)
    # Compare to a separately audited, exact list, never to a tolerance.
    drift = audited_duration_deltas(base,summary) if fields==("arm","size","setting") else {}
    observed = {}
    for key in designs:
        if key[-1]=="raw":
            original = by_unit[key]["page"]
            calibrated = by_unit[(*key[:-1],"vsm")]["page"]
            for i, v in original.items():
                assert all(v[f]==calibrated[i][f] for f in ("reference","predicted"))
                counts = v["duration_matches"],calibrated[i]["duration_matches"]
                if counts[0]!=counts[1]:
                    observed[key,i]=counts
    assert observed==drift, observed
    if observed:
        print("Historical raw vs fresh single-view VSM duration discrepancies, retained unchanged:",observed)
    write(base/"test.csv",outputs)
    write(base/"works.csv",works)
    write(base/"paired.csv",pairs)
    return lookup, summary, by_unit


def matched(data=DATA):
    base = data/"matched"
    cfg = locked(base)
    assert cfg["training"]==sha(data/"training.csv")
    assert cfg["panels"]==load(data/"audit.json")["manifest"]
    assert cfg["supplement"]==sha(data/"supplement/eventnet/protocol.json")
    train = index(rows(base/"training.csv",35),"arm","shots","steps")
    assert all({f:str(v) for f,v in r.items()}==train[r["arm"],str(r["shots"]),str(r["steps"])] for r in cfg["runs"])
    assert len({r["checkpoint"] for r in train.values()})==35
    for (arm,k,n), r in train.items():
        assert r["seed"]=="77142" and float(r["threshold"])==.25
        ref = train["dual",k,n]
        assert r["stream"]==ref["stream"] and r["inputs"]==ref["inputs"]
        assert int(r["inputs"])=={0:480,1:4,5:14,10:34,20:70,50:184}[int(k)]
        if arm in ("dual","shared","swap"):
            assert int(r["parameters"])==393050
    models = (*ARMS,"swap")
    grid = {tuple(map(str,row)) for row in cfg["grid"]}
    assert len(grid)==60 and {(*k,"vsm") for k in train}<=grid
    for c,(k,n) in SHOTS.items():
        for a in models:
            for s in ("raw",ENDPOINT[c]):
                assert (a,str(k),str(n),s) in grid
    tests, parts, units = verify_grid(base, reference(data), train, ("arm","shots","steps","setting"),grid,models)
    prior = rows(data/"full_test.csv",35)
    checked = 0
    for r in prior:
        if r["arm"]=="zeus" or r["setting"]=="hvsm":
            continue
        key = tuple(r[k] for k in ("arm","shots","steps","setting"))
        assert numbers(tests[key],EVENT)==numbers(r,EVENT)
        checked += 1
    assert checked==28
    hits = 0
    for r in rows(data/"supplement/scored/pages.csv",29540):
        if r["panel"]!="test" or r["arm"]=="zeus" or r["setting"]=="hvsm":
            continue
        key = tuple(r[k] for k in ("arm","shots","steps","setting"))
        assert units[key]["page"][r["page"]]==numbers(r,EVENT)
        hits+=1
    assert hits==407*checked
    for r in rows(data/"budgets.csv",128):
        key = tuple(r[k] for k in ("panel","arm","shots","steps","setting"))
        if key in parts:
            assert parts[key]["predictions"]==r["sha256"]
            assert numbers(parts[key],EVENT)==numbers(r,EVENT)
    print("Matched: verified 35 checkpoints in protocol, 240 scores, 24,420 page and 6,000 work rows;"
          " all 28 common 407-page totals and 11,396 prior page results match.")


def smaller(data=DATA):
    base = data/"source_budget"
    cfg = locked(base)
    assert cfg["panel"]==load(data/"audit.json")["manifest"]
    assert cfg["inputs"]==[120,240] and cfg["support"]==0
    train = index(rows(base/"training.csv",8),"arm","size")
    for (arm,n),r in train.items():
        ref = train["grammar",n]
        assert r["inputs"]==n and r["updates"]=="1200" and r["batch"]=="24"
        assert int(r["seed"])==cfg["selected"][n]["seed"]
        assert float(ref["source_validation"])==cfg["selected"][n]["source_validation"]
        assert all(r[k]==ref[k] for k in ("stream","staves","locations","seed"))
        assert int(r["historical"])==int(arm=="grammar")
    grid = {(arm,str(n),mode) for arm in ARMS for n in (120,240) for mode in ("raw","vsm","vsm4")}
    verify_grid(base,reference(data),train,("arm","size","setting"),grid,ARMS)
    print("Source size: verified 8 training records, 96 scores, 9,768 page and 2,400 work rows.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--matched-only",action="store_true")
    args=parser.parse_args()
    matched(args.data)
    if not args.matched_only:
        smaller(args.data)
