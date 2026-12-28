"""Portable count checks for single-page adaptation and follow-up rhythm controls."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from summarize_eventnet_dual import (ARMS, DATA, TEST, EVENT, RAW, DEV_FIELDS, rows, index, group,
                                     numbers, total, metrics, check_row, write, sha, load, paired_counts)
from summarize_eventnet_matched import reference


def verify(root):
    files = load(root/"complete.json")
    for key in ("protocol","scores","pages"):
        assert files[key]==sha(root/(key+(".json" if key=="protocol" else ".csv")))
    return load(root/"protocol.json")


def rhythm(data=DATA):
    first = data/"rhythm_check_v2"
    second = data/"rhythm_controls"
    cfg = verify(first)
    assert cfg["development"]==sha(data/"rhythm_dev/directions.json")
    assert cfg["net"]==load(data/"rhythm_dev/fit.json")["checkpoint"]
    controls = verify(second)
    assert controls["previous"]==sha(first/"complete.json") and controls["model"]==cfg["net"]
    fields = ("panel","arm","method")
    scores = index(rows(first/"scores.csv",16)+rows(second/"scores.csv",32),*fields)
    grouped = group(rows(first/"pages.csv",407*4)+rows(second/"pages.csv",407*8),*fields)
    assert scores.keys()==grouped.keys()
    originals = index([r for r in rows(data/"supplement/scored/pages.csv") if r["case"]=="fifty" and
                       r["setting"]=="hvsm4" and r["panel"]=="test"],"arm","page")
    thirds = index([r for r in rows(data/"third_duration_pages.csv") if r["case"]=="fifty" and
                    r["setting"]=="hvsm4" and r["panel"]=="test"],"arm","page")
    reference_pages = reference(data)
    results = []
    for arm in ARMS:
        baseline = {}
        for mode in ("base","remove","all"):
            items = {}
            for part in TEST:
                key = part,arm,mode
                v = scores[key]
                entries = grouped[key]
                assert len(entries)==int(v["pages"])
                assert total(entries,DEV_FIELDS)==check_row(v,DEV_FIELDS)
                assert v["edits_file"]==scores[part,arm,"base"]["edits_file"]
                assert int(v["eligible"])==int(scores[part,arm,"base"]["pred_third"])
                for p in entries:
                    name = p["page"]
                    assert name not in items and reference_pages[name][0]==part
                    c = check_row(p,DEV_FIELDS)
                    if mode=="base":
                        assert numbers(c)==numbers(originals[arm,name])
                        ref = thirds[arm,name]
                        for f1,f2 in (("gold_third","reference"),("hits_third","event_matches"),
                                      ("pred_third","predicted")):
                            assert c[f1]==int(ref[f2])
                        baseline[name]=c
                    init = baseline[name]
                    assert all(c[f]==init[f] for f in ("reference","inputs","predicted","tokens","pitch_matches","gold_third"))
                    assert c["pred_third"]+c["removed"]==init["pred_third"] and c["added"]==0
                    assert 0<=c["hits_third"]<=min(init["hits_third"],c["pred_third"],c["gold_third"])
                    assert abs(c["matches"]-init["matches"])<=c["removed"]
                    if mode=="all":
                        assert not c["pred_third"]
                    items[name]=c
            assert items.keys()==reference_pages.keys()
            for panel in ("main","test","positive","negative"):
                sample = {i:v for i,v in items.items() if panel=="test" or
                          (panel=="main" and reference_pages[i][0]=="main") or
                          (panel=="positive" and v["gold_third"]) or (panel=="negative" and not v["gold_third"])}
                assert len(sample)=={"main":10,"test":407,"positive":64,"negative":343}[panel]
                delta = Counter()
                diffs = []
                for i,v in sample.items():
                    gap = v["matches"]-baseline[i]["matches"]
                    delta[i.split("/")[1]] += gap
                    diffs.append(gap)
                combined = total(sample.values(),DEV_FIELDS)
                results.append(dict(arm=arm,method=mode,panel=panel,works=len(delta),pages=len(sample),
                                    **combined,**metrics(combined),delta_matches=sum(diffs),
                                    negative_errors=sum(v["pred_third"] for v in sample.values() if not v["gold_third"]),
                                    **paired_counts(delta.values(),"work"),**paired_counts(diffs,"page")))
    write(second/"comparison.csv",results)
    print("Rhythm: verified 4,884 page scores, 48 panel totals, 4 original architectures, 2 controls.")


def one_page(data=DATA):
    base = data/"one_page"
    cfg = verify(base)
    for path,field in [("training.csv","training"),("budgets.csv","budget"),("matched/protocol.json","matched")]:
        assert cfg[field]==sha(data/path)
    ref = reference(data)
    fields = ("panel","arm","shots","bank")
    scores = index(rows(base/"scores.csv",30),*fields)
    values = group(rows(base/"pages.csv",3483),*fields)
    assert scores.keys()==values.keys()
    for key,r in scores.items():
        assert check_row(r,EVENT)==total(values[key],EVENT)
        assert int(r["pages"])==len(values[key])
    # Reuse the old diagonal cells and uncalibrated predictions without
    # adding a second run. Main uses underscored IDs in the original log.
    models = cfg["models"]
    for r in rows(data/"matched/pages.csv",24420):
        if r["arm"] in models and r["shots"] in ("0","1") and r["setting"] in ("raw","vsm"):
            bank = "raw" if r["setting"]=="raw" else ("source" if r["shots"]=="0" else "target")
            values[r["panel"],r["arm"],r["shots"],bank].append(r)
    for folder in ("eval","control"):
        for r in rows(data/folder/"pages.csv"):
            if r["arm"] in models and r["shots"]=="1" and r["setting"]=="raw":
                if r["panel"]=="main":
                    r["page"]=r["page"].replace("_","/")
                values[r["panel"],r["arm"],"1","raw"].append(r)
    assert len(values)==4*len(models)*6
    result = []
    for arm in models:
        for shots in ("0","1"):
            original = {}
            for bank in ("raw","source","target"):
                pack = {}
                for p in TEST:
                    for r in values[p,arm,shots,bank]:
                        i = r["page"]
                        c = check_row(r,EVENT)
                        assert i not in pack and ref[i][0:2]==(p,c["reference"])
                        if bank=="raw":
                            original[i]=c
                        assert all(c[k]==original[i][k] for k in ("reference","predicted","duration_matches"))
                        pack[i]=c
                assert pack.keys()==ref.keys()
                for panel in (*TEST,"test"):
                    sub = {i:v for i,v in pack.items() if panel=="test" or ref[i][0]==panel}
                    c = total(sub.values(),EVENT)
                    result.append(dict(panel=panel,arm=arm,shots=shots,bank=bank,pages=len(sub),
                                       inputs=sum(ref[i][2] for i in sub),**c,**metrics(c)))
    write(base/"comparison.csv",result)
    print("One page: verified 3,483 new page rows plus reused results. Rebuilt 18 configurations on 407 pages.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--rhythm-only",action="store_true")
    args = parser.parse_args()
    rhythm(args.data)
    if not args.rhythm_only:
        one_page(args.data)
