"""Verify label-recovery results and paired tile timing from the portable bundle.

Python 3.10+, standard library only. Run without flags to verify. --write
regenerates the seven rest recovery tables.
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import statistics

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("eventnet_recount", HERE / "recount.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
require = rc.require
REST = ("reference_rest","predicted_rest","matches_rest")
FIELDS = (*rc.FIELDS[:10], *REST, *rc.RHYTHM)
RECIPES = {
    "source": (0, 0, "source", rc.ARMS, ("vsm", "vsm4")),
    "mixed5": (5, 120, "source_replay", rc.MODELS, ("vsm", "vsm4")),
    "target5": (5, 120, "target_only", ("grammar","shared","dual"), ("vsm",)),
    "target50": (50, 720, "target_only", rc.ARMS, ("hvsm4","context")),
}
SUBSETS = {"main": {"main"}, "test": {"main","extra","new42","other"},
           "dev": {"dev30","dev70","dev120"}, "extra":{"extra"},"new42":{"new42"},"other":{"other"}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_id(recipe, arm, setting):
    k, steps, training, arms, views = RECIPES[recipe]
    require(arm in arms and setting in views, "Unexpected condition")
    view, correction = ("hvsm4","context") if setting=="context" else (setting,"none")
    return f"480-{k}-{steps}-{training}-{view}-{correction}-{arm}"


def verify_page(row, ref):
    require(all(type(n) is int and n>=0 for n in row.values()), "Noninteger or negative count")
    require([row[k] for k in ("inputs","reference","tokens")]==ref[2:], "Page reference mismatch")
    require(row["matches"]<=min(row["pitch_matches"],row["duration_matches"]) and
            max(row["pitch_matches"],row["duration_matches"])<=min(row["reference"],row["predicted"]),
            "Event match out of bounds")
    gold,pred,hits = [row[k] for k in REST]
    require(hits<=min(gold,pred) and 0<=row["matches"]-hits<=min(
        row["reference"]-gold,row["predicted"]-pred), "Rest/note partition mismatch")
    if "hits_third" in row:
        require(row["hits_third"]<=min(row["gold_third"],row["pred_third"]), "Invalid 1/3 count")


def summary(items, refs, panel, heading):
    pages = {u:row for u,row in items.items() if refs[u][0] in SUBSETS[panel]}
    require(set(pages)=={u for u,r in refs.items() if r[0] in SUBSETS[panel]}, "Incomplete page set")
    works = defaultdict(Counter)
    for u,row in pages.items():
        works[refs[u][1]].update(row)
    c = rc.sum_counts(pages.values(),FIELDS[:-5])
    base = rc.level(panel,c,pages,works)
    rests = {k:c[k+"_rest"] for k in rc.UNIT}
    notes = {k:c[k]-rests[k] for k in rc.UNIT}
    res = dict(**heading,**base,reference_note=notes["reference"],predicted_note=notes["predicted"],
               matches_note=notes["matches"],rest_f1=rc.score(rests),note_f1=rc.score(notes),
               rest_precision=100*rests["matches"]/max(1,rests["predicted"]),
               rest_recall=100*rests["matches"]/max(1,rests["reference"]))
    return res,works,pages


def compare(label,left,right):
    new,w1,p1 = left
    old,w0,p0 = right
    require(all(new[k]==old[k] for k in ("panel","pages","works","inputs","reference","tokens",
                                          "reference_rest")), "Different panels")
    diffs = {f"delta_{k}":new[k]-old[k] for k in ("event_f1","rest_f1","note_f1","ser","pitch_f1",
             "duration_f1","precision","recall","matches","predicted","matches_rest","predicted_rest",
             "matches_note","predicted_note")}
    return dict(panel=new["panel"],recipe=new["recipe"],setting=new["setting"],comparison=label,
        baseline_recipe=old["recipe"],baseline_setting=old["setting"],
        arm=new["arm"],baseline_arm=old["arm"],labels=new["labels"],baseline_labels=old["labels"],
        baseline_f1=old["event_f1"],event_f1=new["event_f1"],**diffs,
        **rc.wins(w1,w0,"work"),**rc.wins(p1,p0,"page"))


def verify_support(data):
    target=data["target"]
    source=data["source"]
    require(len(target)==2 and len(source)==3,"Support rows")
    for r,expected in zip(target,((5,14,58,47,46),(50,184,854,666,629)),strict=True):
        require(tuple(r[k] for k in ("pages","inputs","rests","aligned","used"))==expected,"Support mismatch")
        require(r["rest_x"]==r["rest_labels"]==0 and r["aligned"]-r["shape_rejected"]==r["used"] and
                r["rests"]==r["used"]+r["still_unlocated"]==r["aligned"]+r["unresolved"],"Alignment counts")
    require({r["dataset"]:(r["rest_reference"],r["original_rests"],r["accepted"]) for r in source}==
            {"GrandStaff-LMX":(931,0,188),"DoReMi":(757,33,722),"Kozeluh":(529,524,0)},"Source counts")
    for r in source:
        require(r["inputs"]==160 and r["used_rests"]==r["original_rests"]+r["accepted"]<=
                r["original_rests"]+r["added"]<=r["rest_reference"],"Invalid source adjustment")
    return target,source


def zeus_comparisons(archive,results,refs):
    """Published/readout Zeus under the same support budget and paired pages."""
    z={b["meta"]["shots"]:rc.unpack(b,refs) for b in archive["cells"]
       if b["split"]=="test" and b["meta"]["arm"]=="zeus"}
    require(set(z)=={0,5,50},"Zeus budgets")
    records=[]
    for (panel,recipe,setting,arm,labels),(_,_,pred) in sorted(results.items()):
        if panel!="test" or arm!="dual" or labels=="original":
            continue
        k=RECIPES[recipe][0]
        comp=z[k]
        require(pred.keys()==comp.keys(),"Different test pages")
        bad={u for u,c in comp.items() if c["capped"] or c["failed"] or c["conversion_failed"]}
        for rule in ("all","omit_zeus_capped_or_failed_pages"):
            units=sorted(pred.keys() if rule=="all" else pred.keys()-bad)
            left=rc.sum_counts([pred[u] for u in units],rc.FIELDS[:10])
            right=rc.sum_counts([comp[u] for u in units],rc.FIELDS)
            require(all(left[f]==right[f] for f in ("reference","inputs","tokens")),"Different references")
            works=[defaultdict(Counter),defaultdict(Counter)]
            for arm_idx,entries in enumerate((pred,comp)):
                for u in units:
                    works[arm_idx][refs[u][1]].update(entries[u])
            records.append(dict(recipe=recipe,setting=setting,labels=labels,shots=k,rule=rule,
                excluded_pages=len(pred)-len(units),pages=len(units),works=len(works[0]),
                reference=left["reference"],inputs=left["inputs"],tokens=left["tokens"],
                zeus_capped=right["capped"],zeus_failed=right["failed"],
                dual_f1=rc.score(left),zeus_f1=rc.score(right),delta_f1=rc.score(left)-rc.score(right),
                dual_ser=100*left["edit"]/left["tokens"],zeus_ser=100*right["edit"]/right["tokens"],
                delta_ser=100*(left["edit"]-right["edit"])/left["tokens"],
                **rc.wins(*works,"work")))
    require(len(records)==18,"Zeus table coverage")
    return records


def recount(data,original):
    target,source=verify_support(data)
    refs=original["references"]
    old={(b["split"],b["meta"]["run"]):b for b in original["cells"]}
    allkeys={(split,recipe,arm,view) for recipe,(_,_,_,arms,views) in RECIPES.items()
             for arm in arms for view in views for split in (["test"] if recipe=="source" else ["test","dev"])}
    allkeys.update((split,"joint5",arm,view) for arm in rc.ARMS for view in ("vsm","vsm4")
                   for split in ("test","dev"))
    used=set()
    rest_refs,results={},{}
    for b in data["cells"]:
        split,recipe,arm,setting = key = tuple(b["key"])
        require(key in allkeys and key not in used,"Duplicate/unregistered condition")
        used.add(key)
        joint=recipe=="joint5"
        if joint:
            recipe="mixed5"
        name=run_id(recipe,arm,setting)
        match=old.get((split,name))
        missing=(split=="dev" and recipe=="target50" and arm in ("grammar","grammar_modern"))
        require((match is None)==missing,"Missing baseline")
        require(len(b["checkpoint"])==64 and b["threshold"]>0, "Invalid fit metadata")
        if match:
            require(match["meta"]["checkpoint"]==b["original"],"Baseline checkpoint mismatch")
        cols=FIELDS+(REST if match else ())
        current,prior={},rc.unpack(match,refs) if match else {}
        for unit,*values in b["pages"]:
            require(unit in refs and unit not in current and refs[unit][0] in SUBSETS[split],"Page mismatch")
            require(len(values)==len(cols),"Missing fields")
            c=current[unit]=dict(zip(FIELDS,values[:len(FIELDS)],strict=True))
            verify_page(c,refs[unit])
            require(rest_refs.setdefault(unit,c["reference_rest"])==c["reference_rest"],"Rest reference drift")
            if match:
                prior[unit].update(dict(zip(REST,values[len(FIELDS):],strict=True)))
                verify_page(prior[unit],refs[unit])
                require(prior[unit]["reference_rest"]==c["reference_rest"],"Unpaired rest truth")
        require(not match or current.keys()==prior.keys(),"Unpaired pages")
        for panel in (("main","test") if split=="test" else ("dev",)):
            variants=(("joint",current),) if joint else (("original",prior),("repaired",current))
            for labels,items in variants:
                if not items:
                    continue
                ck,t=(b["checkpoint"],b["threshold"]) if labels!="original" else (b["original"],match["meta"]["threshold"])
                head=dict(recipe=recipe,setting=setting,arm=arm,labels=labels,original_run=name,
                          seed=77142,threshold=t,checkpoint=ck)
                results[panel,recipe,setting,arm,labels]=summary(items,refs,panel,head)
    require(used==allkeys and len(rest_refs)==782 and len(results)==178,"Coverage")
    tables,paired,subsets,rhythm=[],[],[],[]
    for key,row in sorted(results.items()):
        panel,recipe,setting,arm,labels=key
        tables.append(row[0])
        if panel=="test":
            head={k:row[0][k] for k in ("recipe","setting","arm","labels","original_run","seed","threshold","checkpoint")}
            for part in ("main","extra","new42","other"):
                sub=summary(row[2],refs,part,head)[0]
                if part=="main":
                    require(sub==results[part,recipe,setting,arm,labels][0],"Main partition mismatch")
                subsets.append(sub)
        if recipe=="target50":
            items=list(row[2].values())
            positive=[c for c in items if c["gold_third"]]
            negative=[c for c in items if not c["gold_third"]]
            rhythm.append(dict(**row[0],**rc.sum_counts(items,rc.RHYTHM),
                     positive_pages=len(positive),negative_pages=len(negative),
                     false_thirds=sum(v["pred_third"] for v in negative),
                     positive_event_f1=rc.score(rc.sum_counts(positive,rc.UNIT)) if positive else "",
                     negative_event_f1=rc.score(rc.sum_counts(negative,rc.UNIT)) if negative else ""))
        if labels=="original":
            continue
        def pair(label,other):
            if other in results:
                paired.append(compare(label,row,results[other]))
        pair("same_model_before_repair",(*key[:-1],"original"))
        if labels=="joint":
            pair("joint_vs_support_repair",(*key[:-1],"repaired"))
            if panel!="dev":
                pair("five_page_adaptation_and_memory",(panel,"source",setting,arm,"repaired"))
        if arm!="grammar":
            pair("same_repair_vs_cnn",(*key[:3],"grammar",labels))
        if arm=="dual":
            pair("same_repair_vs_mean",(*key[:3],"shared",labels))
        if recipe=="mixed5" and setting=="vsm" and labels=="repaired" and arm in ("dual","shared","grammar"):
            pair("repaired_replay_vs_target",(panel,"target5","vsm",arm,labels))
        if setting=="vsm4":
            pair("same_repair_four_vs_one",(panel,recipe,"vsm",arm,labels))
        if setting=="context":
            pair("same_repair_context",(panel,recipe,"hvsm4",arm,labels))
            before = results[panel,recipe,"hvsm4",arm,labels]
            for pg,c in row[2].items():
                require(all(c[k]==before[2][pg][k] for k in (*REST,"predicted","pitch_matches")),
                        "Context changed rests, count or pitch")
    require(len(subsets)==264 and len(rhythm)==44,"Missing subpanels")
    return {"rest_repair.csv":tables,"rest_paired.csv":paired,"rest_subsets.csv":subsets,
            "rest_zeus.csv":zeus_comparisons(original,results,refs),
            "rest_rhythm.csv":rhythm,
            "rest_support.csv":target,"source_rest_support.csv":source}


def verify_packed(folder):
    p=folder/"packed"
    timing=json.loads((p/"timing.json").read_bytes())
    check=json.loads((p/"correctness.json").read_bytes())
    require(timing["code"]==check["code"] and timing["blocks_sha256"]==digest(p/"blocks.csv"),"Timing inputs")
    trials=check["results"]
    require(len(trials)==4 and sum(r["events"] for r in trials)==7053,"Packed coverage")
    repaired=json.loads((p/"repair.json").read_bytes())
    require(all(repaired["code"][k]==h for k,h in check["code"].items()),"Packed code mismatch")
    extra=repaired["results"]
    require(len(extra)==5 and sum(r["events"] for r in extra)==9364,"Repaired packed coverage")
    require({r["recipe"] for r in extra}=={"source","mixed5","target5","target50","joint5"},"Missing fits")
    for r in [*trials,*extra]:
        require(r["inputs"]==r["xml_equal"]==34,"XML mismatch")
        for k in ("packed_vs_reference","vs_archived"):
            require(r[k]=={"identical":34,"sizes_changed":0,"event_differences":0,"max_conf_delta":0.},
                    "Inference drift")
    with (p/"blocks.csv").open(encoding="utf-8-sig",newline="") as f:
        cells=list(csv.DictReader(f))
    require(len(cells)==80 and timing["blocks"]==20,"Timing blocks")
    for r in timing["results"]:
        for which,tag in enumerate(("reference_ms","packed_ms")):
            block=[c for c in cells if int(c["batch"])==r["batch"] and int(c["packed"])==which]
            require(sorted(int(c["block"]) for c in block)==list(range(20)),"Missing paired trial")
            require(statistics.median(float(c["ms"]) for c in block)==r[tag],"Median mismatch")
        require(abs(100*(1-r["packed_ms"]/r["reference_ms"])-r["percent_saved"])<1e-8,"Timing change")


def run(folder=HERE,write=False):
    cfg=json.loads((folder/"rest_protocol.json").read_bytes())
    for file,h in cfg["inputs"].items():
        require(digest(folder/file)==h,"Digest mismatch: "+file)
    verify_packed(folder)
    data,original=[json.loads(gzip.decompress((folder/file).read_bytes()))
                   for file in ("rest_counts.json.gz","page_counts.json.gz")]
    result=recount(data,original)
    for name,table in result.items():
        path=folder/name
        content=rc.csv_bytes(table)
        if write:
            path.write_bytes(content)
        require(path.read_bytes().replace(b"\r\n",b"\n")==content,"Changed table: "+name)
        print(name,len(table))
    print("Rest recovery and paired timing OK.")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    run(write=parser.parse_args().write)
