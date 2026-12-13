"""Measure content, visible-domain routing, transcription structure and rest metrics per input."""
import argparse
import json
import re
import time
from collections import defaultdict,Counter
from pathlib import Path
import cv2
import numpy as np
from evaluate_all_local import DEST as ALL,ROOT,score,save
from staff_query_repaired import DEST
from adaptive_staff_alter import apply_gate,signature
from staff_query_evaluate import score_xml
from rebuttal_metrics import xml_root,measure_onset_tokens,kern_measure_onset_tokens,edit_counts,normalized_kern
from score_cycle_evaluate import write_csv


def write(path,rows):
    if rows:
        keys=dict.fromkeys(k for r in rows for k in r)
        write_csv(path,[{k:r.get(k,"") for k in keys} for r in rows])


def summarize(adaptive=False):
    manifest=json.loads((ALL/"manifest.json").read_bytes())
    results=[];totals=defaultdict(Counter)
    for r in manifest:
        ds=r["dataset"];p=ROOT/r["image"]
        ref=json.loads((ALL/"references"/ds/(r["sample"]+".json")).read_bytes())
        gold=Counter({(p,d):n for p,d,n in ref["events"]}) if ref["events"] is not None else None
        target=None
        if r["format"]=="xml":
            target=measure_onset_tokens(xml_root(ROOT/r["reference"]))
        elif r["format"]=="ekern":
            kern=normalized_kern((ROOT/r["reference"]).read_text(encoding="utf-8-sig"))
            kern=re.sub(r"(?<!\S)([A-Ga-g]+[#n-]*[LJ]*q)(?!\S)",r"8\1",kern)
            target=kern_measure_onset_tokens(kern)
        modes=["v1","key","adaptive"] if adaptive else ["v1"]
        for m in modes:
            data=json.loads((DEST/"predictions/v1"/ds/(r["sample"]+".json")).read_bytes())
            ev=data["events"];hand=data["prob"]>=.5
            runtime=data["seconds"]
            if m=="adaptive":
                start=time.perf_counter()
                apply_gate(ev,data["keys"],p,hand)
                runtime+=time.perf_counter()-start
            if m=="key":
                for e in ev:e["pitch"]=signature(e["pitch"],data["keys"][e["staff"]-1])
            cnt=dict(images=1,hand=int(hand),seconds=runtime)
            if gold is not None:
                cnt.update(score(gold,[(e["pitch"],e["duration"]) for e in ev]))
            if target is not None:
                edits=edit_counts(target,measure_onset_tokens(score_xml(ev).getroot()))
                cnt.update(edits=edits["edit_cost"],tokens=edits["gold_tokens"],struct_images=1)
            if r["format"]=="symbols":
                pairs=list(zip(data["keys"],ref["keys"])) if len(data["keys"])==len(ref["keys"]) else []
                # Header references in the original cache follow the original strip geometry.
                # Only compare matching detected grids across the two tracking paths.
                from evaluate_full_header import symbol_keys
                from staff_query_data import strips
                if hand:
                    ann=json.loads((ROOT/r["reference"]).read_bytes())
                    staves=[a["bbox"] for a in ann if a["label"]=="staff"]
                    pairs=[]
                    for key,(_,geometry) in zip(data["keys"],strips(p,True,True,True)):
                        matches=[b for b in staves if b[1]<=geometry[1]<=b[3]]
                        if len(matches)!=1:continue
                        x,y,X,Y=matches[0]
                        signs=[a["label"] for a in ann if a["label"] in ("keyFlat","keySharp","keyNatural") and y-(Y-y)/2<=(a["bbox"][1]+a["bbox"][3])/2<=Y+(Y-y)/2 and x<=a["bbox"][0]<=x+.25*(X-x)]
                        if len(signs)<=7 and "keyNatural" not in signs:pairs.append((key,signs.count("keySharp")-signs.count("keyFlat")))
                cnt["keys"]=sum(k is not None for _,k in pairs)
                cnt["keys_ok"]=sum(pred==k for pred,k in pairs if k is not None)
            results.append(dict(dataset=ds,sample=r["sample"],split=r["split"],mode=m,**cnt))
            for s in {"all",r["split"]}:totals[ds,s,m].update(cnt)
    summary=[]
    for (ds,s,m),c in totals.items():
        row=dict(dataset=ds,split=s,mode=m,**c,ms=1000*c["seconds"]/c["images"])
        if "gold" in c:
            row["event_f1"]=200*c["joint"]/(c["gold"]+c["pred"])
            row["rest_precision"]=100*c["joint_rest"]/c["pred_rest"] if c["pred_rest"] else 0
            row["rest_recall"]=100*c["joint_rest"]/c["gold_rest"] if c["gold_rest"] else 0
            row["rest_f1"]=200*c["joint_rest"]/(c["pred_rest"]+c["gold_rest"]) if c["pred_rest"]+c["gold_rest"] else 0
        if c["tokens"]:row["structure_error"]=100*c["edits"]/c["tokens"]
        summary.append(row)
    stage="adaptive" if adaptive else "v1"
    write(DEST/(stage+"_per_image.csv"),results)
    write(DEST/(stage+"_summary.csv"),summary)
    print([(r["dataset"],r.get("event_f1")) for r in summary if r["split"]=="all" and r["mode"]==stage])


if __name__=="__main__":
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("--adaptive",action="store_true")
    summarize(parser.parse_args().adaptive)
