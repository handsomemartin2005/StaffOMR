"""Audit fixed expert swaps, freeze-threshold rest contrasts and legacy-panel replay."""
import json
import cv2
import torch
from collections import Counter
from evaluate_all_local import ROOT,DEST as ALL,score,save
from staff_query_repaired import DEST,RepairedReader
from score_cycle_evaluate import write_csv
from staff_ten_per_dataset import panel


def run():
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.set_float32_matmul_precision("high")
    rows=json.loads((ALL/"manifest.json").read_bytes())
    legacy=RepairedReader(None,None)
    new=RepairedReader()

    details=[]
    for r in rows:
        ds=r["dataset"];sample=r["sample"];path=ROOT/r["image"]
        if ds not in ("OLiMPiC","GrandStaff-LMX","FP-GrandStaff","MUSCIMA++"):continue
        if ds=="MUSCIMA++" and r["split"]!="unused":continue
        g=json.loads((ALL/"references"/ds/(sample+".json")).read_bytes())
        gold=Counter({(p,d):n for p,d,n in g["events"]})
        if ds=="MUSCIMA++":
            modes=("fixed_print","hand_model_only","hand_weights","hand_threshold","fixed_hand","original_router","v1")
        else:
            modes=("print_control","new_fixed_print")
        for m in modes:
            dest=DEST/"predictions"/m/ds/(sample+".json")
            if m=="new_fixed_print":
                existing=DEST/"predictions/v1"/ds/(sample+".json")
                data=json.loads(existing.read_bytes())
                if data["prob"]<.5:ev=data["events"]
                else:ev,_,_=new.read(path,expert="print")
            elif m=="hand_model_only":
                ev,_,_=legacy.read(path,expert="hand",track=False,threshold=legacy.base.threshold,alter_domain="print")
            else:
                ev=json.loads(dest.read_bytes())["events"]
            details.append(dict(dataset=ds,sample=sample,mode=m,**score(gold,[(e["pitch"],e["duration"]) for e in ev])))
    write_csv(DEST/"control_counts.csv",details)
    # Use the same images, original preprocessing, thresholds and full-header reader as the archived suite.
    from evaluate_full_header import reference
    from prepare_pitch_audit import read
    old={(r["dataset"],r["page"]):r for r in read(ROOT/"outputs/staff_query_ten/full_header/pages.csv") if r["mode"]=="C"}
    report=[]
    for row in panel():
        sums=Counter()
        for item in row["items"]:
            ev,h=legacy.reader.image(ROOT/item["image"])
            g,_=reference(item)
            if g is not None:sums.update(score(g,[(e["pitch"],e["duration"]) for e in ev["C"] if e["kept"]]))
        if sums:
            prev=old[row["dataset"],row["page"]]
            assert all(sums[k]==int(prev[k]) for k in ("gold","pred","joint","pitch"))
            report.append(dict(dataset=row["dataset"],page=row["page"],**sums))
    write_csv(DEST/"baseline_replay.csv",report)


if __name__=="__main__":run()
