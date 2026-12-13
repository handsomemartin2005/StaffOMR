"""Frozen counterfactuals for routing, rest supervision, and final multi-domain results."""
import argparse
import json
import time
from collections import Counter
import cv2
import torch
from evaluate_all_local import DEST as ALL,ROOT,score,save
from staff_query_repaired import DEST,RepairedReader
from score_cycle_evaluate import write_csv
from staff_query_evaluate import score_xml
from rebuttal_metrics import xml_root,edit_counts,measure_onset_tokens,kern_measure_onset_tokens
from evaluate_lieder_pairs import digest


def step(reader,r,mode,folder):
    path=ROOT/r["image"]
    args={}
    if mode in ("fixed_print","print_control"):
        args=dict(expert="print")
    elif mode=="hand_weights":
        args=dict(expert="hand",track=False,threshold=reader.base.threshold)
    elif mode=="hand_threshold":
        args=dict(expert="hand",track=False)
    elif mode=="fixed_hand":
        args=dict(expert="hand",track=True)
    torch.cuda.synchronize()
    start=time.perf_counter()
    ev,h,prob=reader.read(path,**args)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    save(folder,dict(events=ev,keys=[v["C"] for v in h],prob=prob,seconds=elapsed))


def run(controls):
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.set_float32_matmul_precision("high")
    rows=json.loads((ALL/"manifest.json").read_bytes())
    if controls:
        rows=[r for r in rows if r["dataset"]=="MUSCIMA++" and r["split"]=="unused" or r["dataset"] in ("OLiMPiC","GrandStaff-LMX","FP-GrandStaff")]
    models={}
    for mode in (["original_router","fixed_print","hand_weights","hand_threshold","fixed_hand","print_control"] if controls else ["v1"]):
        name={"v1":("print","hand"),"print_control":("print_control",None)}.get(mode,(None,None))
        models.setdefault(name,None)
        if models[name] is None:models[name]=RepairedReader(*name)
        reader=models[name]
        for i,r in enumerate(rows):
            mus=r["dataset"]=="MUSCIMA++"
            if controls and (mode=="print_control")==mus:continue
            if controls and mode not in ("original_router","print_control") and not mus:continue
            dest=DEST/"predictions"/mode/r["dataset"]/(r["sample"]+".json")
            if not dest.exists():step(reader,r,mode,dest)
        print(mode,"finished",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--controls",action="store_true")
    a=parser.parse_args()
    if not a.controls:
        frozen={k:digest(DEST/k) for k in ("print.pt","hand.pt","router.json","rest_labels.csv")}
        frozen.update(json.loads((ALL/"frozen.json").read_bytes()))
        lock=DEST/"frozen_v1.json"
        if lock.exists():assert json.loads(lock.read_bytes())==frozen
        save(lock,frozen)
    run(a.controls)
