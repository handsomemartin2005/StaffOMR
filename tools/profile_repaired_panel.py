"""Time the three deployed image-level paths on the permanent panel, with warmed weights."""
import time
from collections import Counter
import cv2
import torch
from staff_ten_per_dataset import panel
from staff_query_repaired import DEST,ROOT,RepairedReader
from staff_query_evaluate import score_xml
from score_cycle_evaluate import write_csv
from adaptive_staff_alter import apply_gate,gate
from evaluate_full_header import reference
from evaluate_all_local import score,symbol_keys


def run():
    cv2.setNumThreads(1);torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    old=RepairedReader(None,None);model=RepairedReader()
    rows=panel();samples=[]
    warm=ROOT/rows[0]["items"][0]["image"]
    old.reader.image(warm);model.read(warm);gate()
    for row in rows:
        for item in row["items"]:
            p=ROOT/item["image"];gold,_=reference(item)
            for mode in ("baseline","v1","adaptive"):
                torch.cuda.synchronize()
                t=time.perf_counter()
                if mode=="baseline":
                    es,h=old.reader.image(p)
                    ev=[e for e in es["C"] if e["kept"]]
                else:
                    ev,h,prob=model.read(p)
                    if mode=="adaptive":
                        apply_gate(ev,[v["C"] for v in h],p,prob>=.5)
                score_xml(ev)
                torch.cuda.synchronize()
                ms=(time.perf_counter()-t)*1000
                samples.append(dict(dataset=row["dataset"],page=row["page"],image=item["image"],mode=mode,ms=ms,
                    **(score(gold,[(e["pitch"],e["duration"]) for e in ev]) if gold is not None else {})))
    keys=dict.fromkeys(k for r in samples for k in r)
    write_csv(DEST/"panel_cost_accuracy.csv",[{k:r.get(k,"") for k in keys} for r in samples])


if __name__=="__main__":run()
