"""Compare automatic vs known handwriting routing on unused MUSCIMA++ pages only."""
import json
from collections import Counter
import cv2
import numpy as np
import torch
from evaluate_all_local import DEST,ROOT,HeaderReader,Transcriber,score
from score_cycle_evaluate import write_csv
from staff_query_data import strips
from staff_query_glimpse import original_ink


def run():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    rd=HeaderReader(Transcriber())
    rows=[]
    for r in json.loads((DEST/"manifest.json").read_bytes()):
        if r["dataset"]!="MUSCIMA++" or r["split"]!="unused":
            continue
        image=ROOT/r["image"]
        gray=cv2.imread(str(image),0)
        sections=strips(image,True,True,True)
        ev,h=rd.sections(sections,original_ink(gray),rd.base.hand,rd.base.hand_threshold,"hand")
        ref=json.loads((DEST/"references/MUSCIMA++"/(r["sample"]+".json")).read_bytes())
        gold=Counter({(p,d):n for p,d,n in ref["events"]})
        tokens=[(e["pitch"],e["duration"]) for e in ev["C"] if e["kept"]]
        rows.append(dict(sample=r["sample"],automatic="hand" if np.percentile(gray,75)<245 else "print",
                         **score(gold,tokens)))
    write_csv(DEST/"muscima_known_domain.csv",rows)
    tot=Counter()
    for r in rows:tot.update({k:v for k,v in r.items() if isinstance(v,int)})
    print(Counter(r["automatic"] for r in rows),tot,200*tot["joint"]/(tot["gold"]+tot["pred"]))


if __name__=="__main__":
    run()
