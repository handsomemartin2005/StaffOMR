"""Default comparable recognition benchmark."""
from collections import Counter
import cv2
import torch
from staff_ten_per_dataset import panel,DEST
from staff_query_data import ROOT
from staff_query_evaluate import Transcriber,score_xml,write_csv
from evaluate_full_header import reference,counts


def evaluate(print_only=False):
    cv2.setNumThreads(1);torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    rows=panel()
    model=Transcriber(with_hand=not print_only)
    folder=DEST/("print_only" if print_only else "baseline")
    report=[]
    for page in rows:
        sums=Counter()
        for j,item in enumerate(page["items"]):
            ev=model.predict(ROOT/item["image"])
            path=folder/page["dataset"]/page["page"]/f"{j:02}.musicxml"
            path.parent.mkdir(parents=True,exist_ok=True)
            score_xml(ev).write(path,encoding="utf-8",xml_declaration=True)
            g,_=reference(item)
            if g is not None:
                sums.update(counts(g,ev,Counter((e["pitch"],e["duration"]) for e in ev)))
        report.append(dict(dataset=page["dataset"],page=page["page"],images=len(page["items"]),
                           gold=sums.get("gold"),pred=sums.get("pred"),joint=sums.get("joint")))
    write_csv(folder/"pages.csv",report)
    return report


if __name__=="__main__":evaluate()
