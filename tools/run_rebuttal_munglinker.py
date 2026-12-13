"""Public MuNGLinker architecture on a declared shared four-relation schema."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from rebuttal_common import OUT, ROOT, read_json, record_state, relative, sha256, write_csv, write_json
import extract_symbol_shapes_v2_1 as rules

sys.path.insert(0, str(ROOT / ".local-tools/MungLinker"))
from munglinker.models.base_convnet import BaseConvnet

ANNOTATIONS = ROOT / "data/muscima_pp/MUSCIMA-pp_v2.0/v2.0/data/annotations"
IMAGES = ROOT / "data/muscima_pp/CVC_MUSCIMA_PP_Annotated-Images/fulls"
CLASS_MAP = {"noteheadFull": "filled_notehead", "noteheadHalf": "open_notehead", "noteheadWhole": "open_notehead", "noteheadFullSmall": "filled_notehead", "noteheadHalfSmall": "open_notehead", "stem": "stem", "beam": "beam", "legerLine": "ledger_line", "slur": "slur_or_tie", "tie": "slur_or_tie"}
FAMILIES = {"stem": "note_stem", "beam": "note_beam", "ledger_line": "note_ledger", "slur_or_tie": "note_slur_tie"}


def box_distance(a, b):
    return math.hypot(max(a[0]-b[2], b[0]-a[2], 0), max(a[1]-b[3], b[1]-a[3], 0))


def prepare():
    pages, candidates = [], []
    for path in sorted(ANNOTATIONS.glob("*.xml")):
        writer = int(re.search(r"W-(\d+)", path.stem)[1])
        split = "train" if writer <= 30 else "validation" if writer <= 40 else "test"
        nodes = []
        for node in ET.parse(path).getroot().findall("Node"):
            left, top, width, height = [int(node.findtext(key)) for key in ("Left", "Top", "Width", "Height")]
            nodes.append({"id": node.findtext("Id"), "native_class": node.findtext("ClassName"), "bbox": [left, top, left+width, top+height], "outlinks": (node.findtext("Outlinks") or "").split()})
        staves = [n for n in nodes if n["native_class"] == "staff"]
        spacing = float(np.median([(n["bbox"][3]-n["bbox"][1])/4 for n in staves])) if staves else 12.0
        symbols = []
        for node in nodes:
            cls = CLASS_MAP.get(node["native_class"])
            if cls is None:
                continue
            center = (node["bbox"][1]+node["bbox"][3])/2
            staff = min(range(len(staves)), key=lambda i: abs(center-(staves[i]["bbox"][1]+staves[i]["bbox"][3])/2)) if staves else None
            symbols.append({**node, "class": cls, "attributes": {"staff": staff, "staff_space": spacing}, "relations": []})
        notes = [s for s in symbols if s["class"] in rules.NOTEHEAD_CLASSES]
        others = [s for s in symbols if s["class"] in FAMILIES]
        by_id = {s["id"]: s for s in symbols}
        gold = set()
        for note in notes:
            for other in others:
                if other["id"] in note["outlinks"] or note["id"] in other["outlinks"]:
                    gold.add((note["id"], other["id"], FAMILIES[other["class"]]))
        relation_edges = rules.build_relations(copy.deepcopy(symbols))
        rule_pairs = set()
        stem_notes = defaultdict(set)
        for edge in relation_edges:
            if edge["type"] == "notehead_stem_attachment":
                for target in edge["targets"]:
                    rule_pairs.add((edge["source"], target, "note_stem"))
                    stem_notes[target].add(edge["source"])
        for edge in relation_edges:
            if edge["type"] == "beam_stem_group":
                for stem in edge["targets"]:
                    for note in stem_notes[stem]:
                        rule_pairs.add((note, edge["source"], "note_beam"))
            elif edge["type"] in {"ledger_line_notehead_attachment", "slur_tie_notehead_endpoints"}:
                family = FAMILIES[by_id[edge["source"]]["class"]]
                for note in edge["targets"]:
                    rule_pairs.add((note, edge["source"], family))
        common = set()
        page_idx = len(pages)
        for note in notes:
            for other in others:
                if box_distance(note["bbox"], other["bbox"]) >= 200:
                    continue
                key = (note["id"], other["id"], FAMILIES[other["class"]])
                common.add(key)
                candidates.append({"page_index": page_idx, "page": path.stem, "writer": writer, "split": split, "source": note["id"], "target": other["id"], "family": key[2], "source_bbox": note["bbox"], "target_bbox": other["bbox"], "label": int(key in gold), "rule": int(key in rule_pairs)})
        pages.append({"page": path.stem, "writer": writer, "split": split, "annotation": relative(path), "annotation_sha256": sha256(path), "image": relative(IMAGES / f"{path.stem}.png"), "image_sha256":sha256(IMAGES / f"{path.stem}.png"), "gold_by_family": dict(Counter(k[2] for k in gold)), "missed_gold_by_family":dict(Counter(k[2] for k in gold-common)), "candidate_count":len(common), "staff_spacing":spacing})
        if len(pages) % 20 == 0:
            print(f"Prepared {len(pages)} pages, {len(candidates)} candidate pairs", flush=True)
    write_json(OUT / "X1/pages.json", pages)
    write_json(OUT / "X1/candidates.json", candidates)
    write_json(OUT / "X1/protocol.json", {"source": "https://github.com/OMR-Research/MungLinker", "architecture_file": relative(ROOT / ".local-tools/MungLinker/munglinker/models/base_convnet.py"), "architecture_sha256": sha256(ROOT / ".local-tools/MungLinker/munglinker/models/base_convnet.py"), "schema": list(FAMILIES.values()), "scope": "Public BaseConvnet architecture retrained for four shared relation families; not an exact reproduction of the paper's complete notation graph benchmark", "inputs": "Same ground-truth symbol boxes, classes and binary source images. RIGOR geometric rules also use staff boxes from the same annotation. No instance masks are supplied to either parser.", "candidates": "all directed notehead-to-stem/beam/ledger/slur-or-tie pairs with bbox distance <200 pixels, identical for both parsers; gold outside candidates retained as false negatives", "target_mapping": "beam-stem groups are projected via predicted notehead-stem edges to notehead-beam; ledger/slur edges reversed to notehead-first; gold uses annotation adjacency", "split": "writers 1-30 train, 31-40 validation, 41-50 test", "network_input": "Original 3x256x512 patch: binary image, image restricted to source box, image restricted to target box; nearest-point midpoint, no resizing", "training": "10 fixed epochs, Adam lr=0.001, unweighted BCE, checkpoint selected by validation loss; threshold 0.5", "seed":20261025, "rule_thresholds":"unchanged repository defaults, no source-test or target tuning"})
    return pages, candidates


class Pairs(Dataset):
    def __init__(self, pages, rows):
        self.rows = rows
        self.images = {i: np.array(Image.open(ROOT / page["image"]).convert("1"), dtype=np.uint8) for i,page in enumerate(pages) if any(r["page_index"]==i for r in rows)}
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        a, b = row["source_bbox"], row["target_bbox"]
        cx = (max(a[0], b[0])+min(a[2],b[2]))//2
        cy = (max(a[1], b[1])+min(a[3],b[3]))//2
        left, top = cx-256, cy-128
        im = self.images[row["page_index"]]
        result = np.zeros((3,256,512), dtype=np.float32)
        for channel, box in enumerate(([0,0,im.shape[1],im.shape[0]], a,b)):
            x0,y0 = max(0,left,box[0]),max(0,top,box[1])
            x1,y1 = min(im.shape[1],left+512,box[2]),min(im.shape[0],top+256,box[3])
            if x1>x0 and y1>y0:
                result[channel,y0-top:y1-top,x0-left:x1-left]=im[y0:y1,x0:x1]
        return torch.from_numpy(result), torch.tensor([row["label"]],dtype=torch.float32)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--batch-size",type=int,default=32)
    args=parser.parse_args()
    record_state("X1","preparing")
    if (OUT / "X1/candidates.json").exists():
        pages,candidates=read_json(OUT / "X1/pages.json"),read_json(OUT / "X1/candidates.json")
    else:
        pages,candidates=prepare()
    if args.prepare_only:
        record_state("X1","inputs_prepared",pages=len(pages),candidates=len(candidates))
        return
    torch.set_num_threads(4)
    torch.manual_seed(20261025)
    np.random.seed(20261025)
    random.seed(20261025)
    groups={split:[r for r in candidates if r["split"]==split] for split in ("train","validation","test")}
    datasets={split:Pairs(pages,rows) for split,rows in groups.items()}
    loaders={split:DataLoader(data,batch_size=args.batch_size,shuffle=split=="train",num_workers=0,pin_memory=True) for split,data in datasets.items()}
    model=BaseConvnet().cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    criterion=torch.nn.BCELoss()
    history=[]
    best=float("inf")
    started=time.perf_counter()
    for epoch in range(1,11):
        stats={"epoch":epoch}
        for split in ("train","validation"):
            model.train(split=="train")
            loss_sum=0
            with torch.set_grad_enabled(split=="train"):
                for batch_index,(inputs,labels) in enumerate(loaders[split],1):
                    inputs,labels=inputs.cuda(non_blocking=True),labels.cuda(non_blocking=True)
                    predicted=model(inputs)
                    loss=criterion(predicted,labels)
                    if split=="train":
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                    loss_sum+=loss.item()*len(inputs)
                    if batch_index % 100 == 0:
                        record_state("X1","training",epoch=epoch,total_epochs=10,split=split,batches=batch_index,total_batches=len(loaders[split]),elapsed_seconds=time.perf_counter()-started)
                        print(f"epoch {epoch} {split} batch {batch_index}/{len(loaders[split])}",flush=True)
            stats[f"{split}_loss"]=loss_sum/len(groups[split])
        if stats["validation_loss"]<best:
            best=stats["validation_loss"]
            torch.save({"model_state_dict":model.state_dict(),"epoch":epoch,"validation_loss":best},OUT/"X1/best.pt")
        history.append(stats)
        write_json(OUT/"X1/training_history.json",history)
        record_state("X1","training",epoch=epoch,total_epochs=10,elapsed_seconds=time.perf_counter()-started)
        print(stats,flush=True)
    checkpoint=torch.load(OUT/"X1/best.pt",map_location="cuda",weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    scores=[]
    with torch.inference_mode():
        for inputs,_ in loaders["test"]:
            scores.extend(model(inputs.cuda()).flatten().cpu().tolist())
    test_rows=[{**row,"learned_score":score,"learned":int(score>=.5)} for row,score in zip(groups["test"],scores)]
    write_csv(OUT/"X1/test_predictions.csv",test_rows)
    summaries=[]
    for family in ["all",*FAMILIES.values()]:
        selected=[r for r in test_rows if family=="all" or r["family"]==family]
        gold=sum(sum(p["gold_by_family"].values()) if family=="all" else p["gold_by_family"].get(family,0) for p in pages if p["split"]=="test")
        for method in ("rule","learned"):
            tp=sum(r["label"]*r[method] for r in selected)
            predicted=sum(r[method] for r in selected)
            summaries.append({"family":family,"method":method,"gold":gold,"predicted":predicted,"true_positive":tp,"precision":100*tp/max(1,predicted),"recall":100*tp/max(1,gold),"f1":200*tp/max(1,gold+predicted)})
    write_csv(OUT/"X1/summary.csv",summaries)
    write_json(OUT/"X1/summary.json",{"results":summaries,"checkpoint_epoch":checkpoint["epoch"],"checkpoint_sha256":sha256(OUT/"X1/best.pt"),"elapsed_seconds":time.perf_counter()-started})
    record_state("X1","completed",scope="shared four-family relation prediction",epochs=10,test_pages=sum(p["split"]=="test" for p in pages))
    print(summaries,flush=True)


if __name__=="__main__":
    main()
