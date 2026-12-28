"""Opt-in local inference for frozen dual EventNet experiments on printed systems.

Use the original project checkout, local DINOv2 and the corresponding support
caches. A system is one image. Returns normalized coordinates and exact
durations. Existing files are never replaced. Default protocol is mixed 5-page
adaptation with one VSM read, independent of the four-view control.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from acl_cohorts import D, OL, ROOT, sha, load
from acl_transfer import Data
from evaluate_eventnet_dual import with_memory
from divisi_smax import header_memory
from eventnet_dual import DualEventNet
from eventnet_packed import PackedDualEventNet
from run_eventnet_dual import DEST, SEED, stage
from staff_query_data import strips
from staff_query_evaluate import score_xml
from summarize_eventnet_dual import index, rows


def checkpoint(pages, target_only=False):
    if pages == 5 and not target_only:
        cfg = index(rows(DEST/"replay_controls/training.csv", 20), "arm", "shots")["dual", "5"]
        path = DEST/"replay/models/dual/mixed5/selected.pt"
        mode = "source_replay"
    else:
        steps = {0:0, 5:120, 50:720}[pages]
        cfg = index(rows(DEST/"matched/training.csv", 35),
                    "arm", "shots", "steps")["dual", str(pages), str(steps)]
        path = stage("dual", pages, long=pages == 50)/"selected.pt"
        mode = "target_only" if pages else "source"
    if sha(path) != cfg["checkpoint"] or float(cfg["threshold"]) != .25 or int(cfg["seed"]) != SEED:
        raise ValueError(f"Checkpoint drift: {path}")
    return path, mode


def setup():
    if not torch.cuda.is_available():
        raise RuntimeError("The original DINOv2 and strip predictor require CUDA.")
    manifest = load(D/"manifest.json")
    if load(DEST/"supplement/manifest.json")["source"] != sha(D/"manifest.json"):
        raise ValueError("Unexpected ACL support manifest")
    if manifest["frozen"] != sha(ROOT/"outputs/ten_per_dataset/manifest.json"):
        raise ValueError("Fixed ten-unit manifest changed")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    return Data()


def support_ids(data, pages):
    if pages:
        support = sum(data.man["supports"][OL][str(SEED)][:pages], [])
        if len({data.rows[i]["page"] for i in support}) != pages:
            raise ValueError("Incomplete OLiMPiC support")
    else:
        support = data.man["folds"][OL]["train"]["480"]
        if any(data.rows[i]["dataset"] == OL for i in support):
            raise ValueError("Zero-shot memory must be source-only")
    if len(support) != {0:480, 5:14, 50:184}[pages] or any(data.rows[i]["test"] for i in support):
        raise ValueError("Wrong support data")
    return support


def load_net(path, packed):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = PackedDualEventNet() if packed else DualEventNet()
    net.load_state_dict(state["model"], strict=True)
    if state["threshold"] != .25:
        raise ValueError("Unregistered threshold")
    return net.cuda().eval()


def add_input(data, image):
    if not image.is_file():
        raise FileNotFoundError(image)
    if cv2.imread(str(image), cv2.IMREAD_GRAYSCALE) is None:
        raise ValueError("A readable printed staff-system image is required")
    staff = [im for im, _ in strips(image, True, False, True)]
    if not staff:
        raise ValueError("No visible staff detected")
    ident = "input_" + sha(image)
    if ident in data.cache or ident in data.rows:
        raise ValueError("Input ID collision")
    embedded = data.enc(staff)
    data.cache[ident] = [((ident,j,im,np.empty((0,10))), vector)
                         for j,(im,vector) in enumerate(zip(staff,embedded,strict=True))]
    return ident


@torch.inference_mode()
def run_net(network, data, ids, bank, shifted):
    with patch.object(network, "pitch_distribution", network.pitch_distribution):
        candidates = with_memory(network, data, ids, bank, shifted)[-1]
    return {i:[e for e in events if e[0] >= .25] for i, events in candidates.items()}


def as_xml(notes):
    return score_xml([dict(pitch=p, duration=t, staff=s+1, x=x, y=y, attributes=attrs)
                      for _,p,t,s,x,y,attrs in notes])


@torch.inference_mode()
def predict(image, pages=5, target_only=False, views=1, rhythm=False, packed=False):
    if pages not in (0,5,50) or views not in (1,4):
        raise ValueError("Use 0, 5 or 50 pages and either 1 or 4 views")
    if rhythm and (pages != 50 or views != 4):
        raise ValueError("RhythmContext was checked only with 50-page HVSM4")
    if target_only and pages != 5:
        raise ValueError("The training switch applies only to the 5-page checkpoint")
    path, mode = checkpoint(pages, target_only)
    data = setup()
    ident = add_input(data, image)
    support = support_ids(data, pages)
    bank = header_memory(data, support, [ident], pages == 50)
    widths = {ident:[im.shape[1] for (_,_,im,_),_ in data.cache[ident]]}
    notes = run_net(load_net(path, packed), data, [ident], bank, views == 4)
    changed = 0
    if rhythm:
        from apply_eventnet_context import correct
        notes, trace = correct(notes, widths)
        changed = len(trace["edits"])
    return dict(image_sha256=sha(image), checkpoint_sha256=sha(path), pages=pages,
                mode=mode, views=views, threshold=.25, packed=packed, rhythm=rhythm, edits=changed,
                coordinates="0-based staff, normalized pixels, center line y=64, spacing=8",
                duration_unit="quarter", layout=["confidence","pitch","duration","staff","x","y","attributes"],
                widths=widths, events=notes)


def write_results(record, dest):
    # Exclusive creation avoids replacing an earlier result or a source image.
    notes = next(iter(record["events"].values()))
    xml = as_xml(notes)
    text = json.dumps(record, ensure_ascii=False, indent=1, allow_nan=False)
    dest.mkdir(parents=True, exist_ok=False)
    with (dest/"events.json").open("x", encoding="utf-8") as f:
        f.write(text)
    with (dest/"events.musicxml").open("xb") as f:
        xml.write(f, encoding="utf-8", xml_declaration=True)
    print(f"{len(notes)} events, {record['edits']} rhythm edits. Output: {dest}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New folder for events.json and events.musicxml")
    p.add_argument("--pages", type=int, choices=[0,5,50], default=5)
    p.add_argument("--target-only", action="store_true", help="5 pages without source replay")
    p.add_argument("--views", type=int, choices=[1,4], default=1)
    p.add_argument("--rhythm", action="store_true", help="50-page, four-view rhythm correction")
    p.add_argument("--packed", action="store_true", help="Optional faster sparse readout")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output directory")
    record = predict(args.image, args.pages, args.target_only, args.views, args.rhythm, args.packed)
    write_results(record, args.out)
