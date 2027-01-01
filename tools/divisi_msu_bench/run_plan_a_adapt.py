"""Adapt the registered source models on five MSU pages and export both views."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import torch
from filelock import FileLock

import infer_events as omr
import eventnet_source_replay as replay
import qa
from evaluate_eventnet_dual import with_memory
from plan_a_inputs import (
    ARMS, IMAGE_DIR, LAYOUT, OUT, PANEL, PROMPTS, SUPPORT_IDS, WORK, check_inputs,
    lock, read_json, sha256,
)


SUPPORT = OUT / "support"
TRAIN = OUT / "training"
DOMAIN = "MSU-Bench"


def register_pages(data, manifest):
    if tuple(p["index"] for p in manifest["pages"]) != SUPPORT_IDS:
        raise ValueError("Wrong set of MSU pages")
    inputs = []
    ids = []
    for page in manifest["pages"]:
        total = 0
        for row in page["systems"]:
            ident = row["id"]
            if ident in data.rows or ident in data.cache:
                raise ValueError(f"Duplicated support system {ident}")
            ids.append(ident)
            data.rows[ident] = dict(dataset=DOMAIN, test=False, page=page["song_id"], id=ident)
            path = SUPPORT / f"{ident}.npz"
            if sha256(path) != row["cache_sha256"] or sha256(path.with_suffix(".png")) != row["image_sha256"]:
                raise ValueError(f"Support image or labels have changed for {ident}")
            with np.load(path, allow_pickle=False) as cache:
                for staff in (0, 1):
                    image = cache[f"im{staff}"]
                    labels = cache[f"labels{staff}"]
                    if image.shape[0] != 128 or labels.shape[1] != 10 or not np.isfinite(labels).all():
                        raise ValueError(f"Corrupt staff data {ident}, {staff}")
                    total += len(labels)
                    inputs.append((ident, staff, image, labels))
        if total != page["notes"] + page["rests"]:
            raise ValueError("Support event counts changed")
    if len(ids) != 24 or len({data.rows[i]["page"] for i in ids}) != 5:
        raise ValueError("Unexpected MSU support size")
    for start in range(0, len(inputs), 32):
        block = inputs[start:start+32]
        vectors = data.enc([entry[2] for entry in block]).clone()
        for entry, vector in zip(block, vectors, strict=True):
            data.cache.setdefault(entry[0], []).append((entry, vector))
    return ids


def register_training(data, source, support):
    manifest = read_json(SUPPORT / "manifest.json")
    if manifest["panel_sha256"] != sha256(PANEL) or manifest["score_id_collisions"]:
        raise ValueError("Support and test panels do not match their registration")
    if Counter(data.rows[i]["dataset"] for i in source) != {d: 160 for d in replay.DOMAINS}:
        raise ValueError("Source replay set changed")
    parents = {}
    for name, arm in ARMS.items():
        result = replay.verify(omr.stage(arm, 0), arm, source, 1200)
        if result["threshold"] != 0.25:
            raise ValueError(f"Unexpected source threshold for {name}")
        parents[name] = result["checkpoint"]
    if (replay.STEPS, replay.LR, replay.BATCH, omr.SEED) != (120, .00035, 24, 77142):
        raise ValueError("Adaptation protocol differs from the registered experiment")
    files = ["eventnet_source_replay", "run_eventnet_dual", "acl_transfer", "staff_query_data",
             "staff_query_model", "eventnet_dual", "divisi_smax", "evaluate_eventnet_dual",
             "divisi_msu_bench/prepare_plan_a_support", "divisi_msu_bench/infer_events",
             "divisi_msu_bench/run_plan_a_adapt"]
    path = TRAIN / "protocol.json"
    lock(path, {
        "target": DOMAIN, "support_sha256": sha256(SUPPORT / "manifest.json"),
        "source_manifest_sha256": sha256(replay.D / "manifest.json"),
        "frozen_sha256": sha256(omr.ROOT / "outputs/ten_per_dataset/manifest.json"),
        "source": source, "support": support, "parents": parents, "seed": omr.SEED,
        "steps": replay.STEPS, "lr": replay.LR, "batch": replay.BATCH, "threshold": .25,
        "sampling": "Six tiles from each of three sources plus six MSU tiles per step. Same stream for both models.",
        "optimizer": "AdamW, cosine schedule to lr/12, last step only",
        "primary": "One view using five-page target header memory",
        "diagnostic": "Four views of the same weights and memory, rules only",
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__, "opencv": cv2.__version__},
        "code": {name: sha256(omr.ROOT / f"tools/{name}.py") for name in files},
    })
    return sha256(path)


def train(data, source, support, protocol):
    results = {}
    with patch.object(replay, "OUT", TRAIN), patch.object(replay, "OL", DOMAIN):
        for name, arm in ARMS.items():
            print(f"{name} | 480 source and {len(support)} MSU systems", flush=True)
            row = replay.fit(data, arm, 5, {0: source, 5: support}, protocol)
            if (row["source_tiles"], row["target_tiles"], row["seen_support"], row["steps"]) != (2160, 720, 24, 120):
                raise ValueError(f"Unexpected sample counts for {arm}")
            results[name] = row
    if results["divisi"]["stream"] != results["grammar"]["stream"]:
        raise ValueError("Training samples differ by model")
    lock(TRAIN / "complete.json", {"protocol_sha256": protocol, "models": results})


def check_rasters(layout):
    if sha256(PROMPTS / "image.jsonl") != read_json(OUT / "image_protocol.json")["prompt_files"]["image.jsonl"]:
        raise ValueError("Changed visual baseline")
    images = {r["region"]: r["images"][0] for r in qa.read(PROMPTS / "image.jsonl")}
    for item in layout:
        key = item["region"]
        path = IMAGE_DIR / f"{key}_system.png"
        if WORK / images[key]["path"] != path or sha256(path) != images[key]["sha256"]:
            raise ValueError(f"Mismatch with VLM system raster for {key}")


@torch.inference_mode()
def export(data, layout, geometries, bank, name, arm):
    checkpoint = TRAIN / "models" / arm / "mixed5" / "selected.pt"
    targets = [item["region"] for item in layout]
    protocol = {
        "arm": arm, "shots": 5, "threshold": .25, "checkpoint_sha256": sha256(checkpoint),
        "checkpoint": checkpoint.relative_to(omr.ROOT).as_posix(),
        "header_memory": "Five MSU support pages, maximum cosine voting, no recurrent reader",
        "training_sha256": sha256(TRAIN / "complete.json"), "layout_sha256": sha256(LAYOUT),
        "locked_main10_manifest_sha256": sha256(PANEL), "regions": len(targets),
        "coordinate_mapping": "staff strip to original system via inverse strip geometry",
        "duration_unit": "quarter-note units",
    }
    destinations = {v: OUT / f"inference_{name}_5shot_vsm{v}" for v in (1, 4)}
    if not all(p.exists() for p in destinations.values()):
        model = omr.build(arm, omr.SEED)
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["threshold"] != .25 or state["step"] != 120:
            raise ValueError("Unexpected training checkpoint")
        model.load_state_dict(state["model"], strict=True)
        with patch.object(model, "pitch_distribution", model.pitch_distribution):
            estimates = with_memory(model, data, targets, bank, True)
        for (views, dest), predictions in zip(destinations.items(), estimates, strict=True):
            if dest.exists():
                continue
            filtered = {k: [event for event in events if event[0] >= .25]
                        for k, events in predictions.items()}
            records = omr.event_records(layout, geometries, filtered)
            with TemporaryDirectory(dir=OUT) as tmp:
                staging = Path(tmp) / "export"
                metadata = {**protocol, "views": views}
                omr.save_outputs(staging, records, metadata)
                lock(staging / "complete.json", {"sha256": sha256(staging / "events.jsonl")})
                staging.rename(dest)
    for views, dest in destinations.items():
        if read_json(dest / "protocol.json") != {**protocol, "views": views}:
            raise ValueError(f"Inference settings changed: {dest}")
        if read_json(dest / "complete.json")["sha256"] != sha256(dest / "events.jsonl"):
            raise ValueError(f"Event export changed: {dest}")
        records = qa.read(dest / "events.jsonl")
        if [r["region"] for r in records] != targets:
            raise ValueError("Incomplete export")
        print(f"{name} {views} view | {sum(len(r['events']) for r in records)} events in {len(targets)} regions")


def main():
    check_inputs()
    layout = omr.load_layout(LAYOUT)
    check_rasters(layout)
    data = omr.setup()
    source = omr.support_ids(data, 0)
    support = register_pages(data, read_json(SUPPORT / "manifest.json"))
    protocol = register_training(data, source, support)
    train(data, source, support, protocol)
    geometries = omr.add_regions(data, layout, IMAGE_DIR)
    targets = [item["region"] for item in layout]
    bank = omr.header_memory(data, support, targets, False)
    for name, arm in ARMS.items():
        export(data, layout, geometries, bank, name, arm)


if __name__ == "__main__":
    with FileLock(str(OUT / "adapt.lock"), timeout=0):
        main()
