"""Calibrate the mixture of B1 header-conditioned and EventNet pitch posteriors."""
import argparse
import hashlib
import json

import cv2
import numpy as np
import torch

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF
from staff_query_b1_refiner import (B1RefinedReader, PitchFusion, REFINER_DIR, choose_pitch,
                                    fusion_features, pitch_posteriors, staff_inputs)
from staff_query_data import CORPUS, MID, SPACE, save, split
from train_staff_query_b1_refiner import attach_targets, source_labels


DEST = REFINER_DIR / "pitch_fusion"
EXPERT = GRANDSTAFF / "events" / "best.pt"


@torch.inference_mode()
def collect(reader, sources):
    rows = []
    for path, labels in sources:
        _, staves, hand = reader.base.predict(path, return_context=True, capture_event_pitch=True)
        if hand:
            continue
        if labels is None:
            labels = source_labels(path.relative_to(CORPUS).with_suffix("").as_posix(), "print", path, hand)
        for staff in staves:
            staff_id = staff["events"][0]["staff"]
            if staff_id not in labels or "event_pitch" not in staff:
                continue
            inputs = staff_inputs(staff, hand)
            target = attach_targets(inputs, labels[staff_id])["target"]
            valid = target >= 0
            if not valid.any():
                continue
            data = {key: torch.as_tensor(value, device="cuda") for key, value in inputs.items()}
            refined, expert = pitch_posteriors(reader.model, staff, data)
            features = fusion_features(data, refined, expert)
            fallback = choose_pitch(refined, data["original"], reader.threshold)
            rows.append(tuple(value[valid].cpu().numpy() for value in
                              (features, refined, expert, fallback, data["target"])))
    return [np.concatenate(values) for values in zip(*rows, strict=True)]


def rendered_sources(metadata, stage):
    for row in metadata:
        if row["stage"] != stage:
            continue
        path = GRANDSTAFF / stage / f"{row['index']:04}.png"
        with np.load(path.with_suffix(".npz")) as cache:
            labels = {}
            for i in range(2):
                events = cache[f"y{i}"]
                pitch = events[:, 7] + np.rint((MID + 2 * SPACE - events[:, 1]) / (SPACE / 2))
                labels[i + 1] = np.column_stack((events, pitch))
        yield path, labels


def extract():
    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    print_checkpoint = B1RefinedReader(print_checkpoint=EXPERT)
    splits = split()
    rng = np.random.default_rng(77141)
    for stage in ("train", "validation"):
        grandstaff = list(rendered_sources(metadata, stage))
        olimpic = [(CORPUS / (name + ".png"), None) for name in splits[stage]]
        for domain, paths in (("grandstaff", grandstaff), ("olimpic", olimpic)):
            if stage == "train":
                paths = [paths[i] for i in rng.choice(len(paths), 240, replace=False)]
            data = collect(print_checkpoint, paths)
            np.savez_compressed(DEST / f"{stage}_{domain}.npz", *data)
            print(stage, domain, len(paths), len(data[-1]), flush=True)
    save(DEST / "cache.json", {"expert_sha256": hashlib.sha256(EXPERT.read_bytes()).hexdigest()})


@torch.inference_mode()
def validate(model, development):
    scores = []
    for threshold in (.0, .35, .45, .55, .65, .75, .85, .95, 1.01):
        totals = {}
        for domain, (features, refined, expert, fallback, target) in development.items():
            confidence, predicted = model(features, refined, expert).max(1)
            chosen = torch.where(confidence >= threshold, predicted, fallback)
            totals[domain] = dict(total=len(target), b1=int((fallback == target).sum()),
                                  expert=int((expert.argmax(1) == target).sum()),
                                  fused=int((chosen == target).sum()),
                                  changed=int((chosen != fallback).sum()))
        gain = np.mean([(r["fused"] - r["b1"]) / r["total"] for r in totals.values()])
        scores.append((float(gain), threshold, totals))
    return max(scores, key=lambda row: (row[0], row[1]))


def train(steps):
    cache = json.loads((DEST / "cache.json").read_bytes())
    if hashlib.sha256(EXPERT.read_bytes()).hexdigest() != cache["expert_sha256"]:
        raise ValueError("Cached posteriors came from a different expert")
    sets = {}
    for stage in ("train", "validation"):
        sets[stage] = {}
        for domain in ("grandstaff", "olimpic"):
            with np.load(DEST / f"{stage}_{domain}.npz") as archive:
                sets[stage][domain] = tuple(torch.as_tensor(archive[key], device="cuda")
                                            for key in archive.files)
    torch.manual_seed(77141)
    model = PitchFusion().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    history = []
    best = -1.
    for step in range(1, steps + 1):
        loss = torch.zeros((), device="cuda")
        for features, refined, expert, _, target in sets["train"].values():
            indices = torch.randint(len(target), (1024,), device="cuda")
            prob = model(features[indices], refined[indices], expert[indices])
            loss -= prob.gather(1, target[indices, None]).clamp_min(1e-8).log().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 50 and step != steps:
            continue
        gain, threshold, counts = validate(model, sets["validation"])
        result = dict(step=step, gain_pct=100*gain, threshold=threshold, counts=counts)
        history.append(result)
        print(result, flush=True)
        if gain > best:
            best = gain
            temporary = DEST / "best.tmp"
            torch.save(dict(weights=model.state_dict(), **result, **cache), temporary)
            temporary.replace(DEST / "best.pt")
    save(DEST / "training.json", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["extract", "train"])
    parser.add_argument("--steps", type=int, default=450)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    DEST.mkdir(exist_ok=True)
    if args.command == "extract":
        extract()
    else:
        train(args.steps)
