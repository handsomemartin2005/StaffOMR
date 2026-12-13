"""Fit a score-aware duration correction on the adapted expert's decoded events."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from staff_query_b1_refiner import B1RefinedReader, DurationFusion, REFINER_DIR, duration_candidate, staff_inputs
from staff_query_data import CORPUS, save, split
from staff_query_tuplets import TRIPLET_RATIOS
from train_staff_query_b1_refiner import attach_targets, batch, load_source
from train_staff_query_pitch_fusion import EXPERT, GRANDSTAFF, rendered_sources, source_labels

DEST = REFINER_DIR / "duration_fusion"


def extract(expert=EXPERT, destination=DEST):
    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    reader = B1RefinedReader(print_checkpoint=expert)
    splits = split()
    rng = np.random.default_rng(77141)
    for stage in ("train", "validation"):
        olympic = [(CORPUS / (name + ".png"), None) for name in splits[stage]]
        for domain, paths in (("grandstaff", list(rendered_sources(metadata, stage))), ("olimpic", olympic)):
            if stage == "train":
                paths = [paths[i] for i in rng.choice(len(paths), 260, replace=False)]
            directory = destination / domain / stage
            directory.mkdir(parents=True, exist_ok=True)
            for i, (path, labels) in enumerate(paths, 1):
                target = directory / f"{i:04}.npz"
                if target.exists():
                    continue
                _, context, hand = reader.base.predict(path, return_context=True, rhythm_context=True,
                                                       capture_event_pitch=True)
                if labels is None and not hand:
                    labels = source_labels(path.relative_to(CORPUS).with_suffix("").as_posix(), "print", path, hand)
                groups = []
                if not hand:
                    for staff in context:
                        staff_id = staff["events"][0]["staff"]
                        if staff_id not in labels or "event_logits" not in staff:
                            continue
                        inputs = staff_inputs(staff, hand, rhythm=True)
                        inputs["event_logits"] = staff["event_logits"]
                        inputs["rhythm_pixels"] = staff["rhythm_pixels"]
                        attach_targets(inputs, labels[staff_id], rhythm=True)
                        groups.append(inputs)
                temporary = target.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, **{f"{j}:{key}": value for j, group in enumerate(groups)
                                                 for key, value in group.items()})
                temporary.replace(target)
                if i % 50 == 0 or i == len(paths):
                    print("extracted", domain, stage, i, "/", len(paths), flush=True)
    save(destination / "cache.json", {"expert_sha256": hashlib.sha256(expert.read_bytes()).hexdigest()})


@torch.inference_mode()
def validate(model, development, *, keep_ratio=False):
    counts = {}
    for domain, staves in development.items():
        observations = []
        mismatches = np.zeros(4, dtype=int)
        for start in range(0, len(staves), 8):
            current = staves[start:start+8]
            data, groups = batch(current)
            original = data["duration_original"]
            target = data["duration_target"].clone()
            if keep_ratio:
                target[:, 2:4] = original[:, 2:4]
            known = (target >= 0).all(1)
            old = model.indices(original)
            truth = model.indices(target.clamp_min(0))
            rhythm = model(data, groups, len(current), keep_ratio=keep_ratio)
            score, candidate = duration_candidate(rhythm, old, "proposal")
            triplet = torch.isin(target[:, 2], target.new_tensor(TRIPLET_RATIOS))
            observations.append(torch.stack((score[known], candidate[known] != old[known],
                                             candidate[known] == truth[known], old[known] == truth[known],
                                             triplet[known]), 1))
            mismatches += ((target >= 0) & (target != original)).sum(0).cpu().numpy()
        counts[domain] = torch.cat(observations).cpu().numpy().T, mismatches.tolist()
    peaks = []
    for threshold in (.02, .04, .06, .09, .13, .18, .25, .35, .5, .65, 1.01):
        domains = {}
        for domain, ((score, different, candidate, old, triplet), mismatches) in counts.items():
            use = (score >= threshold) & different.astype(bool)
            corrected = np.where(use, candidate, old)
            triplet = triplet.astype(bool)
            domains[domain] = dict(total=len(old), baseline=int(old.sum()),
                                   corrected=int(corrected.sum()), changed=int(use.sum()),
                                   triplets=dict(total=int(triplet.sum()), baseline=int(old[triplet].sum()),
                                                 corrected=int(corrected[triplet].sum())),
                                   attribute_mismatches=dict(zip(("type", "dots", "ratio", "grace"), mismatches)))
        gain = np.mean([(r["corrected"] - r["baseline"]) / r["total"] for r in domains.values()])
        peaks.append((float(gain), threshold, domains))
    return max(peaks, key=lambda row: (row[0], row[1]))


def train(variant, steps, *, expert=EXPERT, destination=DEST, keep_ratio=False):
    cache = json.loads((destination / "cache.json").read_bytes())
    if hashlib.sha256(expert.read_bytes()).hexdigest() != cache["expert_sha256"]:
        raise ValueError("Duration inputs were extracted from a different expert")
    training = {name: load_source(name, "train", destination) for name in ("grandstaff", "olimpic")}
    development = {name: load_source(name, "validation", destination) for name in training}
    fit(variant == "wide", steps, training, development, destination / variant, cache,
        keep_ratio=keep_ratio)


def fit(wide, steps, training, development, dest, cache, target_batch=10, *, keep_ratio=False):
    if target_batch % len(training):
        raise ValueError("Training batch must divide evenly across source groups")
    torch.manual_seed(77141)
    rng = np.random.default_rng(77141)
    model = DurationFusion(wide=wide).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0001)
    dest.mkdir(parents=True, exist_ok=True)
    best = -1.
    history = []
    for step in range(1, steps + 1):
        model.train()
        staves = [rows[i] for rows in training.values()
                  for i in rng.integers(len(rows), size=target_batch//len(training))]
        data, groups = batch(staves)
        mixture, proposal, _, gate, logits = model(data, groups, len(staves), keep_ratio=keep_ratio)
        target = data["duration_target"].clone()
        if keep_ratio:
            target[:, 2:4] = data["duration_original"][:, 2:4]
        known = (target >= 0).all(1)
        if not known.any():
            continue
        truth = model.indices(target[known])
        old = model.indices(data["duration_original"][known])
        incorrect = (old != truth).float()
        row = torch.arange(len(truth), device="cuda")
        loss = -(mixture[known][row, truth].clamp_min(1e-8).log()*(1+incorrect)).mean()
        loss -= .3 * proposal[known][row, truth].clamp_min(1e-8).log().mean()
        loss += .15 * F.binary_cross_entropy(gate[known], incorrect)
        for i, (values, weight) in enumerate(zip(logits, (.5, .3, .45, .2), strict=True)):
            valid = target[:, i] >= 0
            if valid.any():
                loss += weight * F.cross_entropy(values[valid], target[valid, i])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        scheduler.step()
        if step % 100 and step != steps:
            continue
        gain, threshold, domains = validate(model.eval(), development, keep_ratio=keep_ratio)
        record = dict(step=step, gain_pct=100*gain, threshold=threshold, domains=domains)
        history.append(record)
        save(dest / "training.json", history)
        print(record, flush=True)
        if gain > best:
            best = gain
            temporary = dest / "best.tmp"
            torch.save(dict(weights=model.state_dict(), wide=model.wide, keep_ratio=keep_ratio,
                            **record, **cache), temporary)
            temporary.replace(dest / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["extract", "train"])
    parser.add_argument("--variant", default="wide", choices=["wide", "local"])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--expert", type=Path, default=EXPERT)
    parser.add_argument("--destination", type=Path, default=DEST)
    parser.add_argument("--keep-ratio", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.command == "extract":
        extract(args.expert, args.destination)
    else:
        train(args.variant, args.steps, expert=args.expert,
              destination=args.destination, keep_ratio=args.keep_ratio)
