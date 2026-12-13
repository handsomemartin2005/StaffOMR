"""Train a direction-three B1 refiner on exact GrandStaff-LMX source labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF
from staff_query_b1 import B1Reader, H1_BASES
from staff_query_b1_refiner import B1EventRefiner, midi, staff_inputs
from staff_query_data import OUT, ROOT, save
from staff_query_model import attrs_to_event
from staff_query_repaired import RepairedReader
from train_staff_query_grandstaff import records


EXPERT = GRANDSTAFF / "staff_context_events_jitter" / "best.pt"
DEST = OUT / "b1_refiner" / "grandstaff_refiner" / "event_pitch"


def match_staff(staff, labels):
    data = staff_inputs(staff, False, rhythm=True)
    xy = data["xy"].astype(np.float32) * 4
    labels = np.asarray(labels, dtype=np.float32).reshape(-1, 10)
    if not len(xy) or not len(labels):
        return None
    delta = xy[:, None] - labels[None, :, :2]
    distance = np.hypot(delta[..., 0] / 9, delta[..., 1] / 5)
    valid = distance <= 1
    left, right = linear_sum_assignment(np.where(valid, distance, 1000))
    keep = valid[left, right]
    left, right = left[keep], right[keep]
    target = np.full(len(xy), -1, dtype=np.int64)
    duration = np.full((len(xy), 4), -1, dtype=np.int64)
    for event_index, label_index in zip(left, right, strict=True):
        row = labels[label_index]
        base = int(row[7])
        if base not in H1_BASES:
            continue
        attributes = [int(row[2]), int(row[3]), int(row[4]), int(row[5]),
                      int(row[6]), H1_BASES.index(base), int(row[9])]
        pitch, _ = attrs_to_event(attributes, float(row[1]))
        if pitch != "R":
            target[event_index] = midi(pitch)
        duration[event_index] = attributes[1], attributes[2], attributes[3], attributes[6]
    data["target"] = target
    data["duration_target"] = duration
    return data if (target >= 0).any() else None


def extract(destination=DEST, expert=EXPERT):
    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    reader = B1Reader(reader=RepairedReader(print_checkpoint=expert))
    destination.mkdir(parents=True, exist_ok=True)
    stats = {}
    for stage in ("train", "validation"):
        rows = records(stage, metadata)
        output = []
        cache = destination / f"{stage}.npz"
        for index, (sample, staff_id, image, labels) in enumerate(rows):
            path = GRANDSTAFF / stage / f"{int(sample):04}.png"
            if index == 0 or rows[index-1][0] != sample:
                # Keep the sparse event decoder's pitch posterior in the
                # cache.  The joint refiner uses this native-resolution
                # direction-three cue in addition to the exact labels.
                _, context, _ = reader.predict(path, return_context=True,
                                                capture_event_pitch=True)
            staff = next((item for item in context
                          if item["events"][0]["staff"] == int(staff_id) + 1), None)
            if staff is None:
                continue
            data = match_staff(staff, labels)
            if data is not None:
                output.append(data)
        arrays = {f"{i}:{key}": value for i, data in enumerate(output)
                  for key, value in data.items()}
        np.savez_compressed(cache, **arrays)
        stats[stage] = dict(staves=len(output), labeled=int(sum((d["target"] >= 0).sum() for d in output)))
        print(stage, stats[stage], flush=True)
    save(destination / "source.json", dict(expert_sha256=hashlib.sha256(expert.read_bytes()).hexdigest(),
                                            rendered_sha256=hashlib.sha256((GRANDSTAFF / "rendered.json").read_bytes()).hexdigest(),
                                            stats=stats))


def load_stage(path):
    with np.load(path) as archive:
        groups = {}
        for key in archive.files:
            index, name = key.split(":")
            groups.setdefault(index, {})[name] = archive[key]
        return list(groups.values())


def batch(staves):
    data = {name: torch.as_tensor(np.concatenate([staff[name] for staff in staves]), device="cuda")
            for name in staves[0]}
    group = torch.arange(len(staves), device="cuda").repeat_interleave(
        torch.tensor([len(staff["xy"]) for staff in staves], device="cuda"))
    return data, group


@torch.inference_mode()
def validate(model, staves):
    rows = []
    for start in range(0, len(staves), 8):
        data, group = batch(staves[start:start+8])
        probability = model(data, group, min(8, len(staves)-start))
        valid = data["target"] >= 0
        confidence, prediction = probability[valid].max(1)
        rows.append(torch.stack((confidence, prediction, data["target"][valid],
                                 data["original"][valid]), 1).cpu().numpy())
    values = np.concatenate(rows)
    confidence, prediction, target, original = values.T
    best = None
    for threshold in (0., .15, .25, .35, .45, .55, .65, .75, .85, .95, 1.01):
        chosen = np.where(confidence >= threshold, prediction, original)
        score = int((chosen == target).sum())
        candidate = (score, -threshold, int((chosen != original).sum()))
        if best is None or candidate > best[0]:
            best = (candidate, threshold, int((original == target).sum()), len(target))
    _, threshold, baseline, total = best
    return dict(threshold=threshold, baseline=baseline, correct=best[0][0],
                total=total, changes=best[0][2], gain=best[0][0]-baseline)


def train(steps=900, seed=77141, destination=DEST):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    training = load_stage(destination / "train.npz")
    development = load_stage(destination / "validation.npz")
    base = torch.load(OUT / "b1_refiner" / "aligned_full" / "best.pt",
                      map_location="cpu", weights_only=True)
    options = dict(attention=True, grammar=True, event_pitch=True)
    model = B1EventRefiner(**options).cuda()
    source = base["model"]
    current = model.state_dict()
    compatible = {key: value for key, value in source.items()
                  if key in current and value.shape == current[key].shape}
    model.load_state_dict(compatible, strict=False)
    with torch.no_grad():
        model.project[0].weight[:, :source["project.0.weight"].shape[1]].copy_(
            source["project.0.weight"])
        model.project[0].weight[:, source["project.0.weight"].shape[1]:].zero_()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00015)
    best = -1
    history = []
    for step in range(1, steps + 1):
        selected = [training[i] for i in rng.integers(len(training), size=8)]
        data, group = batch(selected)
        model.train()
        probability = model(data, group, len(selected))
        valid = data["target"] >= 0
        target = data["target"][valid]
        original = data["original"][valid]
        weight = torch.where(target != original, 2., 1.)
        loss = -(probability[valid][torch.arange(len(target), device="cuda"), target].clamp_min(1e-8).log() * weight).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        schedule.step()
        if step % 100 and step != steps:
            continue
        result = dict(step=step, loss=float(loss.detach()), **validate(model.eval(), development))
        history.append(result)
        print(result, flush=True)
        if result["gain"] > best:
            best = result["gain"]
            torch.save(dict(model=model.state_dict(), options=options,
                            expert_sha256=hashlib.sha256(EXPERT.read_bytes()).hexdigest(), **result),
                       destination / "best.pt")
        save(destination / "training.json", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("extract", "train"))
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--destination", type=Path, default=DEST)
    parser.add_argument("--expert", type=Path, default=EXPERT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.command == "extract":
        extract(args.destination, args.expert.resolve())
    else:
        train(args.steps, destination=args.destination)
