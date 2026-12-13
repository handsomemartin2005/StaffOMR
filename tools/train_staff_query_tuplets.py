"""Train group-level triplet recognition on positioned OLiMPiC source events."""
import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from staff_query_b1 import B1Reader
from staff_query_b1_refiner import REFINER_DIR, staff_inputs
from staff_query_data import CORPUS, derive, save, split, strips
from staff_query_tuplets import TRIPLET_RATIOS, TupletHead, select_members
from staff_ten_per_dataset import MANIFEST

DEST = REFINER_DIR / "tuplets"
CACHE = DEST / "source"


def annotated_groups(path):
    return part_tuplet_groups(ET.parse(path).getroot().find("part"))


def part_tuplet_groups(part):
    groups = defaultdict(list)
    active = {}
    for index, note in enumerate(part.findall("measure/note"), 1):
        staff = int(note.findtext("staff", "1"))
        scope = (staff, note.findtext("voice", "1"))
        tags = note.findall("notations/tuplet")
        for tag in tags:
            if tag.get("type") == "start":
                active[(*scope, tag.get("number", "1"))] = []
        actual = int(note.findtext("time-modification/actual-notes", "1"))
        normal = int(note.findtext("time-modification/normal-notes", "1"))
        if note.get("print-object") != "no" and Fraction(normal, actual) == Fraction(2, 3):
            for key, members in active.items():
                if key[:2] == scope:
                    members.append(index)
        for tag in tags:
            if tag.get("type") == "stop":
                group = active.pop((*scope, tag.get("number", "1")), [])
                if len(group) >= 2:
                    groups[staff].append(group)
    return groups


def match_events(data, reference, indices, groups):
    delta = data["xy"][:, None] * 4 - reference[None, :, :2]
    distance = np.hypot(delta[..., 0] / 9, delta[..., 1] / 5)
    eligible = (distance <= 1) & ((data["original"][:, None] < 0) == (reference[None, :, 2] == 1))
    rows, cols = linear_sum_assignment(np.where(eligible, distance, 1000))
    valid = eligible[rows, cols]
    owners = {indices[col]: row for row, col in zip(rows[valid], cols[valid], strict=True)}
    ratio = np.full(len(data["xy"]), -1, dtype=np.int64)
    ratio[rows[valid]] = reference[cols[valid], 5].astype(int)
    membership = np.zeros((len(groups), len(ratio)), dtype=np.bool_)
    for index, group in enumerate(groups):
        matched = [owners[note] for note in group if note in owners]
        if len(matched) >= 2 and len(matched) * 3 >= len(group) * 2:
            membership[index, matched] = True
    return ratio, membership[membership.any(1)]


def extract(limit):
    sources = split()
    panel = json.loads(MANIFEST.read_bytes())["pages"]
    test_works = {item["image"].split("/")[-2] for page in panel if page["dataset"] == "OLiMPiC"
                  for item in page["items"]}
    if any(name.split("/")[1] in test_works for key in ("train", "validation") for name in sources[key]):
        raise ValueError("OLiMPiC test work appears in the tuplet sources")
    reader = B1Reader()
    for stage in ("train", "validation"):
        names = sources[stage][:limit] if stage == "train" and limit else sources[stage]
        directory = CACHE / stage
        directory.mkdir(parents=True, exist_ok=True)
        for index, name in enumerate(names, 1):
            dest = directory / (name.replace("/", "_") + ".npz")
            if dest.exists():
                continue
            image = CORPUS / (name + ".png")
            reference = CORPUS / (name + ".musicxml")
            _, staves, hand = reader.predict(image, return_context=True, rhythm_context=True)
            indices = []
            labels = derive(reference, strips(image, True, hand), visible_only=True, note_indices=indices)
            groups = annotated_groups(reference)
            arrays = {}
            for staff in staves:
                staff_id = staff["events"][0]["staff"]
                if staff_id > len(labels) or not labels[staff_id - 1]:
                    continue
                data = staff_inputs(staff, hand, rhythm=True)
                data["rhythm_pixels"] = staff["rhythm_pixels"]
                rows = np.asarray(labels[staff_id - 1])
                data["ratio"], data["membership"] = match_events(data, rows, indices[staff_id - 1], groups[staff_id])
                arrays.update({f"{staff_id}:{key}": value for key, value in data.items()})
            temporary = dest.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **arrays)
            temporary.replace(dest)
            if index % 100 == 0 or index == len(names):
                print("extracted", stage, index, "/", len(names), flush=True)


def source(stage):
    staves = []
    for path in sorted((CACHE / stage).glob("*.npz")):
        with np.load(path) as archive:
            records = defaultdict(dict)
            for key in archive.files:
                staff, feature = key.split(":")
                records[staff][feature] = archive[key]
            staves.extend(records.values())
    return staves


def tensor(staff):
    return {key: torch.as_tensor(value, device="cuda") for key, value in staff.items()}


def targets(data, output):
    _, _, _, inside, starts, stops = output
    ratio = data["ratio"]
    triplet = torch.isin(ratio, ratio.new_tensor(TRIPLET_RATIOS))
    truth = torch.zeros(len(starts), dtype=torch.bool, device=ratio.device)
    members = torch.zeros_like(inside)
    x = data["xy"][:, 0]
    for group in data["membership"]:
        span = (starts == x[group].min()) & (stops == x[group].max())
        truth |= span
        members |= span[:, None] & group
    labeled = ratio >= 0
    overlapping = (inside & triplet).sum(1)
    known = truth | (inside & labeled).sum(1).ge(2) & (
        (overlapping == 0) | (inside & data["membership"].any(0)).any(1))
    return triplet, labeled, truth, members, known


def loss_for(data, output):
    event, span, member, inside, _, _ = output
    triplet, labeled, truth, members, known = targets(data, output)
    loss = event.sum() * 0
    if labeled.any():
        loss += F.binary_cross_entropy_with_logits(event[labeled], triplet[labeled].float(),
                                                   pos_weight=event.new_tensor(3.))
    if known.any():
        loss += F.binary_cross_entropy_with_logits(span[known], truth[known].float(),
                                                   pos_weight=span.new_tensor(12.))
    active = truth[:, None] & inside & labeled[None, :]
    if active.any():
        loss += F.binary_cross_entropy_with_logits(member[active], members[active].float())
    return loss


@torch.inference_mode()
def validate(model, staves):
    thresholds = (.35, .45, .55, .65, .75, .8, .85, .9, .95, 1.01)
    counts = {structured: {threshold: Counter() for threshold in thresholds}
              for structured in (True, False)}
    for staff in staves:
        data = tensor(staff)
        output = model(data)
        ratio = staff["ratio"]
        target = np.isin(ratio, TRIPLET_RATIOS)
        original = staff["duration_original"][:, 2]
        eligible = (original == 0) & (staff["duration_original"][:, 3] == 0)
        for structured, configs in counts.items():
            for threshold, results in configs.items():
                selected = eligible & select_members(output, data["xy"], threshold, structured)
                results.update(fixes=int((selected & target).sum()),
                               errors=int((selected & (ratio >= 0) & ~target).sum()),
                               unknown=int((selected & (ratio < 0)).sum()),
                               changes=int(selected.sum()), possible=int((eligible & target).sum()))
    return {("structured" if structured else "independent"): max(
        [(dict(threshold=threshold, **row)) for threshold, row in configs.items()],
        key=lambda row: (row["fixes"] - row["errors"] - row["unknown"], row["threshold"]))
        for structured, configs in counts.items()}


def train(steps, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    training, validation = source("train"), source("validation")
    positive = [r for r in training if len(r["membership"])]
    print("source staves", len(training), len(validation), "with groups", len(positive), flush=True)
    model = TupletHead().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0007)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00008)
    log = []
    best = {"structured": -1, "independent": -1}
    for step in range(1, steps + 1):
        model.train()
        batch = [rows[i] for rows in (training, positive) for i in rng.integers(len(rows), size=3)]
        optimizer.zero_grad(set_to_none=True)
        for staff in batch:
            data = tensor(staff)
            loss = loss_for(data, model(data)) / len(batch)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        scheduler.step()
        if step % 200 != 0 and step != steps:
            continue
        model.eval()
        results = validate(model, validation)
        record = dict(step=step, **results)
        log.append(record)
        save(DEST / "training.json", log)
        print(record, flush=True)
        for name, row in results.items():
            gain = row["fixes"] - row["errors"] - row["unknown"]
            if gain > best[name]:
                best[name] = gain
                path = DEST / (name + ".pt")
                temporary = path.with_suffix(".tmp")
                torch.save(dict(weights=model.state_dict(), structured=name == "structured",
                                step=step, seed=seed, validation=row), temporary)
                temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["extract", "train"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=77141)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.command == "extract":
        extract(args.limit)
    else:
        train(args.steps, args.seed)
