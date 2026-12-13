"""Supervise triplet numeral localization and event membership from GrandStaff renders."""
import argparse
import hashlib
import json
import re
from collections import Counter
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import torch
import verovio
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF, NS, archive_scores, note_attributes
from staff_query_b1_refiner import B1RefinedReader, REFINER_DIR, staff_inputs
from staff_query_data import HEIGHT, MID, save, strips
from staff_query_tuplets import TRIPLET_RATIOS, TupletMarkHead, select_members
from train_staff_query_pitch_fusion import EXPERT
from train_staff_query_tuplets import loss_for, match_events, tensor


DEST = REFINER_DIR / "tuplet_marks"
XLINK = "{http://www.w3.org/1999/xlink}href"


def engraving(raw, image, toolkit):
    root = ET.fromstring(raw)
    attributes = note_attributes(root.find("part"))
    if not toolkit.loadData(ET.tostring(root, encoding="unicode")):
        raise ValueError(f"Could not replay the source engraving for {image}")
    svg = ET.fromstring(toolkit.renderToSVG(1))
    viewport = svg.find("svg:svg", NS)
    margin = viewport.find("svg:g[@class='page-margin']", NS)
    dx, dy = map(int, re.findall(r"-?\d+", margin.get("transform")))
    _, _, width, height = map(float, viewport.get("viewBox").split())
    gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    if abs(gray.shape[1] - float(svg.get("width").removesuffix("px"))) > 1 or (
            abs(gray.shape[0] - float(svg.get("height").removesuffix("px"))) > 1):
        raise ValueError(f"Engraving replay dimensions differ for {image}")
    sx, sy = gray.shape[1]/width, gray.shape[0]/height
    sections = strips(image, normalize_paper=True)
    return attributes, margin, sections, (dx, dy, sx, sy)


def annotations(raw, image, toolkit, engraving_data=None):
    attributes, margin, sections, (dx, dy, sx, sy) = (
        engraving(raw, image, toolkit) if engraving_data is None else engraving_data)
    references = [([], [], [], []) for _ in sections]
    staff_of = {}
    for box in margin.iterfind(".//svg:g", NS):
        identifier = box.get("id", "")
        event_id = identifier.removeprefix("bbox-")
        if not identifier.startswith("bbox-event-") or event_id not in attributes or len(box) != 1:
            continue
        rect = box[0]
        x = (float(rect.get("x")) + float(rect.get("width"))/2 + dx)*sx
        y = (float(rect.get("y")) + float(rect.get("height"))/2 + dy)*sy
        staff = min(range(len(sections)), key=lambda i: abs(y-sections[i][1][1]))
        strip, (left, mid, scale) = sections[staff]
        x, y = (x-left)*scale, MID+(y-mid)*scale
        if 0 <= x < strip.shape[1] and 0 <= y < HEIGHT:
            ids, rows, _, _ = references[staff]
            ids.append(event_id)
            rows.append([x, y, *attributes[event_id][:8]])
            staff_of[event_id] = staff
    for group in margin.iterfind(".//svg:g[@class='tuplet']", NS):
        number = group.find("svg:g[@class='tupletNum']", NS)
        if number is None or [use.get(XLINK, "").split("-")[0] for use in number.findall("svg:use", NS)] != ["#E883"]:
            continue
        members = [element.get("id") for element in group.iter()
                   if element.get("id") in staff_of and attributes[element.get("id")][3] in TRIPLET_RATIOS]
        if not members:
            continue
        staff = Counter(staff_of[note] for note in members).most_common(1)[0][0]
        rect = number.find("svg:g/svg:rect", NS)
        if rect is None:
            continue
        strip, (left, mid, scale) = sections[staff]
        x = ((float(rect.get("x")) + float(rect.get("width"))/2 + dx)*sx-left)*scale
        y = MID+((float(rect.get("y")) + float(rect.get("height"))/2 + dy)*sy-mid)*scale
        if 0 <= x < strip.shape[1] and 0 <= y < HEIGHT:
            _, _, groups, marks = references[staff]
            groups.append([note for note in members if staff_of[note] == staff])
            marks.append((x, y))
    return sections, references


def extract():
    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    lookup = {row["identity"]: row for row in metadata}
    reader = B1RefinedReader(print_checkpoint=EXPERT)
    toolkit = verovio.toolkit()
    toolkit.setOptions(dict(svgBoundingBoxes=True, adjustPageHeight=True, breaks="none", pageWidth=6000, scale=55))
    counts = Counter()
    for identity, raw in archive_scores():
        if identity not in lookup:
            continue
        row = lookup[identity]
        stage, index = row["stage"], row["index"]
        cache = DEST / stage / f"{index:04}.npz"
        cache.parent.mkdir(parents=True, exist_ok=True)
        counts["seen"] += 1
        if cache.exists():
            continue
        if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError(f"Source score changed for {identity}")
        path = GRANDSTAFF / stage / f"{index:04}.png"
        sections, references = annotations(raw, path, toolkit)
        _, context, hand = reader.base.predict(path, return_context=True, rhythm_context=True)
        arrays = {}
        if not hand:
            for staff in context:
                i = staff["events"][0]["staff"] - 1
                ids, labels, groups, marks = references[i]
                data = staff_inputs(staff, False, rhythm=True)
                data["rhythm_pixels"] = staff["rhythm_pixels"]
                data["staff_pixels"] = sections[i][0]
                data["marks"] = np.asarray(marks, dtype=np.float32).reshape(-1, 2)
                data["ratio"], data["membership"] = match_events(data, np.asarray(labels).reshape(-1, 10),
                                                                  ids, groups)
                arrays.update({f"{i}:{name}": value for name, value in data.items()})
                counts["marks"] += len(marks)
                counts["groups"] += len(data["membership"])
        temporary = cache.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(cache)
        if counts["seen"] % 100 == 0:
            print(dict(counts), flush=True)
    print(dict(counts), flush=True)
    save(DEST / "extraction.json", dict(counts))


def source(stage):
    staves = []
    for path in sorted((DEST / stage).glob("*.npz")):
        with np.load(path) as archive:
            records = {}
            for key in archive.files:
                staff, feature = key.split(":")
                records.setdefault(staff, {})[feature] = archive[key]
            staves.extend(records.values())
    return staves


def mark_loss(logits, centers):
    x = torch.arange(logits.shape[1], device=logits.device) * 2
    y = torch.arange(logits.shape[0], device=logits.device) * 2
    distance = (x[None, None] - centers[:, 0, None, None]).square()
    distance = distance + (y[None, :, None] - centers[:, 1, None, None]).square()
    target = (distance <= 2.5**2).any(0)
    probability = logits.sigmoid()
    positive = F.softplus(-logits) * (1 - probability).square() * target
    negative = F.softplus(logits) * probability.square() * ~target
    return (positive.sum() + .7 * negative.sum()) / max(4, int(target.sum()))


@torch.inference_mode()
def validate(model, staves):
    thresholds = (.35, .5, .65, .75, .85, .9, .95, .975, .99, 1.01)
    scores = {t: Counter() for t in thresholds}
    glyph_counts = Counter()
    for staff in staves:
        data = tensor(staff)
        output, marks = model(data)
        ratio = staff["ratio"]
        target = np.isin(ratio, TRIPLET_RATIOS)
        raw = staff["duration_original"]
        eligible = (raw[:, 2] == 0) & (raw[:, 3] == 0)
        for threshold, counts in scores.items():
            chosen = eligible & select_members(output, data["xy"], threshold, True)
            counts.update(fixes=int((chosen & target).sum()), errors=int((chosen & (ratio >= 0) & ~target).sum()),
                          unknown=int((chosen & (ratio < 0)).sum()), changes=int(chosen.sum()))
        if marks is not None:
            maxima = F.max_pool2d(marks[None, None], 5, 1, 2)[0, 0]
            predicted = torch.nonzero((marks == maxima) & (marks >= 0))[:, [1, 0]].cpu().numpy()*2
            reference = staff["marks"]
            distance = np.linalg.norm(predicted[:, None] - reference[None, :], axis=2)
            left, right = linear_sum_assignment(np.where(distance <= 5, distance, 1000))
            glyph_counts.update(matched=int((distance[left, right] <= 5).sum()),
                                predicted=len(predicted), labeled=len(reference))
    threshold, best = max(scores.items(), key=lambda item: (item[1]["fixes"] - item[1]["errors"] -
                                                            item[1]["unknown"], item[0]))
    return dict(**best, threshold=threshold, glyphs=dict(glyph_counts))


def train(use_marks, steps):
    training, validation = source("train"), source("validation")
    positive = [staff for staff in training if len(staff["membership"])]
    torch.manual_seed(77141)
    rng = np.random.default_rng(77141)
    model = TupletMarkHead(use_marks=use_marks).cuda()
    baseline = torch.load(REFINER_DIR / "tuplets/structured.pt", map_location="cpu", weights_only=True)
    model.events.load_state_dict(baseline["weights"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00065)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.000065)
    label = "marks" if use_marks else "control"
    history = []
    best = -10**9
    print("source staves", len(training), len(validation), "training staves with groups", len(positive), flush=True)
    for step in range(1, steps + 1):
        model.train()
        batch = [rows[i] for rows in (training, positive) for i in rng.integers(len(rows), size=3)]
        optimizer.zero_grad(set_to_none=True)
        for staff in batch:
            data = tensor(staff)
            output, marks = model(data)
            loss = loss_for(data, output)
            if marks is not None:
                loss += mark_loss(marks, data["marks"])
            (loss / len(batch)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        schedule.step()
        if step % 200 and step != steps:
            continue
        result = dict(step=step, **validate(model.eval(), validation))
        history.append(result)
        save(DEST / f"{label}_training.json", history)
        print(result, flush=True)
        gain = result["fixes"] - result["errors"] - result["unknown"]
        if gain > best:
            best = gain
            temporary = DEST / (label + ".tmp")
            torch.save(dict(weights=model.state_dict(), use_marks=use_marks, **result), temporary)
            temporary.replace(DEST / (label + ".pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["extract", "train"])
    parser.add_argument("--variant", choices=["marks", "control"], default="marks")
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.command == "extract":
        extract()
    else:
        train(args.variant == "marks", args.steps)
