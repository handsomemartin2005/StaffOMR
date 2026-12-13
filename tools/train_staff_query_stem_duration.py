"""Learn note duration from glyphs and supervised stem endpoints."""
import argparse
import hashlib
import json
import re
from collections import Counter

import cv2
import numpy as np
import torch
import verovio
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF, NS, archive_scores
from staff_query_b1_refiner import B1RefinedReader, DURATION_IDS, DURATION_ROWS, REFINER_DIR, event_duration, staff_inputs, refine_staff
from staff_query_data import MID, RATIOS, save
from staff_query_stem_duration import StemDurationHead, propose_duration
from train_staff_query_pitch_fusion import EXPERT
from train_staff_query_tuplet_marks import annotations, engraving


DEST = REFINER_DIR / "stem_duration"


def stem_endpoints(margin, sections, transform, references):
    dx, dy, sx, sy = transform
    staff_of = {note: staff for staff, (ids, _, _, _) in enumerate(references) for note in ids}
    points = {}
    for node in margin.iterfind(".//svg:g[@class='note']", NS):
        note = node.get("id")
        if note not in staff_of:
            continue
        stem = node.find("svg:g[@class='stem']/svg:path", NS)
        if stem is None:
            continue
        segment = re.fullmatch(r"M(-?\d+) (-?\d+) L(-?\d+) (-?\d+)", stem.get("d", ""))
        if segment is None:
            continue
        _, _, x, y = map(int, segment.groups())
        _, (left, middle, scale) = sections[staff_of[note]]
        points[note] = (((x+dx)*sx-left)*scale, ((y+dy)*sy-middle)*scale+MID)
    return points


@torch.inference_mode()
def extract():
    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    lookup = {item["identity"]: item for item in metadata}
    reader = B1RefinedReader(print_checkpoint=EXPERT, tuplet_checkpoint=REFINER_DIR / "tuplet_marks/marks.pt")
    toolkit = verovio.toolkit()
    toolkit.setOptions(dict(svgBoundingBoxes=True, adjustPageHeight=True, breaks="none", pageWidth=6000, scale=55))
    stats = Counter()
    for identity, raw in archive_scores():
        if identity not in lookup:
            continue
        item = lookup[identity]
        stage, number = item["stage"], item["index"]
        path = GRANDSTAFF / stage / f"{number:04}.png"
        cache = DEST / stage / f"{number:04}.npz"
        cache.parent.mkdir(exist_ok=True, parents=True)
        if cache.exists():
            continue
        if hashlib.sha256(raw).hexdigest() != item["source_sha256"]:
            raise ValueError(f"Source score changed for {identity}")
        data = engraving(raw, path, toolkit)
        _, margin, sections, transform = data
        _, references = annotations(raw, path, toolkit, engraving_data=data)
        endpoints = stem_endpoints(margin, sections, transform, references)
        _, staves, hand = reader.base.predict(path, return_context=True, rhythm_context=True,
                                              capture_event_pitch=True)
        arrays = {}
        if not hand:
            for index, staff in enumerate(staves):
                staff_id = staff["events"][0]["staff"]-1
                ids, labels, _, _ = references[staff_id]
                if not len(labels):
                    continue
                events = refine_staff(reader.model, staff, hand, reader.threshold, tuplet_decoder=reader.tuplets)
                inputs = staff_inputs(dict(staff, events=events), hand, rhythm=True)
                coords = inputs["xy"]*4
                reference = np.asarray(labels).reshape(-1, 10)
                delta = coords[:, None] - reference[None, :, :2]
                distance = np.hypot(delta[..., 0]/7, delta[..., 1]/4)
                eligible = (distance <= 1) & ((reference[None, :, 2] == 1) == (inputs["original"][:, None] < 0))
                rows, cols = linear_sum_assignment(np.where(eligible, distance, 1000))
                keep = eligible[rows, cols]
                rows, cols = rows[keep], cols[keep]
                duration = np.full((len(events), 4), -1, dtype=np.int64)
                duration[rows] = reference[cols][:, (3, 4, 5, 9)].astype(int)
                ends = np.full((len(events), 2), np.nan, dtype=np.float32)
                for prediction, matched in zip(rows, cols, strict=True):
                    if ids[matched] in endpoints:
                        ends[prediction] = endpoints[ids[matched]] - coords[prediction]
                inputs.update(rhythm_pixels=staff["rhythm_pixels"], duration_target=duration,
                              event_logits=staff["event_logits"], stem_target=ends)
                arrays.update({f"{index}:{field}": value for field, value in inputs.items()})
                stats["matched"] += len(rows)
                stats["stem_endpoints"] += int(np.isfinite(ends[:, 0]).sum())
        temporary = cache.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(cache)
        stats["scores"] += 1
        if stats["scores"] % 100 == 0:
            print(dict(stats), flush=True)
    save(DEST / "extraction.json", dict(stats))
    print(dict(stats), flush=True)


def source(stage):
    staves = []
    for path in sorted((DEST / stage).glob("*.npz")):
        with np.load(path) as archive:
            groups = {}
            for name in archive.files:
                index, field = name.split(":")
                groups.setdefault(index, {})[field] = archive[name]
            staves.extend(groups.values())
    return staves


def tensor(staff):
    return {key: torch.as_tensor(value, device="cuda") for key, value in staff.items()}


def duration_ids(rows, table):
    typ, dots, ratio, grace = rows.unbind(1)
    return table[((typ*4+dots)*len(RATIOS)+ratio)*2+grace]


@torch.inference_mode()
def validate(model, development, lengths):
    trials = {threshold: Counter() for threshold in (.02, .05, .1, .15, .2, .3, .4, .5, .65, .8, 1.01)}
    endpoints = Counter()
    for staff in development:
        data = tensor(staff)
        score, candidate = propose_duration(model, data)
        target = data["duration_target"]
        valid = (target >= 0).all(1)
        old = duration_ids(data["duration_original"][valid], lengths)
        new = duration_ids(candidate[valid], lengths)
        truth = duration_ids(target[valid], lengths)
        for threshold, stats in trials.items():
            use = (score[valid] >= threshold) & (old != new)
            stats.update(total=len(truth), baseline=int((old == truth).sum()),
                         predicted=int((torch.where(use, new, old) == truth).sum()), changed=int(use.sum()))
        if model.endpoints:
            _, _, _, heat, _ = model(data)
            point = data["stem_target"] + heat.new_tensor((24, 36))
            eligible = ((point >= 0) & (point <= heat.new_tensor((48, 72)))).all(1)
            width = heat.shape[2]
            index = heat.flatten(1).argmax(1)
            xy = torch.stack((index % width, index // width), 1)*2
            distance = torch.linalg.vector_norm(xy[eligible] - point[eligible], dim=1)
            endpoints.update(labeled=len(distance), within_5px=int((distance <= 5).sum()))
    threshold, result = max(trials.items(), key=lambda item: (item[1]["predicted"], item[0]))
    return dict(threshold=threshold, **result, stem_endpoint=dict(endpoints))


def loss_for(model, data):
    typ, dots, gate, heat, presence = model(data)
    known = (data["duration_target"][:, :2] >= 0).all(1)
    truth = data["duration_target"][known]
    old = data["duration_original"][known]
    loss = typ.sum()*0
    if known.any():
        different = (old[:, :2] != truth[:, :2]).any(1).float()
        loss += (F.cross_entropy(typ[known], truth[:, 0], reduction="none")*(1+different)).mean()
        loss += .6*F.cross_entropy(dots[known], truth[:, 1])
        loss += .25*F.binary_cross_entropy_with_logits(gate[known], different)
    if model.endpoints:
        point = data["stem_target"] + heat.new_tensor((24, 36))
        present = torch.isfinite(point).all(1)
        inside = present & ((point >= 0) & (point <= heat.new_tensor((48, 72)))).all(1)
        # A missing target can be a chord note sharing a stem, so supervise presence only on known stems or rests.
        labeled = present | (known & (data["original"] < 0))
        if labeled.any():
            loss += .1*F.binary_cross_entropy_with_logits(presence[labeled], present[labeled].float())
        if inside.any():
            x, y = (point[inside]/2).round().long().unbind(1)
            loss += .25*F.cross_entropy(heat[inside].flatten(1), y*heat.shape[2]+x)
    return loss


def train(endpoints, steps):
    training, development = source("train"), source("validation")
    torch.manual_seed(77141)
    rng = np.random.default_rng(77141)
    model = StemDurationHead(endpoints).cuda()
    lengths = torch.tensor([DURATION_IDS[event_duration(row)] for row in DURATION_ROWS], device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0001)
    name = "endpoints" if endpoints else "pooled"
    history = []
    best = -1
    print("source staves", len(training), len(development), flush=True)
    for step in range(1, steps+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for i in rng.integers(len(training), size=6):
            (loss_for(model, tensor(training[i]))/6).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        schedule.step()
        if step % 200 and step != steps:
            continue
        result = dict(step=step, **validate(model.eval(), development, lengths))
        history.append(result)
        save(DEST / f"{name}_training.json", history)
        print(result, flush=True)
        if result["predicted"] > best:
            best = result["predicted"]
            temporary = DEST / f"{name}.tmp"
            torch.save(dict(weights=model.state_dict(), endpoints=endpoints, **result), temporary)
            temporary.replace(DEST / f"{name}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["extract", "train"])
    parser.add_argument("--variant", choices=["endpoints", "pooled"], default="endpoints")
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    if args.command == "extract":
        extract()
    else:
        train(args.variant == "endpoints", args.steps)
