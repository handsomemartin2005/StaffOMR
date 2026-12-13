"""Train a binary ratio correction on native events after span decoding."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF
from prepare_staff_query_multiwork_rhythm import DEST as MULTIWORK
from staff_query_b1_refiner import B1TupletDecoder, REFINER_DIR
from staff_query_data import save
from staff_query_accidental_state import barlines
from staff_query_triplet_correction import TripletCorrection, group_additions, group_inputs
from staff_query_tuplets import TRIPLET_RATIOS, TupletGroupFusion
from train_staff_query_b1_refiner import batch
from train_staff_query_native_tuplet_spans import load_native_spans


@torch.inference_mode()
def replay(expert, span, source):
    marks = REFINER_DIR / "tuplet_marks"
    decoder = B1TupletDecoder(marks / "marks.pt", marks / "ratio.pt", marks / "group_ratio.pt",
                              expert_checkpoint=expert, native_span_checkpoint=span)
    staves = load_native_spans(expert, source)
    fields = ("xy", "confidence", "hidden", "original", "event_logits", "rhythm_pixels")
    return {stage: [
        dict(**{key: staff[key] for key in fields},
             duration_original=decoder.corrected_durations({
                 key: torch.as_tensor(staff[key], device="cuda")
                 for key in (*fields, "duration_original", "staff_pixels", "hand")
             }).cpu().numpy(),
             target=staff["ratio"])
        for staff in rows] for stage, rows in staves.items()}


@torch.inference_mode()
def validate(model, rows):
    observations = []
    for start in range(0, len(rows), 8):
        staves = rows[start:start+8]
        data, groups = batch(staves)
        ratio = data["duration_original"][:, 2]
        grace = data["duration_original"][:, 3]
        target = data["target"]
        probabilities = model(data, groups, len(staves)).sigmoid()
        choices = ratio.new_tensor(TRIPLET_RATIOS)
        old, new = torch.isin(ratio, choices), torch.isin(target, choices)
        known = (target == 0) | new
        observations.append(torch.stack((probabilities, ratio, grace, old, new, known), dim=1).cpu())
    probabilities, ratio, grace, old, new, known = torch.cat(observations).T
    thresholds, edits = {}, {}
    for label, confidence, eligible, correct in (
            ("add", probabilities, (ratio == 0) & (grace == 0), new.bool()),
            ("remove", 1 - probabilities, old.bool() & (grace == 0), ~new.bool())):
        candidates = []
        for threshold in (.4, .5, .6, .7, .8, .9, .95, .975, .99, 1.01):
            use = eligible & (confidence >= threshold)
            fixed = int((use & known.bool() & correct).sum())
            wrong = int((use & known.bool() & ~correct).sum())
            unknown = int((use & ~known.bool()).sum())
            candidates.append((fixed - wrong - unknown, threshold, fixed, wrong, unknown))
        gain, threshold, fixed, wrong, unknown = max(candidates)
        thresholds[label] = threshold
        edits[label] = dict(gain=gain, fixed=fixed, wrong=wrong, unknown=unknown)
    return dict(thresholds=thresholds, edits=edits, labeled=int(known.sum()), candidates=len(known),
                gain=sum(result["gain"] for result in edits.values()))


def train(expert, span, source, destination, steps):
    staves = replay(expert, span, source)
    training = staves["train"]
    positive = [row for row in training if np.isin(row["target"], TRIPLET_RATIOS).any()]
    torch.manual_seed(77141)
    rng = np.random.default_rng(77141)
    model = TripletCorrection().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005)
    metadata = dict(expert_sha256=hashlib.sha256(expert.read_bytes()).hexdigest(),
                    span_sha256=hashlib.sha256(span.read_bytes()).hexdigest(),
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    counts = {stage: len(rows) for stage, rows in staves.items()}
    history = []
    best = -1
    destination.mkdir(parents=True, exist_ok=True)
    print("Replay staves", counts, "triplet-positive training staves", len(positive), flush=True)
    for step in range(1, steps + 1):
        model.train()
        selected = [rows[i] for rows in (training, positive) for i in rng.integers(len(rows), size=5)]
        data, groups = batch(selected)
        labels = data["target"]
        triplet = labels.new_tensor(TRIPLET_RATIOS)
        positive_label = torch.isin(labels, triplet)
        known = (labels == 0) | positive_label
        original = torch.isin(data["duration_original"][:, 2], triplet)
        weights = 1 + (original != positive_label).float()
        predictions = model(data, groups, len(selected))
        loss = F.binary_cross_entropy_with_logits(predictions[known], positive_label[known].float(),
                                                  weight=weights[known])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % 100 and step != steps:
            continue
        result = dict(step=step, **validate(model.eval(), staves["validation"]))
        history.append(result)
        print(result, flush=True)
        if result["gain"] > best:
            best = result["gain"]
            temporary = destination / "best.tmp"
            torch.save(dict(**metadata, **result, weights=model.state_dict()), temporary)
            temporary.replace(destination / "best.pt")
        save(destination / "training.json", dict(**metadata, staves=counts, history=history))


@torch.inference_mode()
def collect_groups(expert, span, source):
    marks = REFINER_DIR / "tuplet_marks"
    decoder = B1TupletDecoder(marks / "marks.pt", marks / "ratio.pt", marks / "group_ratio.pt",
                              expert_checkpoint=expert, native_span_checkpoint=span)
    rows = load_native_spans(expert, source)
    samples, development = [], []
    for stage, staves in rows.items():
        for staff in staves:
            data = {key: torch.as_tensor(value, device="cuda") for key, value in staff.items()}
            duration = decoder.corrected_durations(data)
            data["duration_original"] = duration
            cuts = torch.as_tensor(barlines(staff["staff_pixels"]), device="cuda")
            features, masks = group_inputs(decoder.native_spans, data, duration, cuts)
            if not len(features):
                continue
            ratio = data["ratio"]
            positive = torch.isin(ratio, ratio.new_tensor(TRIPLET_RATIOS))
            known = (ratio == 0) | positive
            if stage == "validation":
                development.append(tuple(value.cpu() for value in (features, masks, duration, positive, known)))
                continue
            n = masks.sum(1)
            labeled = (masks & known).sum(1)
            members = data["membership"]
            overlap = (masks.float() @ members.float().T) if len(members) else features.new_zeros((len(n), 1))
            # A proposal must mostly match one annotated group, rather than
            # taking unrelated triplet events from multiple voices.
            target = ((overlap * 5 >= n[:, None] * 4) & (overlap >= 2)).any(1)
            negative = ~(masks & positive).any(1)
            use = (labeled * 5 >= n * 4) & (target | negative)
            samples.append(torch.cat((features[use], target[use, None].float()), 1))
    return torch.cat(samples).clone(), development


def train_groups(expert, span, source, destination, steps):
    training, development = collect_groups(expert, span, source)
    torch.manual_seed(77141)
    model = TupletGroupFusion().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    reports = []
    best = -1
    metadata = dict(expert_sha256=hashlib.sha256(expert.read_bytes()).hexdigest(),
                    span_sha256=hashlib.sha256(span.read_bytes()).hexdigest(),
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    validation_staves=len(development), train_groups=len(training),
                    positive_groups=int(training[:, -1].sum()))
    destination.mkdir(parents=True, exist_ok=True)
    for step in range(1, steps+1):
        values = training[torch.randint(len(training), (1024,), device="cuda")]
        loss = F.binary_cross_entropy_with_logits(model(values[:, :-1]), values[:, -1],
                                                  pos_weight=values.new_tensor(4.))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 150 and step != steps:
            continue
        trials = []
        with torch.inference_mode():
            validation_model = TupletGroupFusion().eval()
            validation_model.load_state_dict(model.state_dict())
            scored = [(validation_model(features).sigmoid(), masks, duration, positive, known)
                      for features, masks, duration, positive, known in development]
            for threshold in (.45, .6, .7, .8, .9, .95, .975, .99, 1.01):
                fixed = wrong = unknown = 0
                for probability, masks, duration, positive, known in scored:
                    use = group_additions(probability, masks, duration, threshold)
                    fixed += int((use & known & positive).sum())
                    wrong += int((use & known & ~positive).sum())
                    unknown += int((use & ~known).sum())
                trials.append((fixed - wrong - unknown, threshold, fixed, wrong, unknown))
        gain, threshold, fixed, wrong, unknown = max(trials)
        result = dict(step=step, gain=gain, fixed=fixed, wrong=wrong, unknown=unknown,
                      thresholds=dict(add=threshold, remove=1.01))
        print(result, flush=True)
        reports.append(result)
        if gain > best:
            best = gain
            temporary = destination / "best.tmp"
            torch.save(dict(**metadata, **result, groups=True, weights=model.state_dict()), temporary)
            temporary.replace(destination / "best.pt")
        save(destination / "training.json", dict(**metadata, history=reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert", type=Path, default=GRANDSTAFF / "staff_context_events_jitter/best.pt")
    parser.add_argument("--span", type=Path, default=REFINER_DIR / "tuplet_marks/native_spans.pt")
    parser.add_argument("--source", type=Path, default=MULTIWORK / "source.json")
    parser.add_argument("--destination", type=Path, default=REFINER_DIR / "triplet_correction")
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--groups", action="store_true", help="Train complete-span additions within a measure")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    fit = train_groups if args.groups else train
    fit(args.expert, args.span, args.source, args.destination, args.steps)
