"""Train staff-relative beam links from aligned native GrandStaff-LMX notes."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from prepare_staff_query_multiwork_rhythm import DEST as MULTIWORK
from staff_query_b1_refiner import REFINER_DIR
from staff_query_beams import LEVELS, beam_inputs, beam_model
from staff_query_data import SPACE, save
from train_staff_query_onset_relations import collect


def note_beams(part):
    labels = {}
    index = 0
    for measure in part.findall("measure"):
        active, previous = {}, {}
        for note in measure.findall("note"):
            index += 1
            voice = note.findtext("voice", "1"), note.findtext("staff", "1")
            groups = [0] * LEVELS
            if note.find("chord") is not None and voice in previous:
                groups = previous[voice].copy()
            for mark in note.findall("beam"):
                level = int(mark.get("number", "1")) - 1
                if not 0 <= level < LEVELS:
                    continue
                key = voice, level
                if mark.text == "begin":
                    active[key] = index
                if mark.text in ("begin", "continue", "end"):
                    groups[level] = active.get(key, 0)
                if mark.text == "end":
                    active.pop(key, None)
            previous[voice] = groups
            if note.find("pitch") is not None:
                labels[index] = groups
    return labels


def examples(sections, rows, targets):
    pixels, labels = [], []
    for staff, (strip, _) in enumerate(sections, 1):
        columns = defaultdict(list)
        for (_, s, event), target in zip(rows, targets, strict=True):
            if s == staff:
                columns[event["x"]].append((event, target))
        events, pairs, values = [], [], []
        for x0, x1 in zip(sorted(columns), sorted(columns)[1:]):
            if x1-x0 > 12*SPACE:
                continue
            for left, a in columns[x0]:
                for right, b in columns[x1]:
                    if a is None or b is None or max(left["typ"], right["typ"]) >= 4:
                        continue
                    pairs.append((len(events), len(events)+1))
                    events.extend((left, right))
                    values.append([bool(i and i == j) for i, j in zip(a, b, strict=True)])
        if pairs:
            pixels.append(beam_inputs(strip, events, np.asarray(pairs)))
            labels.extend(values)
    if not pixels:
        return None, []
    return np.concatenate(pixels), np.asarray(labels, dtype=np.float32)


def train(source, destination, limit, epochs):
    data, excerpts = collect(source, limit, annotations=note_beams, make_examples=examples)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(77141)
    model = beam_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    inputs, labels = (torch.from_numpy(values) for values in data["train"])
    valid, gold = (torch.from_numpy(values) for values in data["validation"])
    threshold_grid = (.25, .35, .45, .5, .55, .65, .75, .85)
    best = -1.
    history = []
    destination.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(inputs)).split(128):
            predicted = model(inputs[indices].to(device).float()/255)
            loss = F.binary_cross_entropy_with_logits(predicted, labels[indices].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            probabilities = torch.cat([model(batch.to(device).float()/255).sigmoid().cpu()
                                       for batch in valid.split(256)])
        actual = gold.bool()
        threshold, stats = [], []
        parent = torch.ones(len(actual), dtype=torch.bool)
        for level in range(LEVELS):
            trials = []
            for cutoff in threshold_grid:
                predicted = (probabilities[:, level] >= cutoff) & parent
                matches = int((predicted & actual[:, level]).sum())
                count, reference = int(predicted.sum()), int(actual[:, level].sum())
                trials.append((2*matches/max(1, count+reference), cutoff, matches, count, reference))
            f1, cutoff, matches, count, reference = max(trials)
            threshold.append(cutoff)
            stats.append(dict(f1=f1, matched=matches, predicted=count, reference=reference))
            parent &= probabilities[:, level] >= cutoff
        score = sum(2*row["matched"] for row in stats) / max(1, sum(row["predicted"]+row["reference"] for row in stats))
        result = dict(epoch=epoch, micro_f1=score, levels=stats, threshold=threshold)
        history.append(result)
        print(result, flush=True)
        if score > best:
            best = score
            temporary = destination / "best.tmp"
            torch.save(dict(**result, weights=model.state_dict()), temporary)
            temporary.replace(destination / "best.pt")
        save(destination / "training.json", dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
             excerpts=excerpts, pairs={stage: len(rows[1]) for stage, rows in data.items()}, history=history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=MULTIWORK / "source_4800.json")
    parser.add_argument("--destination", type=Path, default=REFINER_DIR / "beam_relations")
    parser.add_argument("--train-limit", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    train(args.source, args.destination, args.train_limit, args.epochs)
