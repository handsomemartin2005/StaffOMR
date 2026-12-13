"""Train a full-B1 versus direction-three selector on held-out-work GrandStaff."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF
from staff_query_b1_refiner import event_duration, midi
from staff_query_model import attrs_to_event
from train_staff_query_full_b1_selector import (DEST, event_features, reader_pair,
                                                output_map, pitch_value, duration_value)
from staff_query_b1 import H1_BASES
from staff_query_data import OUT, save


def labels_for(path, metadata):
    row = next(item for item in metadata if item["stage"] == path[0] and item["index"] == path[1])
    with np.load(GRANDSTAFF / path[0] / f"{path[1]:04}.npz") as archive:
        result = []
        for staff in range(row.get("staves", 2)):
            labels = archive[f"y{staff}"]
            truth = []
            for label in labels:
                if int(label[7]) not in H1_BASES:
                    continue
                attrs = [int(label[2]), int(label[3]), int(label[4]), int(label[5]),
                         int(label[6]), H1_BASES.index(int(label[7])), int(label[9])]
                pitch, duration = attrs_to_event(attrs, float(label[1]))
                truth.append((float(label[0]), float(label[1]),
                              (midi(pitch), duration)))
            result.append(truth)
    return result


def match_events(events, labels):
    output = output_map(events)
    rows = []
    for staff_index, staff_labels in enumerate(labels, 1):
        candidates = [event for event in events if int(event["staff"]) == staff_index]
        if not candidates or not staff_labels:
            continue
        distance = np.asarray([
            [np.hypot((event["x"] - x) / 9, (event["y"] - y) / 5)
             for x, y, _ in staff_labels]
            for event in candidates])
        valid = distance <= 1
        left, right = linear_sum_assignment(np.where(valid, distance, 1000))
        for i, j in zip(left[valid[left, right]], right[valid[left, right]], strict=True):
            event = candidates[int(i)]
            rows.append((event, staff_labels[int(j)][2]))
    return rows


def collect(metadata, stage, full_reader, direction_reader):
    rows = []
    entries = [item for item in metadata if item["stage"] == stage]
    for index, item in enumerate(entries):
        path = (stage, int(item["index"]))
        image = GRANDSTAFF / stage / f"{int(item['index']):04}.png"
        labels = labels_for(path, metadata)
        full = full_reader.predict(image)
        direction = direction_reader.predict(image)
        fm, dm = output_map(full), output_map(direction)
        for f, truth in match_events(full, labels):
            key = (int(f["staff"]), int(f["x"]) // 4, int(f["y"]) // 4)
            d = dm.get(key)
            if d is None or event_key(f) == event_key(d):
                continue
            rows.append(dict(features=event_features(f, d), full=event_key(f),
                             direction3=event_key(d), truth=truth, page=item["index"]))
        if (index + 1) % 25 == 0 or index + 1 == len(entries):
            print("collected", stage, index + 1, "/", len(entries), flush=True)
    return rows


def event_key(event):
    return pitch_value(event["pitch"]), duration_value(event["duration"])


def fit(rows):
    X = np.stack([row["features"] for row in rows])
    y = np.asarray([int(row["direction3"] == row["truth"] and row["full"] != row["truth"])
                    for row in rows])
    scaler = StandardScaler().fit(X)
    classifier = LogisticRegression(C=.1, class_weight="balanced", solver="liblinear",
                                    max_iter=500, random_state=77141)
    classifier.fit(scaler.transform(X), y)
    return scaler, classifier, dict(examples=len(y), helpful=int(y.sum()), harmful=int((y == 0).sum()))


def score(rows, scaler, classifier, cutoff):
    X = np.stack([row["features"] for row in rows])
    use = classifier.predict_proba(scaler.transform(X))[:, 1] >= cutoff
    selected = [row["direction3"] if take else row["full"]
                for row, take in zip(rows, use, strict=True)]
    return dict(total=len(rows), full_correct=int(sum(row["full"] == row["truth"] for row in rows)),
                direction3_correct=int(sum(row["direction3"] == row["truth"] for row in rows)),
                selected_correct=int(sum(value == row["truth"] for value, row in zip(selected, rows, strict=True))),
                accepted=int(use.sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", type=float, default=.5)
    parser.add_argument("--direction", type=Path,
                        default=OUT / "b1_refiner" / "joint_event_v6" / "best.pt")
    parser.add_argument("--output", type=Path, default=DEST / "grandstaff_selector_report.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    full_reader, direction_reader = reader_pair(args.direction.resolve())
    train = collect(metadata, "train", full_reader, direction_reader)
    validation = collect(metadata, "validation", full_reader, direction_reader)
    scaler, classifier, fit_info = fit(train)
    validation_score = score(validation, scaler, classifier, args.cutoff)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(fit=fit_info, validation=validation_score, cutoff=args.cutoff,
                  rendered_sha256=hashlib.sha256((GRANDSTAFF / "rendered.json").read_bytes()).hexdigest(),
                  frozen_manifest_sha256=json.loads(
                      (GRANDSTAFF / "manifest.json").read_bytes())["frozen_manifest_sha256"])
    report["train_pages"] = len({row["page"] for row in train})
    report["validation_pages"] = len({row["page"] for row in validation})
    args.output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    np.savez_compressed(args.output.with_suffix(".npz"), mean=scaler.mean_, scale=scaler.scale_,
                        weights=classifier.coef_[0], bias=classifier.intercept_,
                        cutoff=np.asarray([args.cutoff]))
    print(json.dumps(report, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
