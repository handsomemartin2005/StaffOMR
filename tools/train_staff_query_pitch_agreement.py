"""Train a work-disjoint selector for two pitch readers."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from prepare_staff_query_grandstaff import work
from prepare_staff_query_multiwork_rhythm import DEST as MULTIWORK
from staff_query_b1_refiner import REFINER_DIR
from staff_query_native_pitch import B1NativePitch
from staff_query_pitch_agreement import FEATURES, PitchAgreementNet, feature_row
from train_staff_query_native_rhythm import load

PRIMARY = "7f96e4c77233cd2b8de78bc1d779d2ddfeed903a9103723f7610d89452061f7a"
SECONDARY = "c97794e6342880f74357aab5baea8f8d26278f4182ecd106538cee80b24e6586"


@torch.inference_mode()
def paired_validation(hashes):
    source = json.loads((MULTIWORK / "source_4800.json").read_bytes())
    identity = {row["cache"]: row["identity"] for row in source["rows"] if row["stage"] == "validation"}
    works = sorted({work(name) for name in identity.values()})
    rng = random.Random(77141)
    rng.shuffle(works)
    first = len(works) // 2
    second = 3 * len(works) // 4
    split = {"train": set(works[:first]), "calibration": set(works[first:second]),
             "test": set(works[second:])}
    roots = [REFINER_DIR / "native_pitch" / h for h in hashes]
    cache_sets = [set(path.name for path in (root / "validation").glob("*.npz")) for root in roots]
    if cache_sets[0] != cache_sets[1] or not cache_sets[0] <= identity.keys():
        raise ValueError("Pitch caches do not share the fixed native validation scores")
    models = [B1NativePitch(root / "best.pt", expert_sha256=h)
              for root, h in zip(roots, hashes, strict=True)]
    data = {stage: [] for stage in split}
    totals = {stage: {"works": len(group), "pairs": 0, "primary_correct": 0,
                      "secondary_correct": 0, "secondary_only": 0} for stage, group in split.items()}
    for cache, excerpt in sorted(identity.items()):
        work_id = work(excerpt)
        paths = [root / "validation" / cache for root in roots]
        if not all(path.is_file() for path in paths):
            continue
        stages = [load(path) for path in paths]
        for staff_id in sorted(set(stages[0]) & set(stages[1])):
            arrays = [stage[staff_id] for stage in stages]
            outputs = []
            for model, row in zip(models, arrays, strict=True):
                tensors = {key: torch.as_tensor(value, device="cuda") for key, value in row.items()}
                outputs.append(model.predict_detailed(tensors))
            indexes = [{tuple(map(int, xy)): i for i, xy in enumerate(row["xy"])} for row in arrays]
            stage = next((name for name, group in split.items() if work_id in group), None)
            if stage is None:
                raise ValueError(f"Validation work is unassigned: {work_id}")
            a, b = outputs
            for point in sorted(set(indexes[0]) & set(indexes[1])):
                i, j = indexes[0][point], indexes[1][point]
                target_a, target_b = int(arrays[0]["target"][i]), int(arrays[1]["target"][j])
                if target_a < 0 or target_a != target_b:
                    continue
                pa, pb = int(a[0][i]), int(b[0][j])
                if pa == pb:
                    continue
                def event(row, result, index, pitch):
                    return dict(pitch=pitch, pitch_base=int(row["original"][index]),
                                pitch_support=float(result[1][index]), pitch_selected=bool(result[2][index]),
                                native_pitch_confidence=float(result[3][index]),
                                native_pitch_candidate=int(result[4][index]),
                                confidence=float(row["confidence"][index]), y=point[1]*4,
                                attributes=[0,0,0,0,2,int(row["clef"][index].argmax()),0])
                features = feature_row(event(arrays[0], a, i, pa), event(arrays[1], b, j, pb))
                data[stage].append((features, int(pb == target_a), int(pa == target_a)))
                totals[stage]["pairs"] += 1
                totals[stage]["primary_correct"] += int(pa == target_a)
                totals[stage]["secondary_correct"] += int(pb == target_a)
                totals[stage]["secondary_only"] += int(pa != target_a and pb == target_a)
    return data, totals, split, roots


def metrics(probability, labels, primary, threshold):
    use = probability >= threshold
    selected = np.where(use, labels, primary)
    return dict(cases=int(len(labels)), primary_correct=int(primary.sum()),
                secondary_correct=int(labels.sum()), selected_correct=int(selected.sum()),
                switches=int(use.sum()), switch_precision=float(labels[use].mean()) if use.any() else None)


def train(destination, epochs):
    data, totals, split, roots = paired_validation((PRIMARY, SECONDARY))
    train_rows = data["train"]
    calibration_rows = data["calibration"]
    test_rows = data["test"]
    if not all((train_rows, calibration_rows, test_rows)):
        raise ValueError("The work-disjoint pitch selector split is empty")
    mean = np.stack([row[0] for row in train_rows]).mean(0)
    scale = np.stack([row[0] for row in train_rows]).std(0).clip(1e-4)
    x = torch.from_numpy((np.stack([row[0] for row in train_rows])-mean)/scale)
    y = torch.tensor([row[1] for row in train_rows], dtype=torch.float32)
    model = PitchAgreementNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    for _ in range(epochs):
        for indexes in torch.randperm(len(x)).split(256):
            loss = F.binary_cross_entropy_with_logits(model(x[indexes]), y[indexes])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    def score(rows):
        features = torch.from_numpy((np.stack([row[0] for row in rows])-mean)/scale)
        with torch.inference_mode():
            return model(features).sigmoid().numpy()
    calibration_prob = score(calibration_rows)
    test_prob = score(test_rows)
    calibration_labels = np.asarray([row[1] for row in calibration_rows])
    calibration_primary = np.asarray([row[2] for row in calibration_rows])
    test_labels = np.asarray([row[1] for row in test_rows])
    test_primary = np.asarray([row[2] for row in test_rows])
    grid = (0.,.35,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.975,.99,1.01)
    threshold = max(grid, key=lambda cut: (metrics(calibration_prob, calibration_labels,
                                                     calibration_primary, cut)["selected_correct"], -cut))
    margin_grid = (-1., -.5, 0., .1, .25, .5, 1.01)
    margin_calibration = np.asarray([row[0][1]-row[0][0] for row in calibration_rows])
    margin_test = np.asarray([row[0][1]-row[0][0] for row in test_rows])
    margin_threshold = max(margin_grid, key=lambda cut: (metrics(margin_calibration, calibration_labels,
                                                                 calibration_primary, cut)["selected_correct"], -cut))
    pitch_paths = [root / "best.pt" for root in roots]
    result = dict(pitch_sha256=[hashlib.sha256(path.read_bytes()).hexdigest() for path in pitch_paths],
                  event_expert_sha256=[PRIMARY, SECONDARY], work_split={key: sorted(value) for key,value in split.items()},
                  source_summary=totals, training_pairs=len(train_rows), epochs=epochs, threshold=threshold,
                  calibration=metrics(calibration_prob, calibration_labels, calibration_primary, threshold),
                  test=metrics(test_prob, test_labels, test_primary, threshold),
                  support_margin_threshold=margin_threshold,
                  support_margin_calibration=metrics(margin_calibration, calibration_labels,
                                                       calibration_primary, margin_threshold),
                  support_margin_test=metrics(margin_test, test_labels, test_primary, margin_threshold))
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "training.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    checkpoint = dict(result, method="support_margin", threshold=margin_threshold,
                      weights=model.state_dict(), mean=mean.tolist(), scale=scale.tolist())
    torch.save(checkpoint, destination / "best.pt")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=REFINER_DIR / "pitch_agreement")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.destination, args.epochs)
