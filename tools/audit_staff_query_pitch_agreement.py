"""Audit cross-expert pitch complementarity by held-out work."""

import json
from collections import Counter, defaultdict

import numpy as np
import torch

from prepare_staff_query_grandstaff import work
from prepare_staff_query_multiwork_rhythm import DEST as MULTIWORK
from staff_query_b1_refiner import REFINER_DIR
from staff_query_native_pitch import B1NativePitch
from train_staff_query_native_rhythm import load


@torch.inference_mode()
def main():
    hashes = ("7f96e4c77233cd2b8de78bc1d779d2ddfeed903a9103723f7610d89452061f7a",
              "c97794e6342880f74357aab5baea8f8d26278f4182ecd106538cee80b24e6586")
    roots = [REFINER_DIR / "native_pitch" / value for value in hashes]
    models = [B1NativePitch(root / "best.pt", expert_sha256=digest)
              for root, digest in zip(roots, hashes, strict=True)]
    source = json.loads((MULTIWORK / "source_4800.json").read_bytes())
    identities = {row["cache"]: row["identity"] for row in source["rows"]
                  if row["stage"] == "validation"}
    result = defaultdict(Counter)
    margins = defaultdict(list)
    for cache, identity in identities.items():
        datasets = [load(root / "validation" / cache) for root in roots]
        for staff in sorted(set(datasets[0]) & set(datasets[1])):
            arrays = [dataset[staff] for dataset in datasets]
            predictions = []
            for model, row in zip(models, arrays, strict=True):
                data = {name: torch.as_tensor(value, device="cuda") for name, value in row.items()}
                predictions.append(model.predict_detailed(data))
            indexes = [{tuple(map(int, xy)): i for i, xy in enumerate(row["xy"])} for row in arrays]
            for point in set(indexes[0]) & set(indexes[1]):
                i, j = indexes[0][point], indexes[1][point]
                target = int(arrays[0]["target"][i])
                if target < 0 or target != int(arrays[1]["target"][j]):
                    continue
                a, b = predictions
                pa, pb = int(a[0][i]), int(b[0][j])
                sample = result[work(identity)]
                sample["matched"] += 1
                sample["primary_correct"] += pa == target
                sample["secondary_correct"] += pb == target
                if pa != pb:
                    sample["disagreements"] += 1
                    sample["primary_correct_disagree"] += pa == target
                    sample["secondary_correct_disagree"] += pb == target
                    margins[work(identity)].append((float(b[1][j]-a[1][i]), int(pa == target), int(pb == target)))
    policies = {}
    for stage, works in json.loads((REFINER_DIR / "pitch_agreement/training.json").read_bytes())["work_split"].items():
        policies[stage] = {}
        for threshold in (-1., -.5, 0., .1, .25, .5, 1.01):
            baseline = selected = switches = correct = 0
            for name in works:
                for margin, primary, secondary in margins[name]:
                    baseline += primary
                    take = margin >= threshold
                    selected += secondary if take else primary
                    switches += take
                    correct += secondary if take else primary
            policies[stage][str(threshold)] = dict(primary_correct=baseline,
                                                    selected_correct=selected, switches=switches)
    report = dict(works={name: dict(counts) for name, counts in result.items()}, support_margin_policies=policies)
    output = REFINER_DIR / "pitch_agreement" / "work_audit.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
