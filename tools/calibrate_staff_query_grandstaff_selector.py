"""Select the event-selector cutoff using held-out GrandStaff validation only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_staff_query_grandstaff_selector import collect, fit
from train_staff_query_full_b1_selector import reader_pair
from prepare_staff_query_grandstaff import DEST as GRANDSTAFF


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", type=Path,
                        default=Path("outputs/staff_query_ten/b1_refiner/joint_event_v6/best.pt"))
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/staff_query_ten/b1_refiner/full_b1_selector_v11/grandstaff_selector_cutoff.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    full, direction = reader_pair(args.direction.resolve())
    train = collect(metadata, "train", full, direction)
    validation = collect(metadata, "validation", full, direction)
    scaler, classifier, fit_info = fit(train)
    X = np.stack([row["features"] for row in validation])
    probability = classifier.predict_proba(scaler.transform(X))[:, 1]
    sweep = []
    for cutoff in (0.05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9):
        use = probability >= cutoff
        selected = [row["direction3"] if take else row["full"]
                    for row, take in zip(validation, use, strict=True)]
        correct = int(sum(value == row["truth"] for value, row in zip(selected, validation, strict=True)))
        sweep.append(dict(cutoff=cutoff, correct=correct, accepted=int(use.sum())))
    best = max(sweep, key=lambda row: (row["correct"], -row["accepted"], -row["cutoff"]))
    result = dict(fit=fit_info, validation_total=len(validation), best=best, sweep=sweep)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
