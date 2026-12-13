"""Sweep the OLiMPiC selector cutoff on its held-out source validation split."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_staff_query_full_b1_selector import collect_pages, reader_pair, source_names
from train_staff_query_olimpic_selector import DEST


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selector", type=Path, default=DEST / "selector_report.npz")
    parser.add_argument("--output", type=Path, default=DEST / "cutoff_calibration.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    full, direction = reader_pair()
    rows = collect_pages(source_names("print", "validation"), "print", "validation", full, direction)
    state = np.load(args.selector)
    mean = state["mean"]
    scale = np.maximum(state["scale"], 1e-6)
    weights = state["weights"]
    bias = float(np.asarray(state["bias"]).reshape(-1)[0])
    features = np.stack([row["features"] for row in rows])
    probability = 1 / (1 + np.exp(-(((features - mean) / scale @ weights) + bias)))
    sweep = []
    for cutoff in (.05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9):
        use = probability >= cutoff
        selected = [row["direction3"] if take else row["full"]
                    for row, take in zip(rows, use, strict=True)]
        correct = int(sum(value == row["truth"] for value, row in zip(selected, rows, strict=True)))
        sweep.append(dict(cutoff=cutoff, correct=correct, accepted=int(use.sum())))
    best = max(sweep, key=lambda row: (row["correct"], -row["accepted"], -row["cutoff"]))
    result = dict(total=len(rows), best=best, sweep=sweep)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
