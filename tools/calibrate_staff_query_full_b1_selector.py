"""Calibrate the full-B1 selector cutoff on source-validation pages only."""
import argparse
import json
from pathlib import Path

import numpy as np

from train_staff_query_full_b1_selector import (CACHE, DEST, collect_pages, reader_pair,
                                                score, source_names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selector", type=Path, default=DEST / "selector.npz")
    parser.add_argument("--output", type=Path, default=DEST / "cutoff_calibration.json")
    args = parser.parse_args()
    state = np.load(args.selector)
    mean = state["mean"]
    scale = np.maximum(state["scale"], 1e-6)
    weights = state["weights"]
    bias = float(np.asarray(state["bias"]).reshape(-1)[0])
    # Collect only validation pages. These pages are disjoint from the selector fit.
    full_reader, direction_reader = reader_pair()
    rows = []
    for domain in ("print", "hand"):
        rows.extend(collect_pages(source_names(domain, "validation"), domain, "validation",
                                   full_reader, direction_reader))
    X = np.stack([row["features"] for row in rows])
    scores = 1 / (1 + np.exp(-(((X - mean) / scale @ weights) + bias)))
    results = []
    for cutoff in (-2., -1., -.5, 0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.):
        use = scores >= cutoff
        prediction = [row["direction3"] if chosen else row["full"]
                      for row, chosen in zip(rows, use, strict=True)]
        correct = int(sum(value == row["truth"] for value, row in zip(prediction, rows, strict=True)))
        results.append(dict(cutoff=cutoff, correct=correct, accepted=int(use.sum())))
    best = max(results, key=lambda row: (row["correct"], -row["accepted"]))
    report = dict(validation_total=len(rows), best=best, sweep=results)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
