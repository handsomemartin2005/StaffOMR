"""Calibrate style and event gates on held-out GrandStaff validation only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF
from train_staff_query_grandstaff_selector import collect, event_key, reader_pair


ROOT = Path("outputs/staff_query_ten")
SELECTOR = ROOT / "b1_refiner" / "full_b1_selector_v11" / "grandstaff_selector_report.npz"
STYLE = ROOT / "b1_refiner" / "full_b1_selector_v11" / "style_gate.json"
DEFAULT_OUTPUT = ROOT / "b1_refiner" / "full_b1_selector_v11" / "style_selector_calibration.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    state = np.load(SELECTOR)
    mean, scale = state["mean"], np.maximum(state["scale"], 1e-6)
    weights = state["weights"]
    bias = float(np.asarray(state["bias"]).reshape(-1)[0])
    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    full, direction = reader_pair()
    rows = collect(metadata, "validation", full, direction)
    style_rows = json.loads(STYLE.read_bytes())["source"]
    distances = {int(row["label"].split(":")[-1].split(".")[0]): row["nearest_distance"]
                 for row in style_rows if row["stage"] == "validation"}
    # The rendered metadata index is the page identity used by collect().
    page_distance = {int(row["label"].split(":")[-1].split(".")[0]): row["nearest_distance"]
                     for row in style_rows if row["stage"] == "validation"}
    X = np.stack([row["features"] for row in rows])
    probability = 1 / (1 + np.exp(-(((X - mean) / scale @ weights) + bias)))
    page_ids = np.asarray([int(row["page"]) for row in rows])
    sweep = []
    for style_threshold in (.02, .025, .03, .035, .04, .045, .05, .06, .08, .1):
        for selector_cutoff in (.35, .4, .45, .5, .55, .6, .65):
            active = np.asarray([page_distance.get(int(page), 1.) <= style_threshold
                                 for page in page_ids])
            choose = active & (probability >= selector_cutoff)
            selected = [row["direction3"] if take else row["full"]
                        for row, take in zip(rows, choose, strict=True)]
            truth = [row["truth"] for row in rows]
            full_correct = int(sum(row["full"] == row["truth"] for row in rows))
            direction_correct = int(sum(row["direction3"] == row["truth"] for row in rows))
            selected_correct = int(sum(value == target for value, target in zip(selected, truth, strict=True)))
            sweep.append(dict(style_threshold=style_threshold, selector_cutoff=selector_cutoff,
                              full_correct=full_correct, direction3_correct=direction_correct,
                              selected_correct=selected_correct, accepted=int(choose.sum()),
                              active_pages=int(len(set(page_ids[active])))))
    best = max(sweep, key=lambda row: (row["selected_correct"], -row["accepted"],
                                       -row["style_threshold"], -row["selector_cutoff"]))
    result = dict(validation_rows=len(rows), best=best, sweep=sweep)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
