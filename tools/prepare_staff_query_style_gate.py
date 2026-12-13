"""Compute frozen DINO header-style distances for the GrandStaff selector gate."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from staff_query_data import ROOT, OUT, strips
from staff_query_model import Headers
from staff_ten_per_dataset import panel
from prepare_staff_query_grandstaff import DEST as GRANDSTAFF


def style(encoder, path):
    sections = strips(path, True, False, with_warp=True)
    if not sections:
        return np.zeros(384, dtype=np.float32)
    _, value = encoder.encode([item[0] for item in sections])
    value = value.mean(0)
    return (value / value.norm().clamp_min(1e-8)).cpu().numpy().astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-limit", type=int, default=240)
    parser.add_argument("--output", type=Path,
                        default=OUT / "b1_refiner" / "full_b1_selector_v11" / "style_gate.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    encoder = Headers()
    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    train = [(f"train:{int(row['index'])}", GRANDSTAFF / "train" / f"{int(row['index']):04}.png")
             for row in metadata if row["stage"] == "train"][:args.train_limit]
    validation = [(f"validation:{int(row['index'])}", GRANDSTAFF / "validation" / f"{int(row['index']):04}.png")
                  for row in metadata if row["stage"] == "validation"]
    source = train + validation
    source_styles = np.stack([style(encoder, path) for _, path in source])
    train_count = len(train)
    source_distance = 1 - source_styles @ source_styles[:train_count].T
    source_rows = [dict(label=label, stage="train" if i < train_count else "validation",
                        nearest_distance=float(values.min()), nearest_source=int(values.argmin()))
                   for i, ((label, _), values) in enumerate(zip(source, source_distance, strict=True))]
    fixed = []
    for page in panel():
        for index, item in enumerate(page["items"]):
            fixed.append(dict(dataset=page["dataset"], page=page["page"], item=index,
                              image=item["image"], style=style(encoder, ROOT / item["image"])))
    fixed_matrix = np.stack([row["style"] for row in fixed])
    distance = 1 - fixed_matrix @ source_styles.T
    for row, values in zip(fixed, distance, strict=True):
        row["nearest_distance"] = float(values.min())
        row["nearest_source"] = int(values.argmin())
        row.pop("style", None)
    result = dict(train_limit=args.train_limit, source_count=len(source), fixed=fixed,
                  source=source_rows, source_labels=[label for label, _ in source])
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.save(args.output.with_name("source_styles.npy"), source_styles)
    print(json.dumps(dict(source_count=len(source), fixed_count=len(fixed),
                         nearest_min=float(distance.min()), nearest_max=float(distance.max()),
                         nearest_median=float(np.median(distance.min(1)))), indent=2), flush=True)


if __name__ == "__main__":
    main()
