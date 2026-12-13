"""Train a direction-three selector on the source OLiMPiC print split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from staff_query_data import OUT
from train_staff_query_full_b1_selector import (CACHE, collect_pages, fit, reader_pair,
                                                score, source_names)


DEST = OUT / "b1_refiner" / "olimpic_selector_v12"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEST / "selector_report.json")
    parser.add_argument("--cutoff", type=float, default=.5)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    full, direction = reader_pair()
    train_names = source_names("print", "train")
    validation_names = source_names("print", "validation")
    train_rows = collect_pages(train_names, "print", "train", full, direction)
    validation_rows = collect_pages(validation_names, "print", "validation", full, direction)
    scaler, classifier, fit_info = fit(train_rows)
    validation = score(validation_rows, scaler, classifier, args.cutoff)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(fit=fit_info, validation=validation, train_rows=len(train_rows),
                  validation_rows=len(validation_rows), cutoff=args.cutoff,
                  selector_source="OLiMPiC source train split",
                  manifest_sha256=hashlib.sha256(
                      (OUT.parent / "ten_per_dataset" / "manifest.json").read_bytes()).hexdigest())
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(args.output.with_suffix(".npz"), mean=scaler.mean_, scale=scaler.scale_,
                        weights=classifier.coef_[0], bias=classifier.intercept_,
                        cutoff=np.asarray([args.cutoff]))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
