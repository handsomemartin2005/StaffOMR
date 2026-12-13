"""Train a source-only pitch selector while preserving complete-B1 duration."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from train_staff_query_full_b1_selector import (DEST, collect_pages, event_features,
                                                reader_pair, source_names)


def pitch_key(event, duration):
    from train_staff_query_full_b1_selector import pitch_value
    return pitch_value(event["pitch"]), duration


def rows_from_pages(rows):
    result = []
    for row in rows:
        # ``collect_pages`` stores the complete event keys. Its feature vector
        # already exposes both pitch candidates, while duration is retained
        # from the complete B1 event in this selector.
        if row["full"][0] == row["direction3"][0]:
            continue
        full_pitch, full_duration = row["full"]
        direction_pitch, _ = row["direction3"]
        direction = (direction_pitch, full_duration)
        result.append(dict(features=row["features"], full=row["full"], direction3=direction,
                           truth=row["truth"], page=row["page"], domain=row["domain"]))
    return result


def fit(rows):
    informative = [row for row in rows
                   if row["full"] != row["truth"] or row["direction3"] != row["truth"]]
    X = np.stack([row["features"] for row in informative])
    y = np.asarray([int(row["direction3"] == row["truth"] and row["full"] != row["truth"])
                    for row in informative])
    scaler = StandardScaler().fit(X)
    classifier = LogisticRegression(C=.1, class_weight="balanced", solver="liblinear",
                                    max_iter=500, random_state=77141)
    classifier.fit(scaler.transform(X), y)
    return scaler, classifier, dict(examples=len(y), direction3_helpful=int(y.sum()),
                                    full_helpful=int((y == 0).sum()))


def score(rows, scaler, classifier, cutoff):
    X = np.stack([row["features"] for row in rows])
    use = classifier.predict_proba(scaler.transform(X))[:, 1] >= cutoff
    values = [row["direction3"] if take else row["full"]
              for row, take in zip(rows, use, strict=True)]
    return dict(total=len(rows), full_correct=int(sum(row["full"] == row["truth"] for row in rows)),
                direction3_correct=int(sum(row["direction3"] == row["truth"] for row in rows)),
                selected_correct=int(sum(value == row["truth"] for value, row in zip(values, rows, strict=True))),
                accepted=int(use.sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-limit", type=int, default=240)
    parser.add_argument("--cutoff", type=float, default=.5)
    parser.add_argument("--output", type=Path, default=DEST / "pitch_selector_report.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    full_reader, direction_reader = reader_pair()
    train_rows, validation_rows = [], []
    for domain in ("print", "hand"):
        names = source_names(domain, "train")
        if domain == "print":
            names = names[:args.train_limit]
        train_rows.extend(rows_from_pages(collect_pages(names, domain, "train", full_reader, direction_reader)))
        validation_rows.extend(rows_from_pages(collect_pages(
            source_names(domain, "validation"), domain, "validation", full_reader, direction_reader)))
    scaler, classifier, fit_info = fit(train_rows)
    validation = score(validation_rows, scaler, classifier, args.cutoff)
    report = dict(fit=fit_info, validation=validation, cutoff=args.cutoff,
                  train_rows=len(train_rows), validation_rows=len(validation_rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(args.output.with_suffix(".npz"), mean=scaler.mean_, scale=scaler.scale_,
                        weights=classifier.coef_[0], bias=classifier.intercept_,
                        cutoff=np.asarray([args.cutoff]))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
