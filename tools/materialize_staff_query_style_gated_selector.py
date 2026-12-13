"""Materialize the source-calibrated style-gated direction-three predictions."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate_staff_query_b1 import event_token, measure, reference
from evaluate_staff_query_b1_refiner import manuscript_gold
from staff_query_data import OUT
from staff_ten_per_dataset import panel


ROOT = OUT / "b1_refiner"
FULL = ROOT / "runtime_replay" / "predictions"
DIRECTION = ROOT / "runtime_replay" / "predictions"
STYLE = ROOT / "full_b1_selector_v11" / "style_gate.json"
SELECTOR = ROOT / "full_b1_selector_v11" / "grandstaff_selector_report.npz"
DEST = ROOT / "full_b1_selector_v11" / "style_gated_predictions"
THRESHOLD = .04


def pitch_value(value):
    if value == "R":
        return -1
    note, octave = value.split("@")
    naturals = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
    return 12 * (int(octave) + 1) + naturals[note[0]] + int(note[1:])


def duration_value(value):
    from fractions import Fraction
    return Fraction(value)


def features(full, direction):
    f_pitch, f_duration = pitch_value(full["pitch"]), duration_value(full["duration"])
    d_pitch, d_duration = pitch_value(direction["pitch"]), duration_value(direction["duration"])
    return np.asarray([
        float(full["confidence"]), float(direction["confidence"]),
        float(f_pitch == d_pitch), float(f_duration == d_duration),
        np.clip(f_pitch, -1, 127) / 64, np.clip(d_pitch, -1, 127) / 64,
        float(f_duration == 0), float(d_duration == 0),
        np.log2(float(f_duration)) if f_duration > 0 else -8.,
        np.log2(float(d_duration)) if d_duration > 0 else -8.,
        float(full["attributes"][4]) / 4, float(direction["attributes"][4]) / 4,
        (float(full["y"]) - 64) / 32, (float(direction["y"]) - 64) / 32,
        float(full["attributes"][0]), float(direction["attributes"][0]),
    ], dtype=np.float32)


def output_map(events):
    return {(int(event["staff"]), int(event["x"]) // 4, int(event["y"]) // 4): event
            for event in events}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--panel-dir", type=Path, default=ROOT / "runtime_replay")
    args = parser.parse_args()
    full_root = args.panel_dir / "predictions"
    direction_root = args.panel_dir / "predictions"
    style_rows = json.loads(STYLE.read_bytes())["fixed"]
    state = np.load(SELECTOR)
    mean, scale = state["mean"], np.maximum(state["scale"], 1e-6)
    weights = state["weights"]
    bias = float(np.asarray(state["bias"]).reshape(-1)[0])
    manuscript = manuscript_gold()
    totals = {}
    args.output.mkdir(parents=True, exist_ok=True)
    for page in panel():
        dataset, page_name = page["dataset"], page["page"]
        for index, item in enumerate(page["items"]):
            style_row = next(row for row in style_rows
                             if row["dataset"] == dataset and row["page"] == page_name and row["item"] == index)
            full_path = full_root / dataset / page_name / f"{index:02}.json"
            direction_path = direction_root / dataset / page_name / f"{index:02}.json"
            full = json.loads(full_path.read_bytes())["grandstaff_staff_context_jitter_state_native_spans_pitch"]
            djson = json.loads(direction_path.read_bytes())
            direction = djson[next(key for key in djson if key.startswith("grandstaff_staff_context_gs_joint_event"))]
            dm = output_map(direction)
            use_selector = style_row["nearest_distance"] <= args.threshold
            merged = []
            selected = 0
            for event in full:
                alt = dm.get((int(event["staff"]), int(event["x"]) // 4, int(event["y"]) // 4))
                if alt is None or not use_selector or event_token(event["pitch"], event["duration"]) == event_token(alt["pitch"], alt["duration"]):
                    merged.append(event)
                    continue
                score = 1 / (1 + np.exp(-(((features(event, alt) - mean) / scale @ weights) + bias)))
                if score >= .5:
                    merged.append(alt)
                    selected += 1
                else:
                    merged.append(event)
            saved = dict(item=item, method="full_b1_style_gated", events=merged,
                         style_distance=style_row["nearest_distance"],
                         gate_active=use_selector, selected_direction3=selected)
            target = args.output / "predictions" / dataset / page_name / f"{index:02}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            gold = manuscript[page_name] if dataset == "MUSCIMA++" else None
            if gold is None:
                parsed = reference(item)
                if parsed is not None and parsed[0] is not None:
                    gold = Counter()
                    for (pitch, duration), count in parsed[0].items():
                        gold[event_token(pitch, duration)] += count
            totals.setdefault(dataset, Counter()).update(measure(gold, merged))
    report = {dataset: {**counts, **{
        metric + "_f1": 200 * counts[metric] / max(1, counts["gold"] + counts["predicted"])
        for metric in ("joint", "pitch", "duration")}}
              for dataset, counts in totals.items()}
    metadata = dict(method="full_b1_style_gated", threshold=args.threshold,
                    threshold_basis="90th percentile of held-out GrandStaff validation nearest-style distance",
                    manifest_sha256=hashlib.sha256(
                        (OUT.parent / "ten_per_dataset" / "manifest.json").read_bytes()).hexdigest(),
                    selector_sha256=hashlib.sha256(SELECTOR.read_bytes()).hexdigest(),
                    report=report)
    (args.output / "report.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
