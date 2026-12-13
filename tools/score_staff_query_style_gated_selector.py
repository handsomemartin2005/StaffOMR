"""Evaluate a DINO-style-gated GrandStaff selector on the fixed panel."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate_staff_query_b1 import event_token, measure, reference
from evaluate_staff_query_b1_refiner import manuscript_gold
from staff_query_data import OUT
from staff_ten_per_dataset import panel


ROOT = OUT / "b1_refiner"
FULL = ROOT / "grandstaff_refiner_eval" / "predictions"
DIRECTION = ROOT / "joint_event_v6_panel" / "predictions"
STYLE = ROOT / "full_b1_selector_v11" / "style_gate.json"
SELECTOR = ROOT / "full_b1_selector_v11" / "grandstaff_selector_report.npz"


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


def run(threshold, style_rows, mean, scale, weights, bias, cutoff, manuscript,
        direction_root, full_root, full_method, direction_prefix):
    totals = {}
    for page in panel():
        dataset, page_name = page["dataset"], page["page"]
        for index, item in enumerate(page["items"]):
            style_row = next(row for row in style_rows
                             if row["dataset"] == dataset and row["page"] == page_name and row["item"] == index)
            full = json.loads((full_root / dataset / page_name / f"{index:02}.json").read_bytes())[full_method]
            djson = json.loads((direction_root / dataset / page_name / f"{index:02}.json").read_bytes())
            direction = djson[next(key for key in djson if key.startswith(direction_prefix))]
            dm = output_map(direction)
            use_selector = style_row["nearest_distance"] <= threshold
            merged = []
            for event in full:
                alt = dm.get((int(event["staff"]), int(event["x"]) // 4, int(event["y"]) // 4))
                if alt is None or not use_selector or event_token(event["pitch"], event["duration"]) == event_token(alt["pitch"], alt["duration"]):
                    merged.append(event)
                    continue
                score = 1 / (1 + np.exp(-(((features(event, alt) - mean) / scale @ weights) + bias)))
                merged.append(alt if score >= cutoff else event)
            gold = manuscript[page_name] if dataset == "MUSCIMA++" else None
            if gold is None:
                parsed = reference(item)
                if parsed is not None and parsed[0] is not None:
                    gold = Counter()
                    for (pitch, duration), count in parsed[0].items():
                        gold[event_token(pitch, duration)] += count
            totals.setdefault(dataset, Counter()).update(measure(gold, merged))
    return {dataset: {**counts, **{
        metric + "_f1": 200 * counts[metric] / max(1, counts["gold"] + counts["predicted"])
        for metric in ("joint", "pitch", "duration")}}
            for dataset, counts in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--style", type=Path, default=STYLE)
    parser.add_argument("--selector", type=Path, default=SELECTOR)
    parser.add_argument("--direction-panel", type=Path, default=ROOT / "joint_event_v6_panel")
    parser.add_argument("--full-panel", type=Path, default=ROOT / "grandstaff_refiner_eval")
    parser.add_argument("--full-method", default="grandstaff_staff_context_jitter_state_native_spans_pitch")
    parser.add_argument("--direction-prefix", default="grandstaff_staff_context_gs_joint_event")
    parser.add_argument("--output", type=Path, default=ROOT / "full_b1_selector_v11" / "style_gate_scores.json")
    args = parser.parse_args()
    rows = json.loads(args.style.read_bytes())["fixed"]
    direction_root = args.direction_panel / "predictions"
    state = np.load(args.selector)
    mean, scale = state["mean"], np.maximum(state["scale"], 1e-6)
    weights, bias = state["weights"], float(np.asarray(state["bias"]).reshape(-1)[0])
    manuscript = manuscript_gold()
    output = {}
    for threshold in (.03, .04, .0445, .05, .06, .075, .1, .125, .15, .2, .25, .3, .4, .5):
        report = run(threshold, rows, mean, scale, weights, bias, .5, manuscript,
                     direction_root, args.full_panel / "predictions", args.full_method,
                     args.direction_prefix)
        values = [report[d]["joint_f1"] for d in ("GrandStaff-LMX", "FP-GrandStaff", "Polish Scores", "OLiMPiC", "Debussy", "MUSCIMA++")]
        output[str(threshold)] = dict(macro=sum(values) / len(values), datasets=report)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({key: value["macro"] for key, value in output.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
