"""Score the source-trained full-B1 versus direction-three selector."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from evaluate_staff_query_b1 import event_token, measure
from evaluate_staff_query_b1_refiner import manuscript_gold
from staff_query_data import OUT
from staff_ten_per_dataset import panel


ROOT = OUT / "b1_refiner"
BASE = ROOT / "grandstaff_refiner_eval" / "predictions"
DIRECTION = ROOT / "joint_event_v6_panel" / "predictions"
SELECTOR = ROOT / "full_b1_selector_v11" / "selector.npz"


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
    parser.add_argument("--selector", type=Path, default=SELECTOR)
    parser.add_argument("--cutoff", type=float, default=.5)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "full_b1_selector_v11" / "panel_score.json")
    args = parser.parse_args()
    state = np.load(args.selector)
    mean, scale = state["mean"], np.maximum(state["scale"], 1e-6)
    weights, bias = state["weights"], float(np.asarray(state["bias"]).reshape(-1)[0])
    manuscript = manuscript_gold()
    totals = {}
    for page in panel():
        dataset, page_name = page["dataset"], page["page"]
        for index, item in enumerate(page["items"]):
            reference = manuscript[page_name] if dataset == "MUSCIMA++" else None
            full = json.loads((BASE / dataset / page_name / f"{index:02}.json").read_bytes())[
                "grandstaff_staff_context_jitter_state_native_spans_pitch"]
            direction = json.loads((DIRECTION / dataset / page_name / f"{index:02}.json").read_bytes())[
                "grandstaff_staff_context_gs_joint_event_v6"]
            if reference is None:
                from evaluate_staff_query_b1 import reference as reference_reader
                reference = Counter()
                parsed = reference_reader(item)
                if parsed is None or parsed[0] is None:
                    reference = None
                else:
                    for (pitch, duration), count in parsed[0].items():
                        reference[event_token(pitch, duration)] += count
            dm = output_map(direction)
            selected = []
            for event in full:
                key = (int(event["staff"]), int(event["x"]) // 4, int(event["y"]) // 4)
                alternative = dm.get(key)
                if alternative is None or event_token(event["pitch"], event["duration"]) == event_token(
                        alternative["pitch"], alternative["duration"]):
                    selected.append(event)
                    continue
                score = 1 / (1 + np.exp(-((features(event, alternative) - mean) / scale @ weights + bias)))
                selected.append(alternative if score >= args.cutoff else event)
            entry = totals.setdefault(dataset, Counter())
            entry.update(measure(reference, selected))
    report = {dataset: {**counts, **{
        metric + "_f1": 200 * counts[metric] / max(1, counts["gold"] + counts["predicted"])
        for metric in ("joint", "pitch", "duration")}}
              for dataset, counts in totals.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
