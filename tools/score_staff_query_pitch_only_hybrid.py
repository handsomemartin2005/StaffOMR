"""Evaluate direction-three pitch with complete-B1 duration and structure."""
import argparse
import json
from collections import Counter
from pathlib import Path

from evaluate_staff_query_b1 import event_token, measure, reference
from evaluate_staff_query_b1_refiner import manuscript_gold
from staff_query_data import OUT
from staff_ten_per_dataset import panel


ROOT = OUT / "b1_refiner"
FULL = ROOT / "grandstaff_refiner_eval" / "predictions"
DIRECTION = ROOT / "joint_event_v6_panel" / "predictions"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction-panel", type=Path, default=ROOT / "joint_event_v6_panel")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "pitch_only_hybrid_panel.json")
    args = parser.parse_args()
    direction_root = args.direction_panel / "predictions"
    manuscript = manuscript_gold()
    totals = {}
    for page in panel():
        dataset, page_name = page["dataset"], page["page"]
        for index, item in enumerate(page["items"]):
            full = json.loads((FULL / dataset / page_name / f"{index:02}.json").read_bytes())[
                "grandstaff_staff_context_jitter_state_native_spans_pitch"]
            direction = json.loads((direction_root / dataset / page_name / f"{index:02}.json").read_bytes())[
                next(key for key in json.loads(
                    (direction_root / dataset / page_name / f"{index:02}.json").read_bytes())
                     if key.startswith("grandstaff_staff_context_gs_joint_event"))]
            dm = {(int(event["staff"]), int(event["x"]), int(event["y"])): event
                  for event in direction}
            merged = []
            for event in full:
                alternate = dm.get((int(event["staff"]), int(event["x"]), int(event["y"])))
                if alternate is None:
                    merged.append(event)
                    continue
                updated = dict(event, attributes=event["attributes"].copy())
                updated["pitch"] = alternate["pitch"]
                updated["attributes"][4] = alternate["attributes"][4]
                merged.append(updated)
            if dataset == "MUSCIMA++":
                gold = manuscript[page_name]
            else:
                parsed = reference(item)
                if parsed is None or parsed[0] is None:
                    gold = None
                else:
                    gold = Counter()
                    for (pitch, duration), count in parsed[0].items():
                        gold[event_token(pitch, duration)] += count
            totals.setdefault(dataset, Counter()).update(measure(gold, merged))
    report = {dataset: {**counts, **{
        metric + "_f1": 200 * counts[metric] / max(1, counts["gold"] + counts["predicted"])
        for metric in ("joint", "pitch", "duration")}}
              for dataset, counts in totals.items()}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
