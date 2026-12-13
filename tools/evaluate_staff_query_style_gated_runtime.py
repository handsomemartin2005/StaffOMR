"""Evaluate the deployable style-gated reader directly on the frozen panel."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from evaluate_staff_query_b1 import event_token, measure, reference
from evaluate_staff_query_b1_refiner import manuscript_gold
from staff_query_data import OUT, ROOT
from staff_query_style_gated import StyleGatedB1Reader
from staff_ten_per_dataset import panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=OUT / "b1_refiner" / "full_b1_selector_v11" / "runtime_panel_report.json")
    parser.add_argument("--style-threshold", type=float, default=.04)
    parser.add_argument("--selector-cutoff", type=float, default=.5)
    parser.add_argument("--selector", type=Path,
                        default=OUT / "b1_refiner" / "full_b1_selector_v11" / "grandstaff_selector_v8_report.npz")
    parser.add_argument("--direction-checkpoint", type=Path,
                        default=OUT / "b1_refiner" / "joint_event_v8" / "best.pt")
    args = parser.parse_args()
    reader = StyleGatedB1Reader(selector=args.selector,
                                direction_checkpoint=args.direction_checkpoint,
                                style_threshold=args.style_threshold,
                                selector_cutoff=args.selector_cutoff)
    manuscript = manuscript_gold()
    totals = {}
    pages = []
    for page in panel():
        dataset, page_name = page["dataset"], page["page"]
        for index, item in enumerate(page["items"]):
            path = ROOT / item["image"]
            events = reader.predict(path)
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
            counts = measure(gold, events)
            totals.setdefault(dataset, Counter()).update(counts)
            pages.append(dict(dataset=dataset, page=page_name, item=index,
                              events=len(events), style_distance=reader.style_distance(path),
                              gate_active=reader.style_distance(path) <= args.style_threshold,
                              counts=dict(counts)))
            print(dataset, page_name, index, len(events), flush=True)
    report = {dataset: {**counts, **{
        metric + "_f1": 200 * counts[metric] / max(1, counts["gold"] + counts["predicted"])
        for metric in ("joint", "pitch", "duration")}}
              for dataset, counts in totals.items()}
    macro = sum(report[d]["joint_f1"] for d in (
        "GrandStaff-LMX", "FP-GrandStaff", "Polish Scores", "OLiMPiC", "Debussy", "MUSCIMA++")) / 6
    result = dict(method="full_b1_style_gated_runtime", style_threshold=args.style_threshold,
                  selector_cutoff=args.selector_cutoff,
                  manifest_sha256=hashlib.sha256(
                      (OUT.parent / "ten_per_dataset" / "manifest.json").read_bytes()).hexdigest(),
                  macro_joint_f1=macro, datasets=report, pages=pages)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(dict(macro_joint_f1=macro, datasets=report), indent=2), flush=True)


if __name__ == "__main__":
    main()
