"""Compare direct full-B1 and style-gated runtime readers on the frozen panel."""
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


def score_reader(reader, manuscript, use_gate):
    totals = {}
    for page in panel():
        dataset, page_name = page["dataset"], page["page"]
        for index, item in enumerate(page["items"]):
            path = ROOT / item["image"]
            events = reader.predict(path) if use_gate else reader.full.predict(path)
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
            totals.setdefault(dataset, Counter()).update(measure(gold, events))
    return {dataset: {**counts, **{
        metric + "_f1": 200 * counts[metric] / max(1, counts["gold"] + counts["predicted"])
        for metric in ("joint", "pitch", "duration")}}
            for dataset, counts in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=OUT / "b1_refiner" / "full_b1_selector_v11" / "direct_b1_compare.json")
    parser.add_argument("--selector-cutoff", type=float, default=.5)
    args = parser.parse_args()
    reader = StyleGatedB1Reader(selector_cutoff=args.selector_cutoff)
    manuscript = manuscript_gold()
    full = score_reader(reader, manuscript, False)
    gated = score_reader(reader, manuscript, True)
    datasets = ("GrandStaff-LMX", "FP-GrandStaff", "Polish Scores", "OLiMPiC", "Debussy", "MUSCIMA++")
    result = dict(manifest_sha256=hashlib.sha256(
        (OUT.parent / "ten_per_dataset" / "manifest.json").read_bytes()).hexdigest(),
                  full=full, style_gated=gated,
                  full_macro_joint_f1=sum(full[d]["joint_f1"] for d in datasets) / len(datasets),
                  gated_macro_joint_f1=sum(gated[d]["joint_f1"] for d in datasets) / len(datasets))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
