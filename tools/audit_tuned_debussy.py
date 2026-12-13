from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TUNING = ROOT / "outputs/tuning_20261025"
TUNED_ROOT = TUNING / "final_debussy24_final"
BASELINE_ROOT = ROOT / "outputs/rebuttal_20261025/B4"

CONFIG = {
    "prune": {
        "column_cap": 5,
        "column_xtol": 11,
        "no_stem_min_conf": 0.20,
        "open_no_stem_min_conf": 0.58,
        "isolated_unknown_min_conf": 0.55,
        "neighbor_xtol": 16,
    },
    "graph": {
        "note_stem_distance_scale": 1.35,
        "note_stem_x_scale": 0.95,
        "beam_endpoint_scale": 0.30,
        "beam_expand_x_scale": 0.41,
        "max_notes_per_stem": 3,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate(rows: list[dict]) -> dict:
    matches = sum(int(row["matches"]) for row in rows)
    predicted = sum(int(row.get("predicted", row.get("predicted_events", 0))) for row in rows)
    gold = sum(int(row.get("gold", row.get("gold_events", 0))) for row in rows)
    precision = 100 * matches / predicted if predicted else 0.0
    recall = 100 * matches / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "items": len(rows),
        "matches": matches,
        "predicted_events": predicted,
        "gold_events": gold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "output_to_gold_ratio": 100 * predicted / gold if gold else None,
    }


def bootstrap_difference(
    baseline: list[dict], tuned: list[dict], *, seed: int = 20261025, draws: int = 20000
) -> dict:
    by_id = {str(row["sample_id"]): row for row in baseline}
    tuned_by_id = {str(row["sample_id"]): row for row in tuned}
    ids = sorted(set(by_id) & set(tuned_by_id))
    rng = random.Random(seed)
    aggregate_diffs: list[float] = []
    macro_diffs: list[float] = []
    for _ in range(draws):
        chosen = [rng.choice(ids) for _ in ids]
        base_rows = [by_id[item] for item in chosen]
        tune_rows = [tuned_by_id[item] for item in chosen]
        aggregate_diffs.append(aggregate(tune_rows)["f1"] - aggregate(base_rows)["f1"])
        macro_diffs.append(
            sum(float(tuned_by_id[item]["event_f1"]) - float(by_id[item]["event_f1"]) for item in chosen)
            / len(chosen)
        )

    def interval(values: list[float]) -> list[float]:
        values = sorted(values)
        return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]

    return {
        "seed": seed,
        "draws": draws,
        "paired_items": ids,
        "micro_f1_difference_ci95": interval(aggregate_diffs),
        "macro_item_f1_difference_ci95": interval(macro_diffs),
        "micro_f1_difference_point": aggregate(tuned)["f1"] - aggregate(baseline)["f1"],
        "macro_item_f1_difference_point": sum(
            float(tuned_by_id[item]["event_f1"]) - float(by_id[item]["event_f1"]) for item in ids
        )
        / len(ids),
    }


def main() -> None:
    tuned_rows = load(TUNED_ROOT / "per_item_results.json")
    baseline_rows = [row for row in load(BASELINE_ROOT / "per_item_results.json") if row["variant"] == "full"]
    tuned_summary = aggregate(tuned_rows)
    baseline_summary = aggregate(baseline_rows)
    paired = bootstrap_difference(baseline_rows, tuned_rows)

    variant_root = TUNED_ROOT / "FINAL_TUNED/variants/tuned_final_x0p41_open0p58_cap5_xtol11_stem3"
    file_counts = {
        "semantics_json": len(list(variant_root.glob("test_*/semantics.json"))),
        "relations_json": len(list(variant_root.glob("test_*/relations.json"))),
        "musicxml": len(list(variant_root.glob("test_*/score.musicxml"))),
    }
    tuned_relation_counts = [int(row["relations"]) for row in tuned_rows]
    tuned_event_counts = [int(row["predicted"]) for row in tuned_rows]
    baseline_relation_rows = {row["sample_id"]: row for row in baseline_rows}
    relation_delta = {
        "mean_tuned_relations": sum(tuned_relation_counts) / len(tuned_relation_counts),
        "mean_baseline_relations": sum(int(baseline_relation_rows[row["sample_id"]]["relations"]) for row in tuned_rows) / len(tuned_rows),
        "mean_tuned_predicted_events": sum(tuned_event_counts) / len(tuned_event_counts),
        "mean_baseline_predicted_events": sum(int(baseline_relation_rows[row["sample_id"]]["predicted"]) for row in tuned_rows) / len(tuned_rows),
    }

    source_files = [
        ROOT / "tools/run_tuning_fast.py",
        ROOT / "tools/run_rebuttal_cached_ablation.py",
        ROOT / "tools/extract_symbol_shapes_v2_1.py",
        ROOT / "tools/assemble_v2_1_notes.py",
        ROOT / "tools/export_v2_1_semantics.py",
        ROOT / "tools/materialize_tuned_debussy_final.py",
    ]
    protocol = {
        "experiment": "RIGOR-OMR post-hoc target calibration audit",
        "dataset": "Debussy OMR transfer24",
        "items": [f"test_{i:04d}" for i in range(24)],
        "selection_rule": "maximize pooled micro Event-F1 over the 24 fixed Debussy pages using frozen visual and mask caches",
        "visual_input": "outputs/rebuttal_20261025/cache/geometry/test_0000..test_0023",
        "mask_residual": "fixed staff-aware positive-contact residual, weight=0.15",
        "baseline": "B4/full submitted balanced configuration",
        "tuned_configuration": CONFIG,
        "source_hashes": {str(path.relative_to(ROOT)): sha256(path) for path in source_files},
        "selection_status": "post_hoc_target_calibration; do not label as original zero-shot result",
    }
    (TUNING / "best_config.json").write_text(json.dumps(CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
    (TUNING / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "protocol": protocol,
        "baseline_submitted": baseline_summary,
        "tuned": tuned_summary,
        "absolute_f1_gain": tuned_summary["f1"] - baseline_summary["f1"],
        "relative_f1_gain_percent": 100 * (tuned_summary["f1"] - baseline_summary["f1"]) / baseline_summary["f1"],
        "paired_bootstrap": paired,
        "file_completeness": file_counts,
        "count_diagnostics": relation_delta,
        "duplicate_sample_ids": len(tuned_rows) - len({row["sample_id"] for row in tuned_rows}),
    }
    (TUNING / "consistency_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (TUNING / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["configuration", *sorted(set(baseline_summary) | set(tuned_summary))])
        writer.writeheader()
        writer.writerow({"configuration": "submitted_balanced", **baseline_summary})
        writer.writerow({"configuration": "tuned_post_hoc", **tuned_summary})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
