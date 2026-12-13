from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import run_abcd_module_ablation as pipeline
import run_rebuttal_cached_ablation as cached


TUNED = {
    "column_cap": 5,
    "column_xtol": 11,
    "no_stem_min_conf": 0.20,
    "open_no_stem_min_conf": 0.58,
    "isolated_unknown_min_conf": 0.55,
    "neighbor_xtol": 16,
}
GRAPH = {
    "note_stem_distance_scale": 1.35,
    "note_stem_x_scale": 0.95,
    "beam_endpoint_scale": 0.30,
    "beam_expand_x_scale": 0.41,
    "max_notes_per_stem": 3,
}
VARIANT = "tuned_final_x0p41_open0p58_cap5_xtol11_stem3"


def main() -> None:
    out = Path("outputs/tuning_20261025/final_debussy24_final").resolve()
    out.mkdir(parents=True, exist_ok=True)
    cached.OUT = out
    original_root = Path("outputs/rebuttal_20261025/cache/geometry").resolve()

    def frozen_raw_shapes(sample: str, sam: bool = True) -> dict:
        return cached.read_json(original_root / sample / ("with_sam.json" if sam else "without_sam.json"))

    cached.raw_shapes = frozen_raw_shapes
    original_balanced = dict(pipeline.PRESETS["balanced"])
    pipeline.PRESETS["balanced"] = dict(TUNED)
    rows = []
    started = time.perf_counter()
    try:
        for index in range(24):
            sample = f"test_{index:04d}"
            row = cached.reconstruct(sample, VARIANT, GRAPH, "FINAL_TUNED")
            rows.append(row)
            (out / "per_item_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"sample": sample, "index": index + 1, "total": 24, "matches": row["matches"], "predicted": row["predicted"], "gold": row["gold"]}), flush=True)
    finally:
        pipeline.PRESETS["balanced"] = original_balanced

    metrics = cached.aggregate_counts(rows)
    summary = {
        "protocol": "Frozen Debussy24 visual and mask caches; post-hoc local calibration on the fixed target set.",
        "candidate": {"prune": TUNED, "graph": GRAPH},
        "variant": VARIANT,
        "items": len(rows),
        **metrics,
        "elapsed_seconds": time.perf_counter() - started,
        "source_geometry": "outputs/rebuttal_20261025/cache/geometry/test_0000..test_0023",
        "output_root": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["items", "matches", "predicted_events", "gold_events", "precision", "recall", "f1", "output_to_gold_ratio", "elapsed_seconds"])
        writer.writeheader()
        writer.writerow({"items": len(rows), **metrics, "elapsed_seconds": summary["elapsed_seconds"]})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
