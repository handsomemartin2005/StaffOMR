from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import run_rebuttal_cached_ablation as cached
import run_tuning_fast as fast


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tuning_20261025/extended"
SAMPLES = [f"test_{index:04d}" for index in range(24)]
PRUNE = {
    "column_cap": 4,
    "column_xtol": 13,
    "no_stem_min_conf": 0.20,
    "open_no_stem_min_conf": 0.44,
    "isolated_unknown_min_conf": 0.55,
    "neighbor_xtol": 16,
}
BASE_GRAPH = {
    "note_stem_distance_scale": 1.35,
    "note_stem_x_scale": 0.95,
    "beam_endpoint_scale": 0.30,
}


def candidates() -> list[dict]:
    rows = []
    # The submitted graph exposed only the endpoint threshold. Search the
    # other geometry gates around the tuned point while pruning stays fixed.
    for value in (0.15, 0.25, 0.35, 0.45, 0.55):
        graph = {**BASE_GRAPH, "beam_expand_x_scale": value}
        rows.append({"name": f"beam_expand_x_{value:.2f}".replace(".", "p"), "graph": graph, "residual_weight": 0.15})
    for value in (0.35, 0.45, 0.55, 0.65, 0.75):
        graph = {**BASE_GRAPH, "beam_expand_y_scale": value}
        rows.append({"name": f"beam_expand_y_{value:.2f}".replace(".", "p"), "graph": graph, "residual_weight": 0.15})
    for value in (3, 4, 5, 6, 8):
        graph = {**BASE_GRAPH, "max_notes_per_stem": value}
        rows.append({"name": f"max_notes_per_stem_{value}", "graph": graph, "residual_weight": 0.15})
    for value in (1.20, 1.40, 1.65, 1.90, 2.20):
        graph = {**BASE_GRAPH, "ledger_y_scale": value}
        rows.append({"name": f"ledger_y_{value:.2f}".replace(".", "p"), "graph": graph, "residual_weight": 0.15})
    for value in (1.40, 1.65, 1.85, 2.10, 2.40):
        graph = {**BASE_GRAPH, "ledger_distance_scale": value}
        rows.append({"name": f"ledger_dist_{value:.2f}".replace(".", "p"), "graph": graph, "residual_weight": 0.15})
    for value in (2.0, 2.5, 3.0, 3.5, 4.0):
        graph = {**BASE_GRAPH, "slur_endpoint_scale": value}
        rows.append({"name": f"slur_endpoint_{value:.2f}".replace(".", "p"), "graph": graph, "residual_weight": 0.15})
    # The residual changes relation scores but preserves graph topology. Probe
    # whether a weaker or stronger mask vote is a better complement to the
    # tuned rule graph.
    for value in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50):
        rows.append({"name": f"residual_weight_{value:.2f}".replace(".", "p"), "graph": dict(BASE_GRAPH), "residual_weight": value})
    # Coupled beam gates probe the most likely interaction region.
    for x, y in ((0.20, 0.40), (0.20, 0.60), (0.35, 0.40), (0.35, 0.60), (0.50, 0.40), (0.50, 0.60)):
        rows.append({"name": f"beam_xy_{x:.2f}_{y:.2f}".replace(".", "p"), "graph": {**BASE_GRAPH, "beam_expand_x_scale": x, "beam_expand_y_scale": y}, "residual_weight": 0.15})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cached.OUT = ROOT / "outputs/rebuttal_20261025"
    original_fuse = cached.fuse_mask_safe_residual
    current_weight = {"value": 0.15}

    def fuse_with_weight(box_shapes, mask_shapes):
        return original_fuse(box_shapes, mask_shapes, weight=float(current_weight["value"]))

    cached.fuse_mask_safe_residual = fuse_with_weight
    rows = []
    protocol = {
        "dataset": "Debussy transfer24",
        "items": SAMPLES,
        "fixed_pruning": PRUNE,
        "base_graph": BASE_GRAPH,
        "selection_metric": "pooled micro Event-F1",
        "candidate_count": len(candidates()),
        "purpose": "extended post-hoc sensitivity search; no candidate selected from Polish or OLiMPiC",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        for index, candidate in enumerate(candidates(), start=1):
            current_weight["value"] = candidate["residual_weight"]
            started = time.perf_counter()
            per_item = []
            for sample in SAMPLES:
                item = fast.evaluate(sample, {"prune": dict(PRUNE), "graph": candidate["graph"]})
                per_item.append(item)
            metrics = fast.aggregate_counts(per_item)
            row = {
                "candidate": candidate["name"],
                "items": len(per_item),
                **metrics,
                "elapsed_seconds": time.perf_counter() - started,
                "prune": PRUNE,
                "graph": candidate["graph"],
                "residual_weight": candidate["residual_weight"],
            }
            rows.append(row)
            (OUT / f"per_item_{candidate['name']}.json").write_text(json.dumps(per_item, ensure_ascii=False, indent=2), encoding="utf-8")
            (OUT / "candidates.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"index": index, "total": len(candidates()), **row}, ensure_ascii=False), flush=True)
    finally:
        cached.fuse_mask_safe_residual = original_fuse
    ranked = sorted(rows, key=lambda row: (-float(row["f1"]), -int(row["matches"])))
    (OUT / "ranking.json").write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["candidate", "items", "matches", "predicted_events", "gold_events", "precision", "recall", "f1", "output_to_gold_ratio", "elapsed_seconds", "residual_weight", "graph"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    print(json.dumps({"best": ranked[0] if ranked else None}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
