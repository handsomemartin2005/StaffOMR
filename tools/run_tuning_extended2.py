from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import run_rebuttal_cached_ablation as cached
import run_tuning_fast as fast


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tuning_20261025/extended2"
SAMPLES = [f"test_{index:04d}" for index in range(24)]
BASE_PRUNE = {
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
    "beam_expand_x_scale": 0.45,
}


def add(rows: list[dict], name: str, prune: dict | None = None, graph: dict | None = None) -> None:
    rows.append({"name": name, "prune": {**BASE_PRUNE, **(prune or {})}, "graph": {**BASE_GRAPH, **(graph or {})}})


def candidates() -> list[dict]:
    rows: list[dict] = []
    for value in (0.38, 0.40, 0.42, 0.44, 0.45, 0.46, 0.48, 0.50, 0.52):
        add(rows, f"beam_x_{value:.2f}".replace(".", "p"), graph={"beam_expand_x_scale": value})
    for value in (2, 3, 4, 5, 6, 8):
        add(rows, f"max_stem_{value}", graph={"max_notes_per_stem": value})
    for key, values in (
        ("no_stem_min_conf", (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35)),
        ("open_no_stem_min_conf", (0.36, 0.40, 0.44, 0.48, 0.52)),
        ("isolated_unknown_min_conf", (0.45, 0.50, 0.55, 0.60, 0.65)),
        ("column_cap", (3, 4, 5, 6)),
        ("column_xtol", (11, 12, 13, 14, 15)),
    ):
        for value in values:
            add(rows, f"{key}_{str(value).replace('.', 'p')}", prune={key: value})
    # Interaction candidates at the best beam expansion.
    for max_stem in (2, 3, 4, 5):
        for no_stem in (0.10, 0.20, 0.30):
            add(rows, f"joint_stem{max_stem}_ns{no_stem:.2f}".replace(".", "p"), prune={"no_stem_min_conf": no_stem}, graph={"max_notes_per_stem": max_stem})
    for no_stem, open_conf, isolated in ((0.10, 0.40, 0.50), (0.10, 0.44, 0.55), (0.10, 0.48, 0.60), (0.20, 0.40, 0.50), (0.20, 0.44, 0.55), (0.20, 0.48, 0.60), (0.30, 0.40, 0.50), (0.30, 0.44, 0.55), (0.30, 0.48, 0.60)):
        add(rows, f"joint_ns{no_stem:.2f}_op{open_conf:.2f}_iu{isolated:.2f}".replace(".", "p"), prune={"no_stem_min_conf": no_stem, "open_no_stem_min_conf": open_conf, "isolated_unknown_min_conf": isolated})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cached.OUT = ROOT / "outputs/rebuttal_20261025"
    rows = []
    all_candidates = candidates()
    protocol = {"dataset": "Debussy transfer24", "items": SAMPLES, "fixed_graph_base": BASE_GRAPH, "fixed_pruning_base": BASE_PRUNE, "selection_metric": "pooled micro Event-F1", "candidate_count": len(all_candidates), "purpose": "post-hoc local search around the extended beam geometry candidate"}
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    for index, candidate in enumerate(all_candidates, start=1):
        started = time.perf_counter()
        per_item = [fast.evaluate(sample, candidate) for sample in SAMPLES]
        metrics = fast.aggregate_counts(per_item)
        row = {"candidate": candidate["name"], "items": len(per_item), **metrics, "elapsed_seconds": time.perf_counter() - started, "prune": candidate["prune"], "graph": candidate["graph"]}
        rows.append(row)
        (OUT / f"per_item_{candidate['name']}.json").write_text(json.dumps(per_item, ensure_ascii=False, indent=2), encoding="utf-8")
        (OUT / "candidates.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"index": index, "total": len(all_candidates), **row}, ensure_ascii=False), flush=True)
    ranked = sorted(rows, key=lambda row: (-float(row["f1"]), -int(row["matches"])))
    (OUT / "ranking.json").write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["candidate", "items", "matches", "predicted_events", "gold_events", "precision", "recall", "f1", "output_to_gold_ratio", "elapsed_seconds", "prune", "graph"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    print(json.dumps({"best": ranked[0] if ranked else None}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
