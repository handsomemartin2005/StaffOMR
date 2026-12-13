from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import run_rebuttal_cached_ablation as cached
import run_tuning_fast as fast


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tuning_20261025/extended3"
SAMPLES = [f"test_{index:04d}" for index in range(24)]
BASE_PRUNE = {"column_cap": 4, "column_xtol": 13, "no_stem_min_conf": 0.20, "open_no_stem_min_conf": 0.44, "isolated_unknown_min_conf": 0.55, "neighbor_xtol": 16}
BASE_GRAPH = {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.30, "beam_expand_x_scale": 0.45, "max_notes_per_stem": 3}


def add(rows: list[dict], name: str, prune: dict | None = None, graph: dict | None = None) -> None:
    rows.append({"name": name, "prune": {**BASE_PRUNE, **(prune or {})}, "graph": {**BASE_GRAPH, **(graph or {})}})


def candidates() -> list[dict]:
    rows: list[dict] = []
    for value in (0.20, 0.24, 0.28, 0.30, 0.32, 0.34, 0.36, 0.40, 0.45):
        add(rows, f"endpoint_{value:.2f}".replace(".", "p"), graph={"beam_endpoint_scale": value})
    for value in (0.39, 0.40, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47):
        add(rows, f"expand_x_{value:.2f}".replace(".", "p"), graph={"beam_expand_x_scale": value})
    for value in (1.10, 1.20, 1.30, 1.35, 1.40, 1.50, 1.60):
        add(rows, f"stem_dist_{value:.2f}".replace(".", "p"), graph={"note_stem_distance_scale": value})
    for no_stem, open_conf, isolated in ((0.00, 0.40, 0.40), (0.00, 0.48, 0.45), (0.05, 0.40, 0.40), (0.05, 0.48, 0.45), (0.10, 0.40, 0.40), (0.10, 0.48, 0.45), (0.15, 0.40, 0.40), (0.15, 0.48, 0.45), (0.20, 0.40, 0.40), (0.20, 0.48, 0.45)):
        add(rows, f"prune_ns{no_stem:.2f}_op{open_conf:.2f}_iu{isolated:.2f}".replace(".", "p"), prune={"no_stem_min_conf": no_stem, "open_no_stem_min_conf": open_conf, "isolated_unknown_min_conf": isolated})
    for cap, xtol in ((4, 10), (4, 11), (4, 12), (4, 13), (5, 10), (5, 11), (5, 12), (5, 13), (6, 10), (6, 11), (6, 12), (6, 13)):
        add(rows, f"column_cap{cap}_xtol{xtol}", prune={"column_cap": cap, "column_xtol": xtol})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cached.OUT = ROOT / "outputs/rebuttal_20261025"
    all_candidates = candidates()
    (OUT / "protocol.json").write_text(json.dumps({"dataset": "Debussy transfer24", "items": SAMPLES, "base_prune": BASE_PRUNE, "base_graph": BASE_GRAPH, "selection_metric": "pooled micro Event-F1", "candidate_count": len(all_candidates)}, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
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
