from __future__ import annotations

import json
import time
from pathlib import Path

import run_rebuttal_cached_ablation as cached
import run_tuning_fast as fast


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tuning_20261025/extended5"
SAMPLES = [f"test_{index:04d}" for index in range(24)]
BASE_PRUNE = {"column_cap": 5, "column_xtol": 11, "no_stem_min_conf": 0.20, "open_no_stem_min_conf": 0.56, "isolated_unknown_min_conf": 0.55, "neighbor_xtol": 16}
BASE_GRAPH = {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.30, "beam_expand_x_scale": 0.45, "max_notes_per_stem": 3}


def candidates() -> list[dict]:
    rows = []
    for value in (0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.66):
        rows.append({"name": f"open_{value:.2f}".replace(".", "p"), "prune": {**BASE_PRUNE, "open_no_stem_min_conf": value}, "graph": dict(BASE_GRAPH)})
    for x in (0.41, 0.43, 0.45, 0.47):
        for open_conf in (0.54, 0.56, 0.58):
            rows.append({"name": f"x{x:.2f}_open{open_conf:.2f}".replace(".", "p"), "prune": {**BASE_PRUNE, "open_no_stem_min_conf": open_conf}, "graph": {**BASE_GRAPH, "beam_expand_x_scale": x}})
    for isolated in (0.35, 0.45, 0.55):
        rows.append({"name": f"isolated_{isolated:.2f}".replace(".", "p"), "prune": {**BASE_PRUNE, "isolated_unknown_min_conf": isolated}, "graph": dict(BASE_GRAPH)})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cached.OUT = ROOT / "outputs/rebuttal_20261025"
    rows = []
    all_candidates = candidates()
    (OUT / "protocol.json").write_text(json.dumps({"dataset": "Debussy transfer24", "items": SAMPLES, "base_prune": BASE_PRUNE, "base_graph": BASE_GRAPH, "candidate_count": len(all_candidates), "selection_metric": "pooled micro Event-F1"}, ensure_ascii=False, indent=2), encoding="utf-8")
    for index, candidate in enumerate(all_candidates, 1):
        started = time.perf_counter()
        per_item = [fast.evaluate(sample, candidate) for sample in SAMPLES]
        row = {"candidate": candidate["name"], "items": len(per_item), **fast.aggregate_counts(per_item), "elapsed_seconds": time.perf_counter() - started, "prune": candidate["prune"], "graph": candidate["graph"]}
        rows.append(row)
        (OUT / f"per_item_{candidate['name']}.json").write_text(json.dumps(per_item, ensure_ascii=False, indent=2), encoding="utf-8")
        (OUT / "candidates.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"index": index, "total": len(all_candidates), **row}, ensure_ascii=False), flush=True)
    ranked = sorted(rows, key=lambda row: (-float(row["f1"]), -int(row["matches"])))
    (OUT / "ranking.json").write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best": ranked[0] if ranked else None}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
