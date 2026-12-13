from __future__ import annotations

import json
import time
from pathlib import Path

import run_rebuttal_cached_ablation as cached
import run_tuning_fast as fast


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tuning_20261025/extended6_joint_beam"
SAMPLES = [f"test_{index:04d}" for index in range(24)]
PRUNE = {"column_cap": 5, "column_xtol": 11, "no_stem_min_conf": 0.20, "open_no_stem_min_conf": 0.58, "isolated_unknown_min_conf": 0.55, "neighbor_xtol": 16}


def candidates() -> list[dict]:
    rows = []
    for endpoint in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        for expand_x in (0.35, 0.39, 0.41, 0.43, 0.45):
            graph = {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": endpoint, "beam_expand_x_scale": expand_x, "max_notes_per_stem": 3}
            rows.append({"name": f"beam_be{endpoint:.2f}_x{expand_x:.2f}".replace(".", "p"), "prune": dict(PRUNE), "graph": graph})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cached.OUT = ROOT / "outputs/rebuttal_20261025"
    all_candidates = candidates()
    (OUT / "protocol.json").write_text(json.dumps({"dataset": "Debussy transfer24", "items": SAMPLES, "fixed_prune": PRUNE, "candidate_count": len(all_candidates), "selection_metric": "pooled micro Event-F1", "status": "post_hoc joint target scan"}, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    for index, candidate in enumerate(all_candidates, 1):
        started = time.perf_counter()
        per_item = [fast.evaluate(sample, candidate) for sample in SAMPLES]
        result = {"candidate": candidate["name"], "items": len(per_item), **fast.aggregate_counts(per_item), "elapsed_seconds": time.perf_counter() - started, "prune": candidate["prune"], "graph": candidate["graph"]}
        rows.append(result)
        (OUT / "candidates.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"index": index, "total": len(all_candidates), "candidate": result["candidate"], "f1": result["f1"], "matches": result["matches"], "predicted_events": result["predicted_events"], "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False), flush=True)
    ranked = sorted(rows, key=lambda row: (-float(row["f1"]), -int(row["matches"])))
    (OUT / "ranking.json").write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best": ranked[0], "top10": ranked[:10]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
