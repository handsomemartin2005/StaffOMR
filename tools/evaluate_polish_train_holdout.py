from __future__ import annotations

import json
from pathlib import Path

import run_abcd_module_ablation as pipeline
from tune_polish_cached import build_graph_pages, evaluate


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/ijcv_repro/ours_polish_train83_calibration_source"
GT = ROOT / "data/ijcv_samples/polish-scores-train83-flat"
OUT = ROOT / "outputs/tuning_20261025/polish_official_scan/train83_confirmation.json"

SUBMITTED_POLISH_PRUNE = {"column_cap": 2, "column_xtol": 12, "no_stem_min_conf": 0.70, "open_no_stem_min_conf": 0.32, "isolated_unknown_min_conf": 0.35, "neighbor_xtol": 22}
BASE = {"name": "submitted_production_baseline", "prune": dict(SUBMITTED_POLISH_PRUNE), "graph": {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.45}}
POLISH_STRICT = {"name": "polish_cap4_xtol22_be0p55", "prune": {**SUBMITTED_POLISH_PRUNE, "column_cap": 4, "column_xtol": 22, "neighbor_xtol": 22, "open_no_stem_min_conf": 0.32, "isolated_unknown_min_conf": 0.35}, "graph": {**BASE["graph"], "beam_endpoint_scale": 0.55}}


def main() -> None:
    pages = [pipeline.Page(p.name, p, GT / f"{p.name}.ekern.txt") for p in sorted(SOURCE.iterdir()) if p.is_dir() and (p / "symbols/symbols_v2_1_shapes.json").exists() and (GT / f"{p.name}.ekern.txt").exists()]
    rows = []
    for candidate in (BASE, POLISH_STRICT):
        graph_pages = build_graph_pages(candidate, pages)
        rows.append(evaluate(candidate, graph_pages))
    payload = {"protocol": "Fixed Polish train83 calibration source; no test24 labels used", "samples": len(pages), "results": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
