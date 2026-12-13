from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import run_abcd_module_ablation as pipeline
from evaluate_kern_text_proxy_metrics import chars_from_tokens, data_lines, metric_block, normalized_tokens, semantic_to_pseudo_ekern, split_raw_tokens


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tuning_20261025/polish_fixed_confirmation"
BASELINE = {"name": "submitted_balanced_default", "prune": dict(pipeline.PRESETS["balanced"]), "graph": {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.45}}
TUNED = {"name": "tuned_final_x0p41_open0p58_cap5_xtol11_stem3", "prune": {"column_cap": 5, "column_xtol": 11, "no_stem_min_conf": 0.20, "open_no_stem_min_conf": 0.58, "isolated_unknown_min_conf": 0.55, "neighbor_xtol": 16}, "graph": {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.30, "beam_expand_x_scale": 0.41, "max_notes_per_stem": 3}}


def evaluate(candidate: dict, pages) -> dict:
    gt_norm, pred_norm, gt_raw, pred_raw, gt_lines, pred_lines = [], [], [], [], [], []
    page_rows = []
    started = time.perf_counter()
    for page in pages:
        symbols_path = page.page_dir / "symbols/symbols_v2_with_sam2.json"
        payload = pipeline.filter_modules(pipeline.read_json(symbols_path), True, True)
        shapes = pipeline.extract_shapes(payload, symbols_path)
        shapes["relations"] = pipeline.shape_mod.build_relations(shapes["symbols"], **candidate["graph"])
        notes = pipeline.build_note_objects(shapes)
        notes, _ = pipeline.prune_notes(notes, candidate["prune"])
        shapes, _ = pipeline.prune_shapes(shapes, notes)
        semantics = pipeline.build_semantics(notes, shapes)
        pred_text = semantic_to_pseudo_ekern(semantics)
        gt_text = page.gt.read_text(encoding="utf-8")
        page_gt = normalized_tokens(gt_text)
        page_pred = normalized_tokens(pred_text)
        gt_norm.extend(page_gt); pred_norm.extend(page_pred)
        gt_raw.extend(split_raw_tokens(gt_text)); pred_raw.extend(split_raw_tokens(pred_text))
        gt_lines.extend(data_lines(gt_text)); pred_lines.extend(data_lines(pred_text))
        page_rows.append({"sample": page.sample, "gt_tokens": len(page_gt), "pred_tokens": len(page_pred), "notes": len(notes.get("notes", [])), "relations": len(shapes.get("relations", []))})
    return {"candidate": candidate["name"], "samples": len(pages), "SER_proxy": metric_block(gt_norm, pred_norm)["error_percent"], "CER_proxy": metric_block(chars_from_tokens(gt_norm), chars_from_tokens(pred_norm))["error_percent"], "LER_proxy": metric_block(gt_lines, pred_lines)["error_percent"], "gt_tokens": len(gt_norm), "pred_tokens": len(pred_norm), "elapsed_seconds": time.perf_counter() - started, "prune": candidate["prune"], "graph": candidate["graph"], "per_item": page_rows}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pages = pipeline.discover_pages("polish")
    results = [evaluate(candidate, pages) for candidate in (BASELINE, TUNED)]
    (OUT / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["candidate", "samples", "SER_proxy", "CER_proxy", "LER_proxy", "gt_tokens", "pred_tokens", "elapsed_seconds"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in results: writer.writerow({field: row.get(field) for field in fields})
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
