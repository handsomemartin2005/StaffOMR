from __future__ import annotations

import json
from pathlib import Path

import run_abcd_module_ablation as pipeline


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/ijcv_dwd_dataset_runs"
OUT = ROOT / "outputs/tuning_20261025/polish_official_scan/final_polish24_cap4_xtol22_nd1p35_be0p55"
PRUNE = {"column_cap": 4, "column_xtol": 22, "no_stem_min_conf": 0.7, "open_no_stem_min_conf": 0.32, "isolated_unknown_min_conf": 0.35, "neighbor_xtol": 22}
GRAPH = {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.55}


def main() -> None:
    pages = pipeline.discover_pages("polish")
    rows = []
    for page in pages:
        shapes = pipeline.read_json(page.page_dir / "symbols/symbols_v2_1_shapes.json")
        shapes["relations"] = pipeline.shape_mod.build_relations(shapes["symbols"], **GRAPH)
        notes = pipeline.build_note_objects(shapes)
        notes, dropped_notes = pipeline.prune_notes(notes, PRUNE)
        shapes, dropped_symbols = pipeline.prune_shapes(shapes, notes)
        semantics = pipeline.build_semantics(notes, shapes)
        sample_out = OUT / page.sample
        sample_out.mkdir(parents=True, exist_ok=True)
        (sample_out / "semantics.json").write_text(json.dumps(semantics, ensure_ascii=False, indent=2), encoding="utf-8")
        pipeline.write_musicxml(sample_out / "score.musicxml", pipeline.semantic_to_musicxml(semantics))
        rows.append({"sample": page.sample, "notes": len(notes.get("notes", [])), "relations": len(shapes.get("relations", [])), "dropped_notes": len(dropped_notes), "dropped_symbols": len(dropped_symbols), "semantics": str(sample_out / "semantics.json"), "musicxml": str(sample_out / "score.musicxml")})
    payload = {"protocol": "Post-hoc Polish24 materialization using selected joint official Event-F1 cap4/xtol22/beam0.55 configuration", "items": len(rows), "config": {"prune": PRUNE, "graph": GRAPH}, "rows": rows}
    (OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"items": len(rows), "output": str(OUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
