from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path

import run_abcd_module_ablation as pipeline
import run_rebuttal_cached_ablation as cached
from rebuttal_metrics import aggregate_counts, musicxml_element_events, multiset_counts, xml_root


BASELINE = {
    "name": "submitted_balanced_default",
    "prune": dict(pipeline.PRESETS["balanced"]),
    "graph": {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.45},
}
TUNED = {
    "name": "tuned_final_x0p41_open0p58_cap5_xtol11_stem3",
    "prune": {"column_cap": 5, "column_xtol": 11, "no_stem_min_conf": 0.20, "open_no_stem_min_conf": 0.58, "isolated_unknown_min_conf": 0.55, "neighbor_xtol": 16},
    "graph": {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.30, "beam_expand_x_scale": 0.41, "max_notes_per_stem": 3},
}
SHAPES: dict[str, tuple[dict, dict]] = {}


def load_shapes(path: Path) -> dict:
    payload = cached.read_json(path)
    result = copy.deepcopy(payload)
    symbols = []
    for raw in payload.get("symbols", []):
        symbol = copy.deepcopy(raw)
        symbol.pop("mask", None)
        x0, y0, x1, y1 = [float(v) for v in symbol["bbox"]]
        width, height = max(1.0, x1 - x0), max(1.0, y1 - y0)
        skeleton = pipeline.shape_mod.fallback_centerline(symbol)
        symbol["mask"] = None
        symbol["mask_source"] = "bbox_only_confirmation"
        symbol["mask_score"] = None
        symbol["mask_area"] = int(round(width * height))
        symbol["skeleton"] = skeleton
        symbol["shape"] = {"area": int(round(width * height)), "bbox_area": int(round(width * height)), "prompt_area": int(round(width * height)), "symbol_bbox_area": int(round(width * height)), "fill_ratio": 1.0, "symbol_bbox_fill_ratio": 1.0, "aspect_ratio": width / height, "centroid": [0.5 * (x0 + x1), 0.5 * (y0 + y1)], "mask_bbox": [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))], "orientation_angle_degrees": 90.0 if symbol["class"] in {"stem", "barline"} else 0.0, "major_length": max(width, height), "minor_length": min(width, height), "staff_overlap_pixels": 0, "staff_overlap_ratio": 0.0}
        symbols.append(symbol)
    result["symbols"], result["relations"] = symbols, []
    return result


def evaluate(sample: str, candidate: dict) -> dict:
    if sample not in SHAPES:
        run_root = Path("outputs/rebuttal_20261025/X2/rigor/runs/debussy") / sample / "with_sam2_1"
        SHAPES[sample] = (load_shapes(run_root / "box_symbols.json"), load_shapes(run_root / "staff_symbols.json"))
    box, staff = (copy.deepcopy(value) for value in SHAPES[sample])
    cached.install_relations(box, pipeline.shape_mod.build_relations(box["symbols"], **candidate["graph"]))
    notes = pipeline.build_note_objects(box)
    notes, _ = pipeline.prune_notes(notes, candidate["prune"])
    box, _ = pipeline.prune_shapes(box, notes)
    fused, residual = cached.fuse_mask_safe_residual(box, staff)
    notes = pipeline.build_note_objects(fused)
    notes, _ = pipeline.prune_notes(notes, candidate["prune"])
    fused, _ = pipeline.prune_shapes(fused, notes)
    tree = pipeline.semantic_to_musicxml(pipeline.build_semantics(notes, fused))
    gold = xml_root(Path("outputs/rebuttal_20261025/X2/inputs") / f"{sample}.musicxml")
    counts = multiset_counts(musicxml_element_events(gold), musicxml_element_events(tree.getroot()))
    return {"sample_id": sample, **counts, "predicted_notes": len(notes.get("notes", [])), "relations": len(fused.get("relations", [])), "residual": residual}


def main() -> None:
    out = Path("outputs/tuning_20261025/extension_confirm_final")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for candidate in (BASELINE, TUNED):
        started = time.perf_counter()
        per_item = [evaluate(f"extension_{i:04d}", candidate) for i in range(13)]
        row = {"candidate": candidate["name"], **aggregate_counts(per_item), "elapsed_seconds": time.perf_counter() - started, "prune": candidate["prune"], "graph": candidate["graph"]}
        rows.append(row)
        (out / f"{candidate['name']}_per_item.json").write_text(json.dumps(per_item, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["candidate", "items", "matches", "predicted_events", "gold_events", "precision", "recall", "f1", "output_to_gold_ratio", "elapsed_seconds"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
