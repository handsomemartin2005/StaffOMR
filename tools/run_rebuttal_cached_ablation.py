from __future__ import annotations

import argparse
import copy
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import run_abcd_module_ablation as pipeline
from run_debussy_sam2_selective_demo import fuse_mask_safe_residual
from rebuttal_common import OUT, ROOT, read_json, record_state, relative, sha256, write_csv, write_json
from rebuttal_metrics import aggregate_counts, edit_counts, measure_onset_tokens, multiset_counts, musicxml_element_events, xml_root

BOX = ROOT / "outputs/debussy_abcd_ablation/A1B1C1D1"
MASK = ROOT / "outputs/sam2_staff_aware_probe_support_filter"
DATA = ROOT / "data/ijcv_samples/debussy-omr-transfer24"
DEFAULTS = {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.45}


def install_relations(shapes: dict, relations: list) -> None:
    symbols = {str(s["id"]): s for s in shapes["symbols"]}
    for symbol in symbols.values():
        symbol["relations"] = []
    shapes["relations"] = relations
    for edge in relations:
        for key in [edge["source"], *edge.get("targets", [])]:
            if str(key) in symbols:
                symbols[str(key)]["relations"].append(edge["id"])


def nearest_relations(shapes: dict) -> list:
    """A declared local-nearest diagnostic on exactly the full rule candidates."""
    kept = []
    by_note = defaultdict(list)
    beam_edges = []
    symbols = {str(s["id"]): s for s in shapes["symbols"]}
    for edge in shapes["relations"]:
        if edge["type"] == "notehead_stem_attachment":
            by_note[edge["source"]].append(edge)
        elif edge["type"] == "beam_stem_group":
            beam_edges.append(edge)
        else:
            kept.append(copy.deepcopy(edge))
    for edges in by_note.values():
        kept.append(copy.deepcopy(min(edges, key=lambda e: (e.get("evidence", {}).get("endpoint_distance", float("inf")), e.get("evidence", {}).get("x_distance", float("inf")), e["id"]))))
    candidates = defaultdict(list)
    for edge in beam_edges:
        source = symbols[str(edge["source"])]
        for target in edge["targets"]:
            stem = symbols[str(target)]
            distance = min(pipeline.shape_mod.point_to_bbox_distance(p, source["bbox"]) for p in pipeline.shape_mod.skeleton_endpoints(stem))
            candidates[str(target)].append((distance, str(edge["source"]), edge["id"]))
    assignments = {target: min(options)[2] for target, options in candidates.items()}
    for edge in beam_edges:
        selected = [target for target in edge["targets"] if assignments[str(target)] == edge["id"]]
        if len(selected) >= 2:
            revised = copy.deepcopy(edge)
            revised["targets"] = selected
            kept.append(revised)
    return kept


def prune_stage(shapes: dict) -> tuple[dict, dict]:
    notes = pipeline.build_note_objects(shapes)
    notes, _ = pipeline.prune_notes(notes, dict(pipeline.PRESETS["balanced"]))
    pruned, _ = pipeline.prune_shapes(shapes, notes)
    return notes, pruned


def source_paths(sample: str) -> tuple[Path, Path]:
    folder = ROOT / ("outputs/ijcv_repro/debussy_staff_smoke" if sample == "test_0000" else "outputs/ijcv_repro/debussy_staff_transfer24") / sample
    return folder / "symbols/symbols_v2_with_sam2.json", folder / "symbols/symbols_v2.json"


def raw_shapes(sample: str, sam: bool = True) -> dict:
    with_sam, without_sam = source_paths(sample)
    source = with_sam if sam else without_sam
    identity = {
        "source": relative(source), "sha256": sha256(source),
        "extractor": sha256(ROOT / "tools/extract_symbol_shapes_v2_1.py"),
        "wrapper": sha256(ROOT / "tools/run_abcd_module_ablation.py"),
    }
    path = OUT / "cache/geometry" / sample / ("with_sam.json" if sam else "without_sam.json")
    stamp = path.with_suffix(".identity.json")
    if path.exists():
        if read_json(stamp) != identity:
            raise RuntimeError(f"Geometry cache identity changed: {sample}")
        return read_json(path)
    payload = read_json(source)
    shapes = pipeline.extract_shapes(payload, source)
    write_json(path, shapes)
    write_json(stamp, identity)
    return shapes


def edge_set(shapes: dict) -> set:
    return {(e["type"], str(e["source"]), tuple(sorted(map(str, e.get("targets", []))))) for e in shapes["relations"]}


def reconstruct(sample: str, variant: str, parameters: dict, job: str) -> dict:
    sam = not variant.startswith("no_sam2")
    initial = raw_shapes(sample, sam=sam)
    before_edges = edge_set(initial)
    if parameters:
        for symbol in initial["symbols"]:
            symbol["relations"] = []
        install_relations(initial, pipeline.shape_mod.build_relations(initial["symbols"], **parameters))
    if variant == "no_relation":
        install_relations(initial, [])
    elif variant == "local_nearest":
        install_relations(initial, nearest_relations(initial))
    elif variant.startswith("remove_"):
        removed = variant.removeprefix("remove_")
        install_relations(initial, [e for e in initial["relations"] if e["type"] != removed])
    graph_change = len(before_edges.symmetric_difference(edge_set(initial)))
    first_notes, box_pruned = prune_stage(initial)
    residual = {}
    if variant.endswith("single_pass"):
        notes, final_shapes = first_notes, box_pruned
    elif variant not in {"no_sam2", "box_only_no_residual"}:
        evidence = box_pruned if variant == "box_only_same_residual" else read_json(MASK / sample / "symbols/staff_aware_shapes.json")
        final_shapes, residual = fuse_mask_safe_residual(box_pruned, evidence)
        notes, final_shapes = prune_stage(final_shapes)
    else:
        final_shapes = box_pruned
        notes, final_shapes = prune_stage(final_shapes)
    semantics = pipeline.build_semantics(notes, final_shapes)
    tree = pipeline.semantic_to_musicxml(semantics)
    output = OUT / job / "variants" / variant / sample
    write_json(output / "semantics.json", semantics)
    pipeline.write_musicxml(output / "score.musicxml", tree)
    write_json(output / "relations.json", {"relations": final_shapes["relations"], "visual_source": relative(OUT / "cache/geometry" / sample / ("with_sam.json" if sam else "without_sam.json")), "parameters": parameters, "residual": residual})
    gold = xml_root(DATA / f"{sample}.musicxml")
    counts = multiset_counts(musicxml_element_events(gold), musicxml_element_events(tree.getroot()))
    structural = edit_counts(measure_onset_tokens(gold), measure_onset_tokens(tree.getroot()))
    effective = {}
    for key, value in parameters.items():
        # Extended tuning may include graph-generation controls that do not
        # have a scalar threshold comparison against the submitted defaults.
        # They are still preserved in the relation metadata; skip only this
        # legacy diagnostic for non-threshold controls.
        if key not in DEFAULTS:
            continue
        symbols = [s for s in initial["symbols"] if s["class"] == ("beam" if key == "beam_endpoint_scale" else "stem")]
        floor = 5.0 if key == "beam_endpoint_scale" else 8.0 if key == "note_stem_distance_scale" else 0.0
        changed = sum(max(floor, value * pipeline.shape_mod.symbol_space(s)) != max(floor, DEFAULTS[key] * pipeline.shape_mod.symbol_space(s)) for s in symbols)
        effective[key] = {"symbols": len(symbols), "effective_threshold_changed": changed}
    return {"sample_id": sample, "variant": variant, **counts, "event_f1": aggregate_counts([counts])["f1"], "measure_onset_edit_cost": structural["edit_cost"], "measure_onset_gold_tokens": structural["gold_tokens"], "relations": len(final_shapes["relations"]), "initial_edge_symmetric_difference": graph_change, "effective_thresholds": json.dumps(effective), "residual": json.dumps(residual)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", choices=["B3", "B4", "B5"], required=True)
    parser.add_argument("--limit", type=int, default=24)
    args = parser.parse_args()
    if args.job == "B3":
        variants = [(x, {}) for x in ["full", "no_relation", "local_nearest", "remove_notehead_stem_attachment", "remove_beam_stem_group", "remove_ledger_line_notehead_attachment", "remove_slur_tie_notehead_endpoints"]]
    elif args.job == "B4":
        variants = [("full", {})] + [(f"{key}_{factor:.1f}", {key: default * factor}) for key, default in DEFAULTS.items() for factor in (0.8, 0.9, 1.1, 1.2)]
    else:
        variants = [(x, {}) for x in ["full", "no_sam2", "box_only_no_residual", "box_only_same_residual", "no_sam2_single_pass", "box_only_single_pass"]]
    record_state(args.job, "running", items=args.limit, variants=len(variants))
    write_json(OUT / args.job / "protocol.json", {"variants": variants, "fixed_input": "frozen detector and mask predictions; raw geometry regenerated before pruning", "full": "box geometry graph -> balanced pruning -> fixed weight 0.15 staff-aware positive contact residual -> balanced pruning", "same_residual_prompt_control": "box geometry vs staff-aware geometry in the identical residual function", "candidate_baseline": "local-nearest diagnostic, not a reproduction of a published parser", "source_hashes": {relative(ROOT/p): sha256(ROOT/p) for p in ['tools/run_rebuttal_cached_ablation.py','tools/extract_symbol_shapes_v2_1.py','tools/assemble_v2_1_notes.py','tools/export_v2_1_semantics.py','tools/run_debussy_sam2_selective_demo.py']}})
    expected = {r["page"]: r for r in read_json(ROOT / "outputs/debussy_staff_aware_factorial_ablation/summary.json")["variants"]["AB+C+D"]["per_page_counts"]}
    rows = []
    for i in range(args.limit):
        sample = f"test_{i:04d}"
        for variant, parameters in variants:
            started = time.perf_counter()
            row = reconstruct(sample, variant, parameters, args.job)
            row["reconstruction_seconds"] = time.perf_counter() - started
            if variant == "full":
                assert {key: row[key] for key in ("matches", "predicted", "gold")} == {key: expected[sample][key] for key in ("matches", "predicted", "gold")}, (sample, row, expected[sample])
            rows.append(row)
        write_csv(OUT / args.job / "per_item_results.csv", rows)
        write_json(OUT / args.job / "per_item_results.json", rows)
        record_state(args.job, "running", completed_items=i+1, total=args.limit, variants=len(variants))
        print(f"{args.job}: {sample} full reproduction verified; {len(variants)} variants", flush=True)
    summaries = []
    for variant, params in variants:
        group = [r for r in rows if r["variant"] == variant]
        summary = {"variant": variant, "items": len(group), **aggregate_counts(group)}
        summary["measure_onset_error_percent"] = 100 * sum(r["measure_onset_edit_cost"] for r in group)/sum(r["measure_onset_gold_tokens"] for r in group)
        summaries.append(summary)
    write_json(OUT / args.job / "summary.json", summaries)
    write_csv(OUT / args.job / "summary.csv", summaries)
    record_state(args.job, "completed", items=args.limit, variants=len(variants), full_reproduction_verified=True)
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
