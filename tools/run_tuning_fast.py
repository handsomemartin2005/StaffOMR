from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import run_abcd_module_ablation as pipeline
import run_rebuttal_cached_ablation as cached
from rebuttal_metrics import aggregate_counts, musicxml_element_events, multiset_counts, xml_root


DEFAULT_GRAPH = {
    "note_stem_distance_scale": 1.35,
    "note_stem_x_scale": 0.95,
    "beam_endpoint_scale": 0.45,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def grid(stage: str) -> list[dict]:
    presets = pipeline.PRESETS
    if stage == "pruning":
        return [{"name": f"prune_{name}", "prune": dict(params), "graph": dict(DEFAULT_GRAPH)} for name, params in presets.items()]
    if stage == "graph":
        return [
            {
                "name": f"graph_nd{nd:.2f}_be{be:.2f}".replace(".", "p"),
                "prune": dict(presets["balanced"]),
                "graph": {"note_stem_distance_scale": nd, "note_stem_x_scale": 0.95, "beam_endpoint_scale": be},
            }
            for nd in (1.10, 1.20, 1.30, 1.35, 1.40, 1.50, 1.60)
            for be in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45)
        ]
    if stage == "joint":
        return [
            {
                "name": f"joint_{preset}_nd{nd:.2f}_be{be:.2f}".replace(".", "p"),
                "prune": dict(presets[preset]),
                "graph": {"note_stem_distance_scale": nd, "note_stem_x_scale": 0.95, "beam_endpoint_scale": be},
            }
            for preset in ("recall", "light", "balanced", "aggressive", "visual_strict")
            for nd in (1.20, 1.35, 1.50)
            for be in (0.20, 0.30, 0.40)
        ]
    if stage == "fine":
        base = dict(presets["light"])
        rows: list[dict] = []
        for key, values in (
            ("column_cap", (3, 4, 5, 6, 7)),
            ("column_xtol", (10, 12, 16, 18, 20)),
            ("no_stem_min_conf", (0.30, 0.40, 0.50, 0.60, 0.70)),
            ("open_no_stem_min_conf", (0.25, 0.32, 0.40, 0.50)),
            ("isolated_unknown_min_conf", (0.40, 0.50, 0.55, 0.65, 0.75)),
            ("neighbor_xtol", (12, 14, 16, 18, 20)),
        ):
            for value in values:
                params = dict(base)
                params[key] = value
                rows.append(
                    {
                        "name": f"fine_{key}_{str(value).replace('.', 'p')}",
                        "prune": params,
                        "graph": {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.30},
                    }
                )
        # Local graph refinement around the current joint optimum, keeping light pruning fixed.
        for nd in (1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50, 1.55):
            for be in (0.25, 0.28, 0.30, 0.32, 0.35):
                rows.append(
                    {
                        "name": f"fine_graph_nd{nd:.2f}_be{be:.2f}".replace(".", "p"),
                        "prune": dict(base),
                        "graph": {"note_stem_distance_scale": nd, "note_stem_x_scale": 0.95, "beam_endpoint_scale": be},
                    }
                )
        # A few coupled settings probe the precision/recall knee directly.
        for cap, conf, unknown in ((5, 0.40, 0.50), (5, 0.50, 0.55), (6, 0.40, 0.50), (6, 0.50, 0.55), (7, 0.40, 0.50), (4, 0.50, 0.50)):
            params = dict(base)
            params.update({"column_cap": cap, "no_stem_min_conf": conf, "isolated_unknown_min_conf": unknown})
            rows.append(
                {
                    "name": f"fine_joint_cap{cap}_ns{conf:.2f}_iu{unknown:.2f}".replace(".", "p"),
                    "prune": params,
                    "graph": {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.30},
                }
            )
        return rows
    if stage == "micro":
        base = dict(presets["light"])
        base.update({"column_cap": 4, "column_xtol": 14, "no_stem_min_conf": 0.30, "open_no_stem_min_conf": 0.32, "isolated_unknown_min_conf": 0.55, "neighbor_xtol": 16})
        graph = {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.30}
        rows: list[dict] = []
        for key, values in (
            ("no_stem_min_conf", (0.10, 0.15, 0.20, 0.25, 0.30, 0.35)),
            ("open_no_stem_min_conf", (0.32, 0.38, 0.44, 0.50, 0.56, 0.62)),
            ("isolated_unknown_min_conf", (0.45, 0.50, 0.55, 0.60, 0.65)),
            ("column_xtol", (10, 11, 12, 13, 14, 15, 16)),
        ):
            for value in values:
                params = dict(base)
                params[key] = value
                rows.append({"name": f"micro_{key}_{str(value).replace('.', 'p')}", "prune": params, "graph": dict(graph)})
        for nd in (1.25, 1.30, 1.35, 1.40, 1.45):
            for be in (0.26, 0.28, 0.30, 0.32, 0.34):
                rows.append({"name": f"micro_graph_nd{nd:.2f}_be{be:.2f}".replace(".", "p"), "prune": dict(base), "graph": {"note_stem_distance_scale": nd, "note_stem_x_scale": 0.95, "beam_endpoint_scale": be}})
        for ns, op, iu, xt in ((0.20, 0.44, 0.50, 12), (0.20, 0.50, 0.50, 12), (0.25, 0.44, 0.50, 12), (0.25, 0.50, 0.50, 12), (0.30, 0.44, 0.50, 12), (0.30, 0.50, 0.50, 12), (0.20, 0.44, 0.55, 13), (0.25, 0.44, 0.55, 13), (0.30, 0.44, 0.55, 13)):
            params = dict(base)
            params.update({"no_stem_min_conf": ns, "open_no_stem_min_conf": op, "isolated_unknown_min_conf": iu, "column_xtol": xt})
            rows.append({"name": f"micro_joint_ns{ns:.2f}_op{op:.2f}_iu{iu:.2f}_xt{xt}".replace(".", "p"), "prune": params, "graph": dict(graph)})
        return rows
    raise ValueError(stage)


def evaluate(sample: str, candidate: dict) -> dict:
    # Reuse the frozen geometry cache and the exact residual branch used by the rebuttal full system.
    initial = cached.raw_shapes(sample, sam=True)
    for symbol in initial["symbols"]:
        symbol["relations"] = []
    cached.install_relations(initial, pipeline.shape_mod.build_relations(initial["symbols"], **candidate["graph"]))

    notes = pipeline.build_note_objects(initial)
    notes, _ = pipeline.prune_notes(notes, candidate["prune"])
    box_pruned, _ = pipeline.prune_shapes(initial, notes)
    evidence = cached.read_json(cached.MASK / sample / "symbols/staff_aware_shapes.json")
    final_shapes, residual = cached.fuse_mask_safe_residual(box_pruned, evidence)
    notes = pipeline.build_note_objects(final_shapes)
    notes, _ = pipeline.prune_notes(notes, candidate["prune"])
    final_shapes, _ = pipeline.prune_shapes(final_shapes, notes)
    semantics = pipeline.build_semantics(notes, final_shapes)
    tree = pipeline.semantic_to_musicxml(semantics)
    gold = xml_root(cached.DATA / f"{sample}.musicxml")
    counts = multiset_counts(musicxml_element_events(gold), musicxml_element_events(tree.getroot()))
    return {
        "sample_id": sample,
        **counts,
        "relations": len(final_shapes.get("relations", [])),
        "predicted_notes": len(notes.get("notes", [])),
        "residual_symbols": int((residual or {}).get("residual_symbols", 0)),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("pruning", "graph", "joint", "fine", "micro"), required=True)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--out-root", type=Path, default=Path("outputs/tuning_20261025"))
    args = parser.parse_args()

    # Keep cache and source identities anchored to the frozen rebuttal package.
    cached.OUT = Path("outputs/rebuttal_20261025").resolve()
    candidates = grid(args.stage)
    protocol = {
        "stage": args.stage,
        "dataset": "debussy_original24",
        "selection_metric": "micro_event_f1",
        "items": args.limit,
        "fixed_visual_cache": "outputs/rebuttal_20261025/cache/geometry/test_0000..test_0023",
        "fixed_residual": "fuse_mask_safe_residual with staff-aware evidence, followed by candidate pruning",
        "candidate_count": len(candidates),
        "source_hashes": {str(path): sha256(path) for path in (Path("tools/run_tuning_fast.py"), Path("tools/run_rebuttal_cached_ablation.py"), Path("tools/extract_symbol_shapes_v2_1.py"), Path("tools/assemble_v2_1_notes.py"), Path("tools/export_v2_1_semantics.py"))},
        "candidates": candidates,
    }
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / f"{args.stage}_fast_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")

    results = []
    for index, candidate in enumerate(candidates, start=1):
        started = time.perf_counter()
        per_item = [evaluate(f"test_{i:04d}", candidate) for i in range(args.limit)]
        metrics = aggregate_counts(per_item)
        result = {"candidate": candidate["name"], "stage": args.stage, "items": len(per_item), **metrics, "elapsed_seconds": time.perf_counter() - started, "prune": candidate["prune"], "graph": candidate["graph"]}
        results.append(result)
        write_csv(args.out_root / f"{args.stage}_fast_candidates.csv", results)
        (args.out_root / f"{args.stage}_fast_candidates.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.out_root / f"{args.stage}_fast_per_item_{candidate['name']}.json").write_text(json.dumps(per_item, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"index": index, "total": len(candidates), **result}, ensure_ascii=False), flush=True)

    ranked = sorted(results, key=lambda row: (-float(row["f1"]), -int(row["matches"])))
    (args.out_root / f"{args.stage}_fast_ranking.json").write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best": ranked[0] if ranked else None}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
