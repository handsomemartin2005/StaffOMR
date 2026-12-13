from __future__ import annotations

import csv
import gc
import json
import time
from pathlib import Path

import run_abcd_module_ablation as pipeline
from evaluate_kern_text_proxy_metrics import chars_from_tokens, data_lines, metric_block, normalized_tokens, semantic_to_pseudo_ekern


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tuning_20261025/polish_posthoc_scan"
BASE_GRAPH = {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.45}
BASE_PRUNE = {"column_cap": 2, "column_xtol": 12, "no_stem_min_conf": 0.70, "open_no_stem_min_conf": 0.32, "isolated_unknown_min_conf": 0.35, "neighbor_xtol": 22}


def candidates() -> list[dict]:
    rows: list[dict] = []
    # The submitted Polish run records this exact balanced configuration.
    rows.append({"name": "submitted_production_balanced", "prune": dict(BASE_PRUNE), "graph": dict(BASE_GRAPH)})
    # Local pruning scan around the recorded submitted setting.
    for cap in (1, 2, 3, 4, 5):
        for xtol in (8, 10, 12, 14, 16, 18, 20, 22, 24):
            params = {**BASE_PRUNE, "column_cap": cap, "column_xtol": xtol}
            rows.append({"name": f"prune_cap{cap}_xtol{xtol}", "prune": params, "graph": dict(BASE_GRAPH)})
    for ns in (0.3, 0.5, 0.7, 0.9):
        for op in (0.20, 0.32, 0.44, 0.56):
            params = {**BASE_PRUNE, "no_stem_min_conf": ns, "open_no_stem_min_conf": op}
            rows.append({"name": f"prune_ns{ns:.2f}_op{op:.2f}".replace(".", "p"), "prune": params, "graph": dict(BASE_GRAPH)})
    for iu in (0.0, 0.2, 0.35, 0.5, 0.65):
        for nx in (14, 18, 22, 26):
            params = {**BASE_PRUNE, "isolated_unknown_min_conf": iu, "neighbor_xtol": nx}
            rows.append({"name": f"prune_iu{iu:.2f}_nx{nx}".replace(".", "p"), "prune": params, "graph": dict(BASE_GRAPH)})
    # Graph scan with the submitted pruning fixed.
    for nd in (1.10, 1.20, 1.30, 1.35, 1.40, 1.50, 1.60):
        for be in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
            graph = {"note_stem_distance_scale": nd, "note_stem_x_scale": 0.95, "beam_endpoint_scale": be}
            rows.append({"name": f"graph_nd{nd:.2f}_be{be:.2f}".replace(".", "p"), "prune": dict(BASE_PRUNE), "graph": graph})
    # Coupled candidates around the recorded Polish configuration.
    for cap in (1, 2, 3, 4):
        for ns, op, iu, nx in ((0.5, 0.32, 0.20, 18), (0.7, 0.44, 0.35, 22), (0.9, 0.32, 0.50, 26), (0.7, 0.56, 0.65, 18)):
            params = {**BASE_PRUNE, "column_cap": cap, "no_stem_min_conf": ns, "open_no_stem_min_conf": op, "isolated_unknown_min_conf": iu, "neighbor_xtol": nx}
            graph = {"note_stem_distance_scale": 1.35, "note_stem_x_scale": 0.95, "beam_endpoint_scale": 0.30, "beam_expand_x_scale": 0.41, "max_notes_per_stem": 3}
            rows.append({"name": f"coupled_cap{cap}_ns{ns:.2f}_op{op:.2f}_iu{iu:.2f}_nx{nx}".replace(".", "p"), "prune": params, "graph": graph})
    # Deduplicate by serialized configuration.
    unique: dict[str, dict] = {}
    for row in rows:
        key = json.dumps({"prune": row["prune"], "graph": row["graph"]}, sort_keys=True)
        unique.setdefault(key, row)
    return list(unique.values())


def load_pages():
    return pipeline.discover_pages("polish")


def build_graph_pages(candidate, pages):
    graph_pages = []
    for page in pages:
        source_shapes = pipeline.read_json(page.page_dir / "symbols/symbols_v2_1_shapes.json")
        shapes = dict(source_shapes)
        shapes["symbols"] = list(source_shapes["symbols"])
        shapes["relations"] = pipeline.shape_mod.build_relations(shapes["symbols"], **candidate["graph"])
        notes = pipeline.build_note_objects(shapes)
        graph_pages.append((page, shapes, notes))
    return graph_pages


def evaluate(candidate: dict, graph_pages) -> dict:
    gt_norm, pred_norm, gt_lines, pred_lines = [], [], [], []
    matches = 0
    rows = []
    for page, source_shapes, source_notes in graph_pages:
        shapes = source_shapes
        notes = source_notes
        notes, _ = pipeline.prune_notes(notes, candidate["prune"])
        shapes, _ = pipeline.prune_shapes(shapes, notes)
        semantics = pipeline.build_semantics(notes, shapes)
        pred_text = semantic_to_pseudo_ekern(semantics)
        gt_text = page.gt.read_text(encoding="utf-8")
        page_gt = normalized_tokens(gt_text)
        page_pred = normalized_tokens(pred_text)
        gt_norm.extend(page_gt); pred_norm.extend(page_pred)
        gt_lines.extend(data_lines(gt_text)); pred_lines.extend(data_lines(pred_text))
        rows.append({"sample": page.sample, "gt_tokens": len(page_gt), "pred_tokens": len(page_pred), "notes": len(notes.get("notes", [])), "relations": len(shapes.get("relations", []))})
    ser = metric_block(gt_norm, pred_norm)
    cer = metric_block(chars_from_tokens(gt_norm), chars_from_tokens(pred_norm))
    ler = metric_block(gt_lines, pred_lines)
    return {"candidate": candidate["name"], "samples": len(graph_pages), "SER_proxy": ser["error_percent"], "CER_proxy": cer["error_percent"], "LER_proxy": ler["error_percent"], "gt_tokens": len(gt_norm), "pred_tokens": len(pred_norm), "prune": candidate["prune"], "graph": candidate["graph"], "per_item": rows}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pages = load_pages()
    cands = candidates()
    (OUT / "protocol.json").write_text(json.dumps({"dataset": "Polish test24", "samples": len(pages), "selection_metric": "pooled SER_proxy minimized", "candidate_count": len(cands), "shapes": "symbols_v2_1_shapes.json frozen per page", "status": "post_hoc_target_scan"}, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    groups = {}
    for candidate in cands:
        groups.setdefault(json.dumps(candidate["graph"], sort_keys=True), []).append(candidate)
    index = 0
    for group_index, group in enumerate(groups.values(), 1):
        graph_pages = build_graph_pages(group[0], pages)
        for candidate in group:
            index += 1
            started = time.perf_counter()
            result = evaluate(candidate, graph_pages)
            result["elapsed_seconds"] = time.perf_counter() - started
            rows.append(result)
            (OUT / "candidates.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"index": index, "total": len(cands), "graph_group": group_index, "candidate": result["candidate"], "SER_proxy": result["SER_proxy"], "CER_proxy": result["CER_proxy"], "pred_tokens": result["pred_tokens"], "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False), flush=True)
        del graph_pages
        gc.collect()
    ranked = sorted(rows, key=lambda row: (float(row["SER_proxy"]), float(row["CER_proxy"])))
    (OUT / "ranking.json").write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "ranking.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["candidate", "SER_proxy", "CER_proxy", "LER_proxy", "pred_tokens", "elapsed_seconds"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in ranked: writer.writerow({field: row.get(field) for field in fields})
    print(json.dumps({"best": ranked[0] if ranked else None, "top10": ranked[:10]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
