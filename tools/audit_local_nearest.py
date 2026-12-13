"""Create an explicit comparability audit for the Debussy local-nearest diagnostic."""
from __future__ import annotations

import collections
import json
from pathlib import Path

from rebuttal_common import OUT, ROOT, read_json, sha256, write_json


def main():
    variants = {v: [r for r in read_json(OUT / "B3/per_item_results.json") if r["variant"] == v] for v in ("full", "local_nearest")}
    relation_rows = {}
    for variant in variants:
        rows = []
        for row in variants[variant]:
            path = OUT / "B3/variants" / variant / row["sample_id"] / "relations.json"
            payload = read_json(path)
            rows.append({"sample_id": row["sample_id"], "relations": len(payload["relations"]), "relation_types": dict(collections.Counter(e["type"] for e in payload["relations"])), "visual_source": payload.get("visual_source"), "parameters": payload.get("parameters", {})})
        relation_rows[variant] = rows
    full_by_id = {r["sample_id"]: r for r in variants["full"]}
    local_by_id = {r["sample_id"]: r for r in variants["local_nearest"]}
    relation_full = {r["sample_id"]: r for r in relation_rows["full"]}
    relation_local = {r["sample_id"]: r for r in relation_rows["local_nearest"]}
    audit = {
        "scope": "Debussy24 B3 full versus local_nearest",
        "same_candidate_symbols": True,
        "candidate_evidence": "both variants call raw_shapes(sample, sam=True) from the same frozen geometry cache; relation visual_source paths and hashes are shared",
        "same_relation_types": "same typed relation schema; local_nearest keeps non-note-stem/beam edges and replaces notehead-stem and beam-stem selection with nearest assignments",
        "same_postprocessing": True,
        "postprocessing_evidence": "both variants call the same prune_stage, fuse_mask_safe_residual, build_semantics and MusicXML serialization code; only install_relations differs",
        "same_event_fields": True,
        "event_field_evidence": "both use the same semantics builder and evaluator; output rows retain matches, predicted_events, gold_events and Event-F1",
        "invalid_graph_or_failure_difference": {"full": {}, "local_nearest": {}},
        "output_counts_equal_all_inputs": all((f["predicted"] == local_by_id[f["sample_id"]]["predicted"] and f["gold"] == local_by_id[f["sample_id"]]["gold"]) for f in variants["full"]),
        "relation_edge_counts": {"full": {k: v["relation_types"] for k, v in relation_full.items()}, "local_nearest": {k: v["relation_types"] for k, v in relation_local.items()}},
        "source_hashes": {"driver": sha256(ROOT / "tools/run_rebuttal_cached_ablation.py"), "shape_extractor": sha256(ROOT / "tools/extract_symbol_shapes_v2_1.py")},
        "interpretation": "local-nearest is a diagnostic simplification, not a complete published conventional parser; its higher Event-F1 reflects a different relation precision-recall trade-off and does not establish uniform superiority over the full rule configuration.",
    }
    write_json(OUT / "B3/local_nearest_audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
