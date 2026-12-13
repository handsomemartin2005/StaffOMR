from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from statistics import mean, median

from rebuttal_common import OUT, ROOT, read_json, record_state, relative, sha256, write_csv, write_json
from rebuttal_metrics import aggregate_counts, edit_counts, measure_onset_tokens, multiset_counts, musicxml_element_events, semantics_events, xml_root
from summarize_rebuttal_statistics import paired_bootstrap


def summarize_timing():
    path = OUT / "B6/per_run.json"
    if not path.exists() or read_json(OUT / "B6/state.json")["status"] != "completed":
        return
    rows = read_json(path)
    assert len(rows) == 36
    inputs = {i["item_id"]: i for i in read_json(OUT / "G0/evaluation_manifest.json")["items"]}
    per_item = []
    for item, configuration in sorted({(r["item_id"], r["configuration"]) for r in rows}):
        selected = [r for r in rows if (r["item_id"], r["configuration"]) == (item, configuration)]
        assert len(selected) == 3
        row = {"item_id": item, "configuration": configuration, "dataset": selected[0]["dataset"], "unit": selected[0]["unit"], "repetitions": 3}
        row.update({"image_width": inputs[item]["width"], "image_height": inputs[item]["height"], "image_megapixels": inputs[item]["width"] * inputs[item]["height"] / 1e6, "input_sha256": inputs[item]["image_sha256"]})
        for key in sorted({k for r in selected for k in r if k.endswith("_seconds")}):
            values = [r.get(key, 0) for r in selected]
            row[key] = mean(values)
            row[key + "_min"] = min(values)
            row[key + "_max"] = max(values)
        row["input_symbols"] = selected[0]["input_symbols"]
        row["peak_cuda_allocated_gib"] = max(r["peak_cuda_allocated_bytes"] for r in selected) / 2**30
        row["peak_process_rss_gib"] = max(r["peak_process_rss_bytes"] for r in selected) / 2**30
        row["repeat_counts_identical"] = len({(r["matches"], r["predicted"], r["gold"]) for r in selected}) == 1
        row.update({k: selected[0][k] for k in ("matches", "predicted", "gold", "event_f1")})
        per_item.append(row)
    summary = []
    for dataset in ("polish", "debussy"):
        for configuration in ("no_sam2", "with_sam2"):
            selected = [r for r in per_item if r["dataset"] == dataset and r["configuration"] == configuration]
            summary.append({"dataset": dataset, "configuration": configuration, "distinct_inputs": len(selected), "runs": len(selected) * 3,
                            "unit": selected[0]["unit"], "mean_seconds": mean(r["end_to_end_seconds"] for r in selected),
                            "median_input_mean_seconds": median(r["end_to_end_seconds"] for r in selected),
                            "min_input_mean_seconds": min(r["end_to_end_seconds"] for r in selected), "max_input_mean_seconds": max(r["end_to_end_seconds"] for r in selected),
                            "sam2_mean_seconds": mean(r["sam2_seconds"] for r in selected),
                            "peak_cuda_allocated_gib": max(r["peak_cuda_allocated_gib"] for r in selected),
                            "peak_process_rss_gib": max(r["peak_process_rss_gib"] for r in selected),
                            "probe_event_f1": aggregate_counts(selected)["f1"]})
    write_csv(OUT / "B6/per_input_summary.csv", per_item)
    write_json(OUT / "B6/per_input_summary.json", per_item)

    # Prompt-level instrumentation requested for the SAM2 cost comparison.
    # Each row is one fresh end-to-end run; per-symbol values divide the prompt
    # stage by the detector symbol count from that same run.  P95 is computed
    # over runs (not over input means) so the tail remains visible.
    def p95(values):
        values = sorted(float(v) for v in values)
        if not values:
            return None
        return values[max(0, int(0.95 * len(values) + 0.999999) - 1)]

    prompt_rows = []
    for row in rows:
        symbols = max(1, int(row.get("input_symbols", 0)))
        for prompt in ("box", "staff"):
            key = f"sam2_{prompt}_seconds"
            if key not in row:
                continue
            prompt_rows.append({
                "item_id": row["item_id"],
                "dataset": row["dataset"],
                "configuration": row["configuration"],
                "repeat": row["repeat"],
                "prompt": prompt,
                "symbols": symbols,
                "prompt_seconds": row[key],
                "seconds_per_symbol": row[key] / symbols,
                "peak_cuda_allocated_gib": row["peak_cuda_allocated_bytes"] / 2**30,
                "peak_cuda_reserved_gib": row["peak_cuda_reserved_bytes"] / 2**30,
            })
    prompt_summary = []
    for dataset in ("polish", "debussy"):
        for prompt in ("box", "staff"):
            selected = [r for r in prompt_rows if r["dataset"] == dataset and r["prompt"] == prompt]
            if not selected:
                continue
            prompt_summary.append({
                "dataset": dataset,
                "prompt": prompt,
                "runs": len(selected),
                "symbols_total": sum(r["symbols"] for r in selected),
                "mean_seconds": mean(r["prompt_seconds"] for r in selected),
                "p95_seconds": p95([r["prompt_seconds"] for r in selected]),
                "mean_seconds_per_symbol": mean(r["seconds_per_symbol"] for r in selected),
                "p95_seconds_per_symbol": p95([r["seconds_per_symbol"] for r in selected]),
                "peak_cuda_allocated_gib": max(r["peak_cuda_allocated_gib"] for r in selected),
                "peak_cuda_reserved_gib": max(r["peak_cuda_reserved_gib"] for r in selected),
            })
    write_csv(OUT / "B6/sam2_prompt_per_run.csv", prompt_rows)
    write_json(OUT / "B6/sam2_prompt_summary.json", {
        "scope": "36 fresh timing runs; prompt stages are box-only and staff-aware as recorded by B6",
        "p95_definition": "nearest-rank empirical 95th percentile over runs",
        "rows": prompt_summary,
    })
    frozen = {(r["item_id"], "with_sam2"): r for r in read_json(OUT / "B2/per_item_results.json") if r["method"] == "rigor" and r["dataset"] in {"polish", "debussy"}}
    for r in read_json(OUT / "B5/per_item_results.json"):
        if r["variant"] == "no_sam2":
            frozen[("debussy/" + r["sample_id"], "no_sam2")] = r
    agreement = []
    for row in per_item:
        key = (row["item_id"], row["configuration"])
        if key in frozen:
            previous = frozen[key]
            agreement.append({"item_id": row["item_id"], "configuration": row["configuration"],
                              "fresh_counts": [row[k] for k in ("matches", "predicted", "gold")],
                              "frozen_counts": [previous[k] for k in ("matches", "predicted", "gold")],
                              "identical": all(row[k] == previous[k] for k in ("matches", "predicted", "gold"))})
    write_json(OUT / "B6/probe_agreement.json", agreement)
    write_csv(OUT / "B6/summary.csv", summary)
    write_json(OUT / "B6/summary.json", {"aggregation": "average three repeats per input, then equal weight across three fixed inputs per dataset; probe accuracy does not replace 24-input main results", "memory_scope": "both configurations retain the same loaded detector, clef and SAM2 models; measured peak memory is not standalone no-SAM2 deployment memory", "results": summary})


def summarize_relations():
    path = OUT / "X1/test_predictions.csv"
    if not path.exists() or read_json(OUT / "X1/state.json")["status"] != "completed":
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    pages = [p for p in read_json(OUT / "X1/pages.json") if p["split"] == "test"]
    rows = []
    for p in pages:
        candidates = [r for r in pairs if r["page"] == p["page"]]
        for family in ("all", "note_stem", "note_beam", "note_ledger", "note_slur_tie"):
            selected = [r for r in candidates if family == "all" or r["family"] == family]
            gold = sum(p["gold_by_family"].values()) if family == "all" else p["gold_by_family"].get(family, 0)
            for method in ("rule", "learned"):
                rows.append({"item_id": p["page"], "writer": p["writer"], "family": family, "method": method, "matches": sum(int(r["label"]) * int(r[method]) for r in selected), "predicted": sum(int(r[method]) for r in selected), "gold": gold})
    comparisons = []
    for family in ("all", "note_stem", "note_beam", "note_ledger", "note_slur_tie"):
        left = [r for r in rows if r["family"] == family and r["method"] == "rule"]
        right = [r for r in rows if r["family"] == family and r["method"] == "learned"]
        comparisons.append({"family": family, "left": "rule", "right": "learned", "unit": "writer", **paired_bootstrap(left, right, lambda r: r["writer"])})
    write_csv(OUT / "X1/per_page_counts.csv", rows)
    write_csv(OUT / "X1/writer_bootstrap.csv", comparisons)
    write_json(OUT / "X1/writer_bootstrap.json", comparisons)


def summarize_extension():
    rp = OUT / "X2/rigor/per_run.json"
    if not rp.exists() or read_json(OUT / "X2/rigor/state.json")["status"] != "completed":
        return
    items = read_json(OUT / "X2/evaluation_manifest.json")["items"]
    rigor_execution = {r["item_id"]: r for r in read_json(rp)}
    rows = []
    for item in items:
        gold_root = xml_root(ROOT / item["gold"])
        gold = musicxml_element_events(gold_root)
        for method in ("rigor", "audiveris"):
            status = "success"
            if method == "rigor":
                execution = rigor_execution[item["item_id"]]
                status = execution.get("status", "success")
                if status == "pipeline_error":
                    predicted, tokens, sources = [], [], []
                else:
                    folder = OUT / "X2/rigor/runs/debussy" / item["sample_id"] / "with_sam2_1"
                    source = folder / "semantics.json"
                    predicted = semantics_events(source)
                    tokens = measure_onset_tokens(xml_root(folder / "score.musicxml"))
                    sources = [source]
            else:
                execution = read_json(OUT / "B1_ocr/raw/debussy" / item["sample_id"] / "status.json")
                status = execution["status"]
                sources = [ROOT / s["path"] for s in execution.get("outputs", [])]
                predicted, tokens = [], []
                for index, source in enumerate(sources):
                    root = xml_root(source)
                    predicted.extend(musicxml_element_events(root))
                    if index:
                        tokens.append("score_segment_boundary")
                    tokens.extend(measure_onset_tokens(root))
            counts = multiset_counts(gold, predicted)
            structural = edit_counts(measure_onset_tokens(gold_root), tokens)
            rows.append({"item_id": item["item_id"], "dataset": "debussy", "sample_id": item["sample_id"], "document_id": item["document_id"], "method": method,
                         "status": status, **counts, "event_f1": aggregate_counts([counts])["f1"],
                         "measure_onset_edit_cost": structural["edit_cost"], "measure_onset_gold_tokens": structural["gold_tokens"],
                         "sources": json.dumps([relative(p) for p in sources]), "source_sha256": json.dumps([sha256(p) for p in sources])})
    original = [r for r in read_json(OUT / "B2/per_item_results.json") if r["dataset"] == "debussy" and r["method"] in {"rigor", "audiveris"}]
    summaries, comparisons = [], []
    for scope, group in (("extension13", rows), ("original24", original), ("combined37", [*original, *rows])):
        for method in ("rigor", "audiveris"):
            selected = [r for r in group if r["method"] == method]
            assert len({r["document_id"] for r in selected}) == len(selected)
            summaries.append({"scope": scope, "method": method, "items": len(selected), **aggregate_counts(selected),
                              "measure_onset_error_percent": 100 * sum(r["measure_onset_edit_cost"] for r in selected) / sum(r["measure_onset_gold_tokens"] for r in selected),
                              "statuses": json.dumps(dict(Counter(r["status"] for r in selected)))})
        comparisons.append({"scope": scope, "left": "rigor", "right": "audiveris", **paired_bootstrap([r for r in group if r["method"] == "rigor"], [r for r in group if r["method"] == "audiveris"], lambda r: r["document_id"])})
    write_csv(OUT / "X2/per_item_results.csv", rows)
    write_json(OUT / "X2/per_item_results.json", rows)
    write_csv(OUT / "X2/summary.csv", summaries)
    write_json(OUT / "X2/summary.json", summaries)
    write_csv(OUT / "X2/bootstrap.csv", comparisons)
    write_json(OUT / "X2/bootstrap.json", comparisons)
    record_state("X2", "completed", additional_inputs=len(items), combined_documents=37, public_pool_documents=37, combined_systems=37, public_pool_systems=491, compared_methods=["rigor", "audiveris"])


def summarize_export_conditioned():
    """Check whether the observed modular margin is solely due to failed exports."""
    if not (OUT / "X2/per_item_results.json").exists():
        return
    original = [r for r in read_json(OUT / "B2/per_item_results.json") if r["dataset"] == "debussy" and r["method"] in {"rigor", "audiveris"}]
    extra = read_json(OUT / "X2/per_item_results.json")
    summaries = []
    subsets = {}
    for scope, group in (("original24", original), ("extension13", extra), ("combined37", original + extra)):
        valid = {m: {r["item_id"] for r in group if r["method"] == m and r["status"] in {"success", "empty_output"} and json.loads(r["sources"])} for m in ("rigor", "audiveris")}
        common = valid["rigor"] & valid["audiveris"]
        subsets[scope] = sorted(common)
        left = [r for r in group if r["method"] == "rigor" and r["item_id"] in common]
        right = [r for r in group if r["method"] == "audiveris" and r["item_id"] in common]
        if common:
            summaries.append({"scope": scope, "inputs": len(common), "rigor_f1": aggregate_counts(left)["f1"], "audiveris_f1": aggregate_counts(right)["f1"],
                              **paired_bootstrap(left, right, lambda r: r["document_id"])})
    write_csv(OUT / "B1_ocr/export_conditioned_comparison.csv", summaries)
    write_json(OUT / "B1_ocr/export_conditioned_comparison.json", {"protocol": "Post-hoc diagnostic restricted to the same inputs with parseable output from both systems. Empty-but-parseable exports remain included. This diagnoses export failures and does not replace the full-manifest main comparison.", "input_ids": subsets, "results": summaries})


if __name__ == "__main__":
    summarize_timing()
    summarize_relations()
    summarize_extension()
    summarize_export_conditioned()
