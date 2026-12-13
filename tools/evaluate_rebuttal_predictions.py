from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from rebuttal_common import OUT, ROOT, manifest, read_json, record_state, relative, sha256, write_csv, write_json
from rebuttal_metrics import aggregate_counts, edit_counts, export_semantics, kern_events, kern_to_xml, lmx_to_xml, measure_onset_tokens, multiset_counts, musicxml_element_events, semantics_events, xml_root


def saved_lines(path: Path, count: int) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != count:
        raise ValueError(f"Expected {count} predictions, got {len(lines)}: {path}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="polish,debussy,olimpic")
    parser.add_argument("--include-audiveris", action="store_true")
    parser.add_argument("--audiveris-job", default="B1_ocr", help="Audiveris output job; B1_ocr includes its default OCR dependency, B1 preserves the earlier run")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    datasets = set(args.datasets.split(","))
    rows = []
    conversion_rows = []
    record_state("B2", "running", datasets=sorted(datasets))
    unified = ROOT / "outputs/ijcv_repro/unified_transfer_olimpic_test200"
    zeus = {
        "polish": saved_lines(ROOT / "outputs/ijcv_repro/zeus_grandstaff_on_polish_test24/polish_test24_image_only-test.predicted.lmx", 24),
        "debussy": saved_lines(ROOT / "outputs/ijcv_repro/zeus_grandstaff_on_debussy_transfer24/debussy-omr-transfer24-test.predicted.lmx", 24),
        "olimpic": saved_lines(unified / "zeus.predicted.lmx", 200),
    }
    staff_olimpic = saved_lines(unified / "staff.predicted.lmx", 200)
    selected = [item for item in manifest() if item["dataset"] in datasets]
    if args.limit is not None:
        selected = selected[:args.limit]
    gold_ready = {}
    for item in selected:
        dataset, sample = item["dataset"], item["sample_id"]
        index = int(sample.split("_")[1] if dataset != "olimpic" else sample.split("_")[2])
        item_out = OUT / "B2/adapted" / dataset / sample
        item_out.mkdir(parents=True, exist_ok=True)
        gt_path = ROOT / item["gold"]
        gold_xml = None
        if dataset == "polish":
            gold, skipped = kern_events(gt_path.read_text(encoding="utf-8"))
            try:
                gold_xml = kern_to_xml(gt_path.read_text(encoding="utf-8"))
                gold_ready[item["item_id"]] = "success"
            except Exception as exc:
                gold_ready[item["item_id"]] = f"{type(exc).__name__}: {exc}"
        else:
            gold_xml = xml_root(gt_path)
            gold = musicxml_element_events(gold_xml)
            gold_ready[item["item_id"]] = "success"
        if gold_xml is not None:
            ET.ElementTree(gold_xml).write(item_out / "reference.musicxml", encoding="utf-8", xml_declaration=True)
        for method in (["rigor", "smt", "zeus", "audiveris"] if args.include_audiveris and dataset != "olimpic" else ["rigor", "smt", "zeus"]):
            pred_xml = None
            pred_segments = []
            events = []
            sources = []
            status = "success"
            structure_status = "success"
            error = ""
            parse_skipped = {}
            try:
                if method == "rigor" and dataset in {"polish", "debussy"}:
                    source = ROOT / (f"outputs/ijcv_dwd_dataset_runs/polish_{sample.replace('_','')}_v2_1_sam2_neural_clef_roi_rl_balance_test24/semantics/semantics_v2_1.json" if dataset == "polish" else f"outputs/sam2_staff_aware_probe_support_filter/{sample}/semantics/semantics_v2_1.json")
                    sources = [relative(source)]
                    events = semantics_events(source)
                    pred_xml = export_semantics(source)
                elif method in {"rigor", "zeus"}:
                    text = staff_olimpic[index] if method == "rigor" else zeus[dataset][index]
                    sources = [f"native_lmx:{method}/{dataset}/line_{index+1}"]
                    pred_xml = lmx_to_xml(text)
                    events = musicxml_element_events(pred_xml, implicit_rest=False)
                elif method == "smt":
                    source = ROOT / {
                        "polish": f"outputs/ijcv_repro/smt_fp_grandstaff_polish_test24/predictions/{sample}.bekern.txt",
                        "debussy": f"outputs/ijcv_repro/smt_fp_grandstaff_debussy_transfer24/{sample}.bekern.txt",
                        "olimpic": f"outputs/ijcv_repro/smt_fp_grandstaff_olimpic_test200_raw/predictions/{sample}.bekern.txt",
                    }[dataset]
                    sources = [relative(source)]
                    text = source.read_text(encoding="utf-8")
                    events, parse_skipped = kern_events(text)
                    try:
                        pred_xml = kern_to_xml(text)
                    except Exception as exc:
                        structure_status = "conversion_failure"
                        error = f"{type(exc).__name__}: {exc}"
                else:
                    source = OUT / args.audiveris_job / "raw" / dataset / sample / "status.json"
                    if not source.exists():
                        status = "not_attempted"
                        structure_status = "not_attempted"
                    else:
                        run = read_json(source)
                        status = run["status"]
                        if status in {"success", "empty_output"}:
                            exported = run.get("outputs", [])
                            if not exported:
                                raise ValueError("Successful run has no exported scores")
                            sources = [entry["path"] for entry in exported]
                            pred_segments = [xml_root(ROOT / entry) for entry in sources]
                            events = [event for root in pred_segments for event in musicxml_element_events(root)]
                            pred_xml = pred_segments[0]
                        else:
                            structure_status = status
                if status == "success" and not events:
                    status = "empty_output"
                if pred_xml is not None:
                    ET.ElementTree(pred_xml).write(item_out / f"{method}.musicxml", encoding="utf-8", xml_declaration=True)
                    for segment_index, segment in enumerate(pred_segments[1:], 2):
                        ET.ElementTree(segment).write(item_out / f"{method}.segment{segment_index}.musicxml", encoding="utf-8", xml_declaration=True)
            except Exception as exc:
                status = "missing_prediction" if isinstance(exc, FileNotFoundError) else "conversion_failure"
                structure_status = status
                error = f"{type(exc).__name__}: {exc}"
            counts = multiset_counts(gold, events)
            row = {"item_id": item["item_id"], "dataset": dataset, "sample_id": sample, "document_id": item["document_id"], "method": method, "status": status, "structure_status": structure_status, **counts, "sources": json.dumps(sources), "conversion_error": error, "skipped_atoms": json.dumps(parse_skipped)}
            row.update({f"event_{k}": v for k, v in aggregate_counts([counts]).items() if k in {"precision", "recall", "f1"}})
            for projection in ("pitch", "duration"):
                row[f"{projection}_f1"] = aggregate_counts([multiset_counts(gold, events, projection)])["f1"]
            if gold_xml is not None and status != "not_attempted":
                predicted_tokens = []
                for segment_index, segment in enumerate(pred_segments or ([pred_xml] if pred_xml is not None else [])):
                    if segment_index:
                        predicted_tokens.append("score_segment_boundary")
                    predicted_tokens.extend(measure_onset_tokens(segment))
                structural = edit_counts(measure_onset_tokens(gold_xml), predicted_tokens)
                row.update({f"measure_onset_{key}": value for key, value in structural.items()})
            else:
                row["structure_reference_status"] = gold_ready[item["item_id"]]
            rows.append(row)
            conversion_rows.append({"item_id": item["item_id"], "method": method, "structure_status": structure_status, "error": error})
        write_csv(OUT / "B2/per_item_results.csv", rows)
        print(f"{item['item_id']} evaluated", flush=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["method"])].append(row)
    summaries = []
    for (dataset, method), group in grouped.items():
        scored = [x for x in group if x["status"] != "not_attempted"]
        summary = {"dataset": dataset, "method": method, "items_in_manifest": len(group), "items_attempted": len(scored), "complete_coverage": len(scored) == len(group), **aggregate_counts(scored), "macro_f1": sum(x["event_f1"] for x in scored)/len(scored) if scored else None, "statuses": dict(Counter(x["status"] for x in group)), "structure_statuses": dict(Counter(x["structure_status"] for x in group))}
        structure_rows = [x for x in scored if "measure_onset_edit_cost" in x]
        denominator = sum(x["measure_onset_gold_tokens"] for x in structure_rows)
        summary["measure_onset_error_percent"] = 100 * sum(x["measure_onset_edit_cost"] for x in structure_rows)/denominator if denominator else None
        summary["structure_reference_items"] = len(structure_rows)
        summaries.append(summary)
    write_json(OUT / "B2/summary.json", {"scope": "content plus measure/onset ordering; voice/staff identity not evaluated by the added metric", "summaries": summaries, "gold_conversion_status": gold_ready})
    write_csv(OUT / "B2/summary.csv", summaries)
    write_csv(OUT / "A2/conversion_audit.csv", conversion_rows)
    write_json(OUT / "B2/per_item_results.json", rows)
    record_state("B2", "metrics_computed", items=len(selected), rows=len(rows), domain_breakdown="pending_metadata", official_olimpic_metrics="pending_integration")
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
