from __future__ import annotations

import csv
import json
from pathlib import Path

from rebuttal_metrics import aggregate_counts, edit_counts, export_semantics, kern_to_xml, measure_onset_tokens, musicxml_element_events, multiset_counts, xml_root


ROOT = Path(__file__).resolve().parents[1]
GT_ROOT = ROOT / "data/ijcv_samples/polish-scores-test24"
RUN_ROOT = ROOT / "outputs/ijcv_dwd_dataset_runs"
TUNED_ROOT = ROOT / "outputs/tuning_20261025/polish_official_scan/final_polish24_cap4_xtol22_nd1p35_be0p55"
OUT = ROOT / "outputs/tuning_20261025/polish_official_scan/official_event_confirmation"


def baseline_semantics(sample: str) -> Path:
    return RUN_ROOT / f"polish_{sample.replace('_', '')}_v2_1_sam2_neural_clef_roi_rl_balance_test24" / "semantics/semantics_v2_1.json"


def score_one(sample: str, gold_root, prediction_root: Path, method: str) -> dict:
    gold_xml = kern_to_xml((gold_root / f"{sample}.ekern.txt").read_text(encoding="utf-8"))
    pred_xml = export_semantics(prediction_root) if prediction_root.suffix == ".json" else xml_root(prediction_root)
    gold_events = musicxml_element_events(gold_xml)
    pred_events = musicxml_element_events(pred_xml)
    counts = multiset_counts(gold_events, pred_events)
    structural = edit_counts(measure_onset_tokens(gold_xml), measure_onset_tokens(pred_xml))
    return {"sample": sample, "method": method, **counts, **aggregate_counts([counts]), "measure_onset_edit_cost": structural["edit_cost"], "measure_onset_gold_tokens": structural["gold_tokens"], "measure_onset_error_percent": structural["error_percent"], "prediction": str(prediction_root)}


def main() -> None:
    rows = []
    for index in range(24):
        sample = f"test_{index:04d}"
        rows.append(score_one(sample, GT_ROOT, baseline_semantics(sample), "submitted_balanced_default"))
        rows.append(score_one(sample, GT_ROOT, TUNED_ROOT / sample / "score.musicxml", "polish_cap4_xtol22_be0p55"))
    summaries = []
    for method in ("submitted_balanced_default", "polish_cap4_xtol22_be0p55"):
        group = [row for row in rows if row["method"] == method]
        pooled = aggregate_counts(group)
        denominator = sum(row["measure_onset_gold_tokens"] for row in group)
        summaries.append({"method": method, "items": len(group), **pooled, "macro_f1": sum(row["f1"] for row in group) / len(group), "measure_onset_error_percent": 100 * sum(row["measure_onset_edit_cost"] for row in group) / denominator if denominator else None})
    payload = {"protocol": "Official MusicXML event projection: Polish eKern GT converted with the same kern_to_xml adapter; baseline and selected tuned outputs scored on all 24 frozen pages.", "summaries": summaries, "per_item": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["method", "items", "matches", "predicted_events", "gold_events", "precision", "recall", "f1", "macro_f1", "measure_onset_error_percent"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in summaries: writer.writerow({field: row.get(field) for field in fields})
    print(json.dumps({"summaries": summaries}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
