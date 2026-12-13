"""Compare both recorded Audiveris environments on every frozen input."""
from __future__ import annotations

import json
from collections import Counter

from rebuttal_common import OUT, ROOT, read_json, relative, sha256, write_csv, write_json
from rebuttal_metrics import aggregate_counts, kern_events, multiset_counts, musicxml_element_events, xml_root


def main():
    items = read_json(OUT / "B1_ocr/evaluation_manifest.json")["items"]
    execution = read_json(OUT / "B1_ocr/all_execution_summary.json")
    assert len(items) == len(execution["rows"]) == 61
    rows = []
    for item in items:
        group = "extension13" if item["sample_id"].startswith("extension_") else item["dataset"] + "24"
        if item["dataset"] == "polish":
            gold = kern_events((ROOT / item["gold"]).read_text(encoding="utf-8"), grace_zero=True)[0]
        else:
            gold = musicxml_element_events(xml_root(ROOT / item["gold"]))
        for environment in ("without_ocr_language", "default_english_ocr"):
            job = "B1_ocr" if environment == "default_english_ocr" else "X2/audiveris" if group == "extension13" else "B1"
            status_path = OUT / job / "raw" / item["item_id"] / "status.json"
            run = read_json(status_path)
            assert run["input_sha256"] == item["image_sha256"]
            sources = [ROOT / s["path"] for s in run.get("outputs", [])]
            predicted = [e for path in sources for e in musicxml_element_events(xml_root(path))]
            counts = multiset_counts(gold, predicted)
            log = status_path.with_name("console.log").read_text(encoding="utf-8")
            rows.append({"item_id": item["item_id"], "scope": group, "environment": environment,
                         "status": run["status"], **counts, "f1": aggregate_counts([counts])["f1"],
                         "ocr_language_missing": "No installed OCR languages" in log,
                         "status_source": relative(status_path), "status_sha256": sha256(status_path),
                         "sources": json.dumps([relative(p) for p in sources]),
                         "source_sha256": json.dumps([sha256(p) for p in sources])})
    summary = []
    for scope in ("polish24", "debussy24", "extension13", "combined_debussy37"):
        for environment in ("without_ocr_language", "default_english_ocr"):
            group = [r for r in rows if r["environment"] == environment and (r["scope"] in {"debussy24", "extension13"} if scope == "combined_debussy37" else r["scope"] == scope)]
            summary.append({"scope": scope, "environment": environment, "items": len(group),
                            **aggregate_counts(group), "statuses": dict(Counter(r["status"] for r in group))})
    differences = []
    for item in items:
        old, new = [r for r in rows if r["item_id"] == item["item_id"]]
        differences.append({"item_id": item["item_id"], "same_event_counts": all(old[k] == new[k] for k in ("matches", "predicted", "gold")),
                            "previous_status": old["status"], "final_status": new["status"],
                            "previous_f1": old["f1"], "final_f1": new["f1"]})
    assert not any(r["ocr_language_missing"] for r in rows if r["environment"] == "default_english_ocr")
    write_csv(OUT / "B1_ocr/dependency_comparison_per_item.csv", rows)
    write_json(OUT / "B1_ocr/dependency_comparison_per_item.json", rows)
    write_csv(OUT / "B1_ocr/dependency_comparison_summary.csv", summary)
    write_json(OUT / "B1_ocr/dependency_comparison_summary.json", summary)
    write_csv(OUT / "B1_ocr/dependency_differences.csv", differences)
    write_json(OUT / "B1_ocr/dependency_audit.json", {"items": 61, "same_event_count_items": sum(r["same_event_counts"] for r in differences),
               "final_environment": "default_english_ocr", "language_model": execution["protocol"]["ocr"],
               "selection": "dependency completion; all inputs rerun, no score-based configuration selection",
               "policy": "use the OCR-enabled run for final tables; preserve and report the earlier run separately"})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
