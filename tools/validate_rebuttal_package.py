"""Validate the final evidence tables against their per-input counts and manifests."""
from __future__ import annotations

import csv
import json
from collections import Counter
from math import isclose

from rebuttal_common import OUT, ROOT, read_json, sha256, write_json
from rebuttal_metrics import aggregate_counts


def main():
    checks = []
    def check(condition, label):
        assert condition, label
        checks.append(label)
    items = read_json(OUT / "G0/evaluation_manifest.json")["items"]
    rows = read_json(OUT / "B2/per_item_results.json")
    expected = {(i["item_id"], m) for i in items for m in (("rigor", "smt", "zeus") if i["dataset"] == "olimpic" else ("rigor", "smt", "zeus", "audiveris"))}
    check(len(rows) == len(expected) == 792 and {(r["item_id"], r["method"]) for r in rows} == expected, "all original manifest/method combinations present exactly once")
    for item in items:
        selected = [r for r in rows if r["item_id"] == item["item_id"]]
        check(len({r["gold"] for r in selected}) == 1, f"shared gold denominator: {item['item_id']}")
    check(all(sha256(ROOT / i["image"]) == i["image_sha256"] and sha256(ROOT / i["gold"]) == i["gold_sha256"] for i in items), "original 248 image/gold hashes unchanged")
    sources = {}
    for row in rows:
        for path, digest in json.loads(row["source_sha256"]).items():
            if path in sources:
                check(sources[path] == digest, f"consistent prediction identity: {path}")
            sources[path] = digest
    check(all(sha256(ROOT / path) == digest for path, digest in sources.items()), "all original prediction-source hashes match their scored versions")
    check(all(r["measure_onset_edit_cost"] == r["measure_onset_gold_tokens"] for r in rows if r["method"] == "audiveris" and not json.loads(r["sources"])), "unavailable Audiveris exports retain full structural reference cost")
    with (OUT / "B2/summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        summaries = list(csv.DictReader(stream))
    for s in summaries:
        recomputed = aggregate_counts([r for r in rows if r["dataset"] == s["dataset"] and r["method"] == s["method"]])
        check(isclose(recomputed["f1"], float(s["f1"]), abs_tol=1e-10), f"main aggregate reconstructs: {s['dataset']}/{s['method']}")
    full = {r["sample_id"]: (r["matches"], r["predicted"], r["gold"]) for r in rows if r["dataset"] == "debussy" and r["method"] == "rigor"}
    check(tuple(map(sum, zip(*full.values()))) == (269, 3613, 2375), "submitted Debussy 8.985 counts retained")
    for job, nvariants in (("B3", 7), ("B4", 13), ("B5", 6)):
        data = read_json(OUT / job / "per_item_results.json")
        check(len(data) == 24 * nvariants and set(Counter(r["variant"] for r in data).values()) == {24}, f"complete {job} matrix")
        check(len({(r["sample_id"], r["variant"]) for r in data}) == len(data) and {r["sample_id"] for r in data} == set(full), f"{job} has distinct frozen input/variant pairs")
        check(all(full[r["sample_id"]] == (r["matches"], r["predicted"], r["gold"]) for r in data if r["variant"] == "full"), f"{job} full reproduces submitted configuration per input")
    canonical = read_json(OUT / "A2/canonical_grace_per_item.json")
    lookup = {(r["item_id"], r["method"]): r for r in rows}
    check(len(canonical) == len(rows), "grace-policy sensitivity retains all inputs/methods")
    check(all((r["predicted"], r["gold"]) == (lookup[(r["item_id"],r["method"])]["predicted"],lookup[(r["item_id"],r["method"])]["gold"]) for r in canonical), "grace policy does not remove event instances")
    with (OUT / "Z0/main_comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        final_table = list(csv.DictReader(stream))
    for row in final_table:
        expected_f1 = aggregate_counts([r for r in canonical if r["dataset"] == row["dataset"] and r["method"] == row["method"]])["f1"]
        check(isclose(float(row["f1"]), expected_f1, abs_tol=1e-10), f"final harmonized table reconstructs: {row['dataset']}/{row['method']}")
    official = read_json(OUT / "B2/olimpic_official_per_item.json")
    check(len(official) == 600 and set(Counter(r["method"] for r in official).values()) == {200}, "same 200 inputs for all three official metric rows")
    check(all((r["matches"], r["predicted"], r["gold"]) == tuple(lookup[(r["item_id"], r["method"])][k] for k in ("matches", "predicted", "gold")) for r in official), "official metric rows and current main evaluation retain identical event counts")
    check("original ZSS" in read_json(OUT / "B2/olimpic_official_summary.json")["implementation"], "final TEDn uses official original ZSS")
    check(len(read_json(OUT / "B1/all_execution_summary.json")["rows"]) == 48, "Audiveris attempted all original48")
    ocr = read_json(OUT / "B1_ocr/all_execution_summary.json")
    check(len(ocr["rows"]) == 61 and all(r["status"] != "running" for r in ocr["rows"]), "Audiveris with default OCR attempted all original48 and extension13")
    check("eng.traineddata" in ocr["protocol"]["ocr"]["language_models"], "Audiveris English OCR model identity recorded")
    check(all(sha256(ROOT / ocr["protocol"]["ocr"]["directory"] / name) == digest for name, digest in ocr["protocol"]["ocr"]["language_models"].items()), "OCR language model hashes match the final run")
    check(all("No installed OCR languages" not in (OUT / "B1_ocr/raw" / r["item_id"] / "console.log").read_text(encoding="utf-8") for r in ocr["rows"]), "all61 final baseline logs confirm OCR language availability")
    timing = read_json(OUT / "B6/per_run.json")
    check(len(timing) == 36 and len({(r["item_id"],r["configuration"],r["repeat"]) for r in timing}) == 36, "36 distinct actual timing runs")
    check(set(Counter((r["item_id"],r["configuration"]) for r in timing).values()) == {3}, "three timing repetitions per input/configuration")
    probes = read_json(OUT / "B6/per_input_summary.json")
    check(len(probes) == 12 and all(r["repeat_counts_identical"] for r in probes), "all timing repetitions reproduce event counts")
    check(all(r["end_to_end_seconds"] > 0 and r["detector_seconds"] > 0 and r["sam2_seconds"] >= 0 for r in timing), "fresh timed stages recorded")
    agreement = read_json(OUT / "B6/probe_agreement.json")
    check(len(agreement) == 9 and all(r["identical"] for r in agreement), "fresh timing probes reproduce all nine available frozen configurations")
    learned = read_json(OUT / "X1/summary.json")
    check(len(learned["results"]) == 10 and len(read_json(OUT / "X1/training_history.json")) == 10, "shared-family learned comparison completed fixed10 epochs")
    check(sha256(OUT / "X1/best.pt") == learned["checkpoint_sha256"], "learned checkpoint identity recorded")
    extension = read_json(OUT / "X2/evaluation_manifest.json")["items"]
    xr = read_json(OUT / "X2/per_item_results.json")
    check(len(extension) == 13 and len(xr) == 26, "complete13-input two-method extension")
    check({(r["item_id"], r["method"]) for r in xr} == {(i["item_id"], m) for i in extension for m in ("rigor", "audiveris")}, "extension covers each frozen input/method pair exactly once")
    for item in extension:
        check(len({r["gold"] for r in xr if r["item_id"] == item["item_id"]}) == 1, f"extension shared gold denominator: {item['item_id']}")
    original_docs = {i["document_id"] for i in items if i["dataset"] == "debussy"}
    new_docs = {i["document_id"] for i in extension}
    check(not original_docs & new_docs and len(original_docs | new_docs) == 37, "extension covers all13 previously unrepresented documents")
    check(all(sha256(ROOT / i["image"]) == i["image_sha256"] and sha256(ROOT / i["gold"]) == i["gold_sha256"] for i in extension), "extension inputs unchanged after freeze")
    check(all(sha256(ROOT / path) == digest for row in xr for path, digest in zip(json.loads(row["sources"]), json.loads(row["source_sha256"]))), "extension prediction hashes match scored versions")
    for s in read_json(OUT / "X2/summary.json"):
        original = [r for r in rows if r["dataset"] == "debussy" and r["method"] == s["method"]]
        extra = [r for r in xr if r["method"] == s["method"]]
        selected = original if s["scope"] == "original24" else extra if s["scope"] == "extension13" else original + extra
        check(isclose(s["f1"], aggregate_counts(selected)["f1"], abs_tol=1e-10), f"extension aggregate reconstructs: {s['scope']}/{s['method']}")
    docs = ROOT / "paper/aaai27/rebuttal"
    report = (docs / "evidence_report_20261025.md").read_text(encoding="utf-8")
    ledger = (docs / "reviewer_evidence_ledger_20261025.md").read_text(encoding="utf-8")
    check("运行尚未汇总" not in report and "<!-- measured runtime and extension -->" in ledger, "final report and response ledger include completed timing and extension")
    tests = read_json(OUT / "Z0/unit_test_result.json")
    check(tests["exit_code"] == 0 and "15 passed" in tests["summary"], "recorded representation and exporter tests passed")
    write_json(OUT / "Z0/validation.json", {"status": "passed", "checks": len(checks), "details": checks, "unit_tests": tests})
    print(f"Final package validation: {len(checks)} checks passed")


if __name__ == "__main__":
    main()
