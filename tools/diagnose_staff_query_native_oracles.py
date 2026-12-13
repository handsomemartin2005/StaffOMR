"""Compute per-image event-multiset ceilings without assuming coordinate correspondences."""
import argparse
import csv
import hashlib
import json
import runpy
import sys
from collections import Counter, defaultdict
from pathlib import Path

from evaluate_staff_query_b1 import event_token
from staff_query_b1_refiner import REFINER_DIR
from staff_query_data import ROOT, save
from staff_ten_per_dataset import MANIFEST, panel

METHODS = ("B1", "grandstaff_tuplet_group", "grandstaff_native_accidental",
           "grandstaff_duration_joint_control", "grandstaff_duration_joint_base",
           "grandstaff_staff_context_events", "grandstaff_staff_context_native_heat",
           "grandstaff_staff_context_jitter", "grandstaff_staff_context_jitter_tuplet_replay",
           "grandstaff_staff_context_native_spans", "grandstaff_staff_context_rendered_span_control",
           "grandstaff_staff_context_native_spans_pitch",
           "grandstaff_staff_context_native_spans_pitch_calibrated",
           "grandstaff_staff_context_evidence_spans_pitch", "grandstaff_staff_context_parallel_spans_pitch",
           "grandstaff_staff_context_rhythm_residual")
METHODS += ("grandstaff_staff_context_jitter_state_native_spans_pitch",
            "grandstaff_staff_context_jitter_state_proposals_spans_pitch",
            "grandstaff_staff_context_onset_state_native_spans_pitch")


def ceilings(gold, prediction):
    def project(events, label):
        counts = Counter()
        for (pitch, duration), count in events.items():
            counts[label(pitch, duration)] += count
        return counts

    kind = lambda pitch, duration: pitch == "R"
    rhythm = lambda pitch, duration: (kind(pitch, duration), duration)
    projections = {"pitch_only": rhythm, "duration_only": lambda pitch, duration: pitch,
                   "pitch_and_duration": kind}
    return {"observed": (gold & prediction).total(),
            **{name: (project(gold, label) & project(prediction, label)).total()
               for name, label in projections.items()}}


def main(output_dir=REFINER_DIR):
    comparison = ROOT / "outputs/external_comparison_v1"
    sys.path.insert(0, str(comparison))
    read = runpy.run_path(str(comparison / "score.py"))["read"]
    with (comparison / "per_image.csv").open(encoding="utf-8-sig", newline="") as handle:
        baseline = {row["id"]: row for row in csv.DictReader(handle) if row["method"] == "B1"}
    report_path = output_dir / "report.json"
    report = json.loads(report_path.read_bytes())
    external_scores = report["external_protocol"]["GrandStaff-LMX"]
    methods = [method for method in METHODS if method in external_scores]
    manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if report["manifest_sha256"] != manifest_hash:
        raise ValueError("Prediction report does not match the fixed panel")
    frozen = {(page["dataset"], page["page"]): page["items"] for page in panel()}
    totals = defaultdict(Counter)
    pages = {}
    for item in json.loads((comparison / "manifest.json").read_bytes()):
        if item["dataset"] != "GrandStaff-LMX":
            continue
        name = item["page"]
        candidates = frozen[item["dataset"], name]
        index = next(i for i, candidate in enumerate(candidates)
                     if all(candidate[key] == item[key] for key in ("image_sha256", "reference_sha256")))
        path = output_dir / "predictions" / item["dataset"] / name / f"{index:02}.json"
        versions = json.loads(path.read_bytes())
        gold, _ = read(comparison / baseline[item["id"]]["ref"])
        pages[name] = {}
        for method in methods:
            prediction = Counter(event_token(event["pitch"], event["duration"]) for event in versions[method])
            scores = dict(gold=gold.total(), predicted=prediction.total(), **ceilings(gold, prediction))
            pages[name][method] = scores
            totals[method].update(scores)
    result = {}
    for method, counts in totals.items():
        external = external_scores[method]
        if any(counts[local] != external[official] for local, official in
               (("gold", "gold"), ("predicted", "predicted"), ("observed", "joint"))):
            raise ValueError(f"Replayed scores diverge for {method}")
        denominator = counts["gold"] + counts["predicted"]
        result[method] = {**counts, "event_f1": {name: 200*counts[name]/denominator
                                               for name in ("observed", "pitch_only", "duration_only", "pitch_and_duration")}}
    save(output_dir / "native_oracle_audit.json",
         dict(manifest_sha256=manifest_hash, comparison_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
              protocol="Per-image event multisets, arbitrary pitch or duration replacement, fixed count and note/rest kind. "
                       "Correspondence ignores coordinates and onset order.",
              dataset="GrandStaff-LMX", pages=pages, aggregate=result))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REFINER_DIR)
    main(parser.parse_args().output_dir)
