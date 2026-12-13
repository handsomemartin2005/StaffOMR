"""Score frozen Staff Query predictions with the external OMR-NED protocol."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET

from rebuttal_metrics import edit_counts, measure_onset_tokens, musicxml_element_events
from staff_query_data import ROOT, save
from staff_query_evaluate import score_xml
from staff_query_piano_structure import piano_system_xml
from staff_ten_per_dataset import MANIFEST, panel


def notation_score(paths):
    import converter21
    import musicdiff

    converter21.register()
    sys.setrecursionlimit(12000)
    try:
        result = musicdiff._diff_omr_ned_metrics(*paths, musicdiff.DetailLevel.Default)
        if result is None or not result.gt_numsyms or not result.pred_numsyms:
            raise ValueError("No readable reference or prediction symbols")
        return dict(ned=result.omr_ned, edits=result.omr_edit_distance,
                    reference_symbols=result.gt_numsyms, predicted_symbols=result.pred_numsyms,
                    edit_categories=result.edit_distances_dict)
    except Exception as error:
        return dict(error=f"{type(error).__name__}: {error}")


def evaluate(output_dir, methods, workers, *, piano_system=False, align_onsets=False, onset_checkpoint=None,
             beam_checkpoint=None, mark_tuplets=False, allow_baseline_drift=False):
    frozen = ROOT / "outputs/external_comparison_v1"
    report_path = output_dir / "report.json"
    report = json.loads(report_path.read_bytes())
    manifest_sha256 = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if report["manifest_sha256"] != manifest_sha256:
        raise ValueError("Prediction panel differs from the frozen manifest")
    missing = set(methods) - report["checkpoints"].keys()
    if missing:
        raise ValueError(f"Missing prediction variants: {sorted(missing)}")
    inputs = {(page["dataset"], page["page"], item["image_sha256"], item["reference_sha256"]): index
              for page in panel() for index, item in enumerate(page["items"])}
    with (frozen / "per_image.csv").open(encoding="utf-8-sig", newline="") as handle:
        comparison = {(row["id"], row["method"]): row for row in csv.DictReader(handle)}
    relations = None
    if onset_checkpoint is not None:
        from staff_query_onset_relations import OnsetRelations
        relations = OnsetRelations(onset_checkpoint)
    beams = None
    if beam_checkpoint is not None:
        from staff_query_beams import BeamRelations
        beams = BeamRelations(beam_checkpoint)
    output = output_dir / ("notation_tuplet_marks" if mark_tuplets else "notation_beams" if beams is not None else
                           "notation_learned_onsets" if relations is not None else
                           "notation_shared_onsets" if align_onsets else
                           "notation_piano_system" if piano_system else "notation")
    jobs = []
    details = []
    baseline_drift = []
    for item in json.loads((frozen / "manifest.json").read_bytes()):
        item_id, dataset, page = item["id"], item["dataset"], item["page"]
        if piano_system and dataset != "GrandStaff-LMX":
            continue
        index = inputs[dataset, page, item["image_sha256"], item["reference_sha256"]]
        row = comparison[item_id, "B1"]
        if not row["ref"]:
            continue
        reference = frozen / row["ref"]
        predictions = json.loads((output_dir / "predictions" / dataset / page / f"{index:02}.json").read_bytes())
        timing_reference = measure_onset_tokens(ET.parse(reference).getroot()) if piano_system else None
        for method in ("B1", *methods):
            destination = output / method / f"{item_id}.musicxml"
            destination.parent.mkdir(parents=True, exist_ok=True)
            tree = score_xml(predictions[method])
            if method == "B1":
                tree.write(destination, encoding="utf8", xml_declaration=True)
                if destination.read_bytes() != (frozen / row["pred"]).read_bytes():
                    if not allow_baseline_drift:
                        raise ValueError(f"Frozen B1 notation replay differs on {item_id}")
                    baseline_drift.append(item_id)
                if not piano_system:
                    continue
                destination = destination.parent.with_name("B1_piano_system") / destination.name
                destination.parent.mkdir(parents=True, exist_ok=True)
            if piano_system:
                before = Counter(musicxml_element_events(tree.getroot()))
                tree = piano_system_xml(ROOT / item["image"], predictions[method], tree,
                                        align_onsets=align_onsets, onset_relations=relations, beams=beams,
                                        mark_tuplets=mark_tuplets)
                after = Counter(musicxml_element_events(tree.getroot()))
                if before != after:
                    raise ValueError(f"Structure recovery changed event content on {item_id}")
            tree.write(destination, encoding="utf-8", xml_declaration=True)
            jobs.append((str(destination), str(reference)))
            detail = dict(id=item_id, page=page, dataset=dataset, method=destination.parent.name,
                          reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                          prediction_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
            if piano_system:
                detail["measure_onset"] = edit_counts(timing_reference, measure_onset_tokens(tree.getroot()))
                detail["measures"] = len(tree.findall("part/measure"))
                detail["reference_measures"] = len(ET.parse(reference).findall("part/measure"))
                zeus = comparison[item_id, "Zeus-GrandStaff"]
                detail["zeus_ned"] = float(zeus["ned"]) if zeus["ned_status"] == "ok" else None
            details.append(detail)
    grouped = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for detail, score in zip(details, pool.map(notation_score, jobs), strict=True):
            detail.update(score)
            grouped[detail["dataset"], detail["method"]].append(detail)
    scores = defaultdict(dict)
    for (dataset, method), rows in grouped.items():
        valid = [row for row in rows if "ned" in row]
        scores[dataset][method] = dict(scored=len(valid), inputs=len(rows),
                                      omr_ned=mean(row["ned"] for row in valid) if valid else None)
        categories = Counter()
        for row in valid:
            categories.update(row["edit_categories"])
        scores[dataset][method]["edit_categories"] = dict(categories)
        if piano_system:
            edits = sum(row["measure_onset"]["edit_cost"] for row in rows)
            tokens = sum(row["measure_onset"]["gold_tokens"] for row in rows)
            scores[dataset][method].update(onset_edits=edits, onset_reference_tokens=tokens)
    save(output / "report.json", dict(manifest_sha256=manifest_sha256,
         event_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
         musicdiff=version("musicdiff"), detail_level="Default", piano_system=piano_system,
         align_onsets=align_onsets,
         onset_checkpoint_sha256=(hashlib.sha256(onset_checkpoint.read_bytes()).hexdigest()
                                  if onset_checkpoint is not None else None),
         beam_checkpoint_sha256=(hashlib.sha256(beam_checkpoint.read_bytes()).hexdigest()
                                  if beam_checkpoint is not None else None),
         mark_tuplets=mark_tuplets,
         baseline_drift_items=baseline_drift,
         datasets=dict(scores), inputs=details))
    print(json.dumps(scores, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--piano-system", action="store_true", help="Recover shared measures on GrandStaff-LMX excerpts")
    parser.add_argument("--align-onsets", action="store_true", help="Decode a shared clock within each measure")
    parser.add_argument("--onset-checkpoint", type=Path, help="Use trained cross-staff relations to merge events")
    parser.add_argument("--beam-checkpoint", type=Path, help="Read beam links between events on a staff")
    parser.add_argument("--mark-tuplets", action="store_true", help="Write complete same-unit tuplet groups")
    parser.add_argument("--allow-baseline-drift", action="store_true",
                        help="Record archived-versus-live B1 notation differences and continue")
    args = parser.parse_args()
    if args.align_onsets and not args.piano_system:
        parser.error("--align-onsets requires --piano-system")
    if args.onset_checkpoint is not None and not args.align_onsets:
        parser.error("--onset-checkpoint requires --align-onsets")
    if args.beam_checkpoint is not None and not args.align_onsets:
        parser.error("--beam-checkpoint requires --align-onsets")
    if args.mark_tuplets and not args.align_onsets:
        parser.error("--mark-tuplets requires --align-onsets")
    evaluate(args.output_dir, args.methods, args.workers, piano_system=args.piano_system,
             align_onsets=args.align_onsets, onset_checkpoint=args.onset_checkpoint,
             beam_checkpoint=args.beam_checkpoint, mark_tuplets=args.mark_tuplets,
             allow_baseline_drift=args.allow_baseline_drift)
