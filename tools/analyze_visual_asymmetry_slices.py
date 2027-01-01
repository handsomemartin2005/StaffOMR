"""Audit encoder sensitivity by explicit notation cues on matched notes."""
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
import csv
import hashlib
import json

from acl_cohorts import D, ROOT, load, save, sha
from score_folds import token
from summarize_eventnet_dual import TEST, write
from eventnet_dual_panels import rows as panel_rows


BASE = D / "eventnet_dual" / "binding"
OUT = ROOT / "outputs" / "visual_asymmetry_experiments"
ARMS = ("cnn_cnn", "swap", "dual", "modern_modern")
PANEL_ORDER = {panel: index for index, panel in enumerate(TEST)}


def notation_cues(reference_path):
    root = ET.parse(reference_path).getroot()
    notes = [note for measure in root.find("part").findall("measure")
             for note in measure.findall("note")]
    return {
        ordinal: {
            "accidental": int(note.find("accidental") is not None),
            "beam": int(bool(note.findall("beam"))),
            "dot": int(bool(note.findall("dot"))),
        }
        for ordinal, note in enumerate(notes, 1)
    }


def add(counts, arm, cue, attribute, correct):
    counts[arm, cue, attribute]["n"] += 1
    counts[arm, cue, attribute]["correct"] += int(correct)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    page_rows = []
    protocol = load(BASE / "protocol.json")
    references = BASE / "reference"
    for panel in TEST:
        rows = load(references / f"{panel}.json")
        assignments = load(BASE / panel / "matches.json")
        predictions = {arm: load(BASE / panel / f"{arm}.json") for arm in ARMS}
        manifest_rows = {row["id"]: row for row in panel_rows()}
        for sample_id, reference in rows.items():
            source = ROOT / manifest_rows[sample_id]["reference"]
            cues = notation_cues(source)
            mapping = dict(assignments[sample_id])
            for arm in ARMS:
                pred = predictions[arm][sample_id]
                for ref_index, pred_index in mapping.items():
                    item = reference["items"][ref_index]
                    ordinal = item[6]
                    cue = cues[ordinal]
                    pitch, duration = token(*pred[int(pred_index)][3:5])
                    pitch_ok = str(pitch) == item[3]
                    duration_ok = str(duration) == item[4]
                    labels = {
                        "pitch_all": ("all", "pitch", pitch_ok),
                        "pitch_accidental": ("explicit_accidental", "pitch", pitch_ok),
                        "pitch_no_accidental": ("no_explicit_accidental", "pitch", pitch_ok),
                        "duration_all": ("all", "duration", duration_ok),
                        "duration_beam": ("beamed", "duration", duration_ok),
                        "duration_no_beam": ("unbeamed", "duration", duration_ok),
                        "duration_dot": ("dotted", "duration", duration_ok),
                        "duration_no_dot": ("undotted", "duration", duration_ok),
                        "duration_beam_or_dot": ("beam_or_dot", "duration", duration_ok),
                        "duration_no_beam_or_dot": ("neither", "duration", duration_ok),
                        "duration_beam_and_dot": ("beam_and_dot", "duration", duration_ok),
                    }
                    for name, (group, attribute, correct) in labels.items():
                        enabled = {
                            "pitch_accidental": cue["accidental"],
                            "pitch_no_accidental": not cue["accidental"],
                            "duration_beam": cue["beam"],
                            "duration_no_beam": not cue["beam"],
                            "duration_dot": cue["dot"],
                            "duration_no_dot": not cue["dot"],
                            "duration_beam_or_dot": cue["beam"] or cue["dot"],
                            "duration_no_beam_or_dot": not (cue["beam"] or cue["dot"]),
                            "duration_beam_and_dot": cue["beam"] and cue["dot"],
                        }.get(name, True)
                        if enabled:
                            add(counts, arm, group, attribute, correct)
                    page_rows.append({
                        "panel": panel,
                        "page": reference["page"],
                        "work": reference["work"],
                        "arm": arm,
                        "note_ordinal": ordinal,
                        "explicit_accidental": cue["accidental"],
                        "beam": cue["beam"],
                        "dot": cue["dot"],
                        "pitch_correct": int(pitch_ok),
                        "duration_correct": int(duration_ok),
                    })
        print(panel, "matched notes", sum(len(v) for v in assignments.values()), flush=True)

    summary = []
    for (arm, group, attribute), result in sorted(counts.items()):
        summary.append({"arm": arm, "group": group, "attribute": attribute,
                        "matched_notes": result["n"], "correct": result["correct"],
                        "accuracy": 100 * result["correct"] / result["n"]})
    write(OUT / "notation_slices.csv", summary)
    write(OUT / "notation_slices_pages.csv", page_rows)
    audit = {
        "driver": sha(Path(__file__)),
        "binding_protocol": sha(BASE / "protocol.json"),
        "fixed_position_score_sha256": sha(BASE / "fixed_scores.csv"),
        "panels": list(TEST),
        "arms": list(ARMS),
        "reference_projection": "XML note ordinal from the audited binding reference",
        "matched_note_rows": len(page_rows),
        "summary_sha256": sha(OUT / "notation_slices.csv"),
        "pages_sha256": sha(OUT / "notation_slices_pages.csv"),
        "note": "Each matched reference note contributes once per model. Slices use explicit MusicXML accidental, beam, and dot elements.",
    }
    save(OUT / "notation_slices_audit.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
