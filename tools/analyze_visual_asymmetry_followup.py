"""Rebuild duration subgroups and descriptive work-paired comparisons.

This is a zero-training audit. It intentionally reports point estimates and
work-level paired deltas only, following the repository's single-run policy.
"""
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
import csv
import hashlib
import json

from acl_cohorts import D, ROOT, load
from summarize_eventnet_dual import TEST
from eventnet_dual_panels import rows as panel_rows
from score_folds import token


BASE = D / "eventnet_dual" / "binding"
SOURCE = ROOT / "outputs" / "visual_asymmetry_experiments" / "notation_slices_pages.csv"
OUT = ROOT / "outputs" / "visual_asymmetry_followup"
ARMS = ("cnn_cnn", "swap", "dual", "modern_modern")
ARM_NAMES = {
    "cnn_cnn": "Dual CNN",
    "swap": "Swapped",
    "dual": "Divisi",
    "modern_modern": "Dual ConvNeXt-lite",
}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def note_rows(reference_path):
    root = ET.parse(reference_path).getroot()
    notes = [note for measure in root.find("part").findall("measure")
             for note in measure.findall("note")]
    result = {}
    for ordinal, note in enumerate(notes, 1):
        note_type = note.findtext("type", default="")
        if note_type in {"whole", "half", "breve", "long", "maxima"}:
            group = "open_notehead_whole_half"
        elif note_type == "quarter":
            group = "filled_notehead_quarter"
        elif note_type in {"eighth", "16th", "32nd", "64th", "128th", "256th"} and not note.findall("beam"):
            group = "independent_flagged"
        else:
            group = "other_unbeamed"
        result[ordinal] = {
            "neither_subgroup": group,
            "has_dot": int(bool(note.findall("dot"))),
            "in_neither": int(not note.findall("beam") and not note.findall("dot")),
        }
    return result


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {row["id"]: row for row in panel_rows()}
    panel_refs = {panel: load(BASE / "reference" / f"{panel}.json") for panel in TEST}
    grouped = defaultdict(lambda: {"n": 0, "correct": 0})
    all_notes = defaultdict(lambda: defaultdict(lambda: {"n": 0, "pitch": 0, "duration": 0, "joint": 0}))
    dotted_notes = defaultdict(lambda: defaultdict(lambda: {"n": 0, "correct": 0}))
    source_rows = []
    cue_cache = {}
    for panel in TEST:
        references = panel_refs[panel]
        assignments = load(BASE / panel / "matches.json")
        predictions = {arm: load(BASE / panel / f"{arm}.json") for arm in ARMS}
        for sample_id, reference in references.items():
            source_path = ROOT / manifest[sample_id]["reference"]
            cache_key = str(source_path)
            if cache_key not in cue_cache:
                cue_cache[cache_key] = note_rows(source_path)
            mapping = dict(assignments[sample_id])
            for arm in ARMS:
                for ref_index, pred_index in mapping.items():
                    item = reference["items"][ref_index]
                    cue = cue_cache[cache_key][item[6]]
                    pred_pitch, pred_duration = token(*predictions[arm][sample_id][int(pred_index)][3:5])
                    pitch_ok = int(str(pred_pitch) == item[3])
                    duration_ok = int(str(pred_duration) == item[4])
                    source_rows.append({"panel": panel, "work": reference["work"], "arm": arm,
                                        "pitch_correct": pitch_ok, "duration_correct": duration_ok})
                    if cue["in_neither"]:
                        slot = grouped[cue["neither_subgroup"], arm]
                        slot["n"] += 1
                        slot["correct"] += duration_ok
                    slot = all_notes[reference["work"]][arm]
                    slot["n"] += 1
                    slot["pitch"] += pitch_ok
                    slot["duration"] += duration_ok
                    slot["joint"] += pitch_ok * duration_ok
                    if cue["has_dot"]:
                        dotted_notes[reference["work"]][arm]["n"] += 1
                        dotted_notes[reference["work"]][arm]["correct"] += duration_ok

    subgroup_rows = []
    for (subgroup, arm), values in sorted(grouped.items()):
        subgroup_rows.append({
            "subgroup": subgroup,
            "arm": ARM_NAMES[arm],
            "notes": values["n"],
            "duration_correct": values["correct"],
            "duration_accuracy_pct": 100 * values["correct"] / values["n"],
        })
    write_csv(OUT / "neither_duration_subgroups.csv", subgroup_rows)

    # Matched four-arm work-level values across the 84,395-note cohort.
    work_rows = []
    for work, arms in sorted(all_notes.items()):
        if not all(arm in arms for arm in ARMS):
            raise ValueError(f"Incomplete four-arm work {work}")
        for arm in ARMS:
            item = arms[arm]
            work_rows.append({
                "work": work,
                "arm": ARM_NAMES[arm],
                "matched_notes": item["n"],
                "pitch_accuracy_pct": 100 * item["pitch"] / item["n"],
                "duration_accuracy_pct": 100 * item["duration"] / item["n"],
                "joint_accuracy_pct": 100 * item["joint"] / item["n"],
            })
    write_csv(OUT / "work_scores.csv", work_rows)
    dotted_work_rows = []
    for work, arms in sorted(dotted_notes.items()):
        for arm in ("cnn_cnn", "dual"):
            values = arms[arm]
            if values["n"]:
                dotted_work_rows.append({
                    "work": work,
                    "arm": ARM_NAMES[arm],
                    "dotted_notes": values["n"],
                    "duration_correct": values["correct"],
                    "duration_accuracy_pct": 100 * values["correct"] / values["n"],
                })
    write_csv(OUT / "dotted_work_scores.csv", dotted_work_rows)

    comparison_rows = []
    paired = defaultdict(dict)
    for row in work_rows:
        paired[row["work"]][row["arm"]] = row
    comparisons = [
        ("Divisi vs Dual CNN fixed-position joint accuracy", "Divisi", "Dual CNN", "joint_accuracy_pct"),
    ]
    for label, left, right, metric in comparisons:
        deltas = [paired[work][left][metric] - paired[work][right][metric] for work in paired]
        comparison_rows.append({
            "comparison": label,
            "left_arm": left,
            "right_arm": right,
            "metric": metric,
            "works": len(deltas),
            "mean_work_delta_pp": sum(deltas) / len(deltas),
            "median_work_delta_pp": sorted(deltas)[len(deltas) // 2],
            "positive_works": sum(value > 0 for value in deltas),
            "ties": sum(value == 0 for value in deltas),
            "negative_works": sum(value < 0 for value in deltas),
        })
    factorial_rows = []
    for work, arms in sorted(paired.items()):
        duration_effect = (
            (arms["Dual CNN"]["duration_accuracy_pct"] + arms["Divisi"]["duration_accuracy_pct"]) / 2
            - (arms["Swapped"]["duration_accuracy_pct"] + arms["Dual ConvNeXt-lite"]["duration_accuracy_pct"]) / 2
        )
        pitch_effect = (
            (arms["Dual CNN"]["pitch_accuracy_pct"] + arms["Swapped"]["pitch_accuracy_pct"]) / 2
            - (arms["Divisi"]["pitch_accuracy_pct"] + arms["Dual ConvNeXt-lite"]["pitch_accuracy_pct"]) / 2
        )
        factorial_rows.append({"work": work, "duration_encoder_effect_pp": duration_effect,
                               "pitch_encoder_effect_pp": pitch_effect,
                               "asymmetry_contrast_pp": duration_effect - pitch_effect})
    for label, metric in (("Visual Asymmetry duration encoder effect", "duration_encoder_effect_pp"),
                          ("Visual Asymmetry pitch encoder effect", "pitch_encoder_effect_pp"),
                          ("Visual Asymmetry duration-minus-pitch contrast", "asymmetry_contrast_pp")):
        deltas = [row[metric] for row in factorial_rows]
        comparison_rows.append({
            "comparison": label,
            "left_arm": "CNN encoder average",
            "right_arm": "ConvNeXt-lite encoder average",
            "metric": metric,
            "works": len(deltas),
            "mean_work_delta_pp": sum(deltas) / len(deltas),
            "median_work_delta_pp": sorted(deltas)[len(deltas) // 2],
            "positive_works": sum(value > 0 for value in deltas),
            "ties": sum(value == 0 for value in deltas),
            "negative_works": sum(value < 0 for value in deltas),
        })
    win_loss_rows = []
    for label, left, right, metric in (
        ("Dual CNN vs Dual ConvNeXt duration", "Dual CNN", "Dual ConvNeXt-lite", "duration_accuracy_pct"),
        ("Divisi vs Swapped duration", "Divisi", "Swapped", "duration_accuracy_pct"),
        ("Divisi vs Dual CNN joint accuracy", "Divisi", "Dual CNN", "joint_accuracy_pct"),
    ):
        differences = [paired[work][left][metric] - paired[work][right][metric] for work in paired]
        win_loss_rows.append({"comparison": label, "works": len(differences),
                              "wins": sum(value > 0 for value in differences),
                              "ties": sum(value == 0 for value in differences),
                              "losses": sum(value < 0 for value in differences)})
    dotted_works = defaultdict(dict)
    for row in dotted_work_rows:
        dotted_works[row["work"]][row["arm"]] = row
    dotted_differences = [
        dotted_works[work]["Divisi"]["duration_accuracy_pct"]
        - dotted_works[work]["Dual CNN"]["duration_accuracy_pct"]
        for work in dotted_works
        if "Divisi" in dotted_works[work] and "Dual CNN" in dotted_works[work]
    ]
    win_loss_rows.append({"comparison": "Divisi vs Dual CNN dotted duration", "works": len(dotted_differences),
                          "wins": sum(value > 0 for value in dotted_differences),
                          "ties": sum(value == 0 for value in dotted_differences),
                          "losses": sum(value < 0 for value in dotted_differences)})
    write_csv(OUT / "work_win_loss_counts.csv", win_loss_rows)
    write_csv(OUT / "work_factorial_effects.csv", factorial_rows)
    pooled_rows = []
    for arm in ARMS:
        values = [all_notes[work][arm] for work in all_notes]
        n = sum(value["n"] for value in values)
        pooled_rows.append({"metric": "duration_accuracy", "arm": ARM_NAMES[arm], "notes": n,
                            "correct": sum(value["duration"] for value in values),
                            "accuracy_pct": 100 * sum(value["duration"] for value in values) / n})
        pooled_rows.append({"metric": "pitch_accuracy", "arm": ARM_NAMES[arm], "notes": n,
                            "correct": sum(value["pitch"] for value in values),
                            "accuracy_pct": 100 * sum(value["pitch"] for value in values) / n})
        pooled_rows.append({"metric": "joint_accuracy", "arm": ARM_NAMES[arm], "notes": n,
                            "correct": sum(value["joint"] for value in values),
                            "accuracy_pct": 100 * sum(value["joint"] for value in values) / n})
    by_arm = {row["arm"]: row for row in pooled_rows if row["metric"] == "duration_accuracy"}
    by_pitch = {row["arm"]: row for row in pooled_rows if row["metric"] == "pitch_accuracy"}
    pooled_rows.extend([
        {"metric": "pitch_branch_change_duration_gain", "arm": "Divisi minus Dual CNN", "notes": 84395,
         "correct": "", "accuracy_pct": by_arm["Divisi"]["accuracy_pct"] - by_arm["Dual CNN"]["accuracy_pct"]},
        {"metric": "pitch_branch_change_duration_gain", "arm": "Dual ConvNeXt-lite minus Swapped", "notes": 84395,
         "correct": "", "accuracy_pct": by_arm["Dual ConvNeXt-lite"]["accuracy_pct"] - by_arm["Swapped"]["accuracy_pct"]},
        {"metric": "duration_encoder_effect_pooled", "arm": "CNN minus ConvNeXt-lite", "notes": 84395,
         "correct": "", "accuracy_pct": (by_arm["Dual CNN"]["accuracy_pct"] + by_arm["Divisi"]["accuracy_pct"]
                                              - by_arm["Swapped"]["accuracy_pct"] - by_arm["Dual ConvNeXt-lite"]["accuracy_pct"]) / 2},
        {"metric": "pitch_encoder_effect_pooled", "arm": "CNN minus ConvNeXt-lite", "notes": 84395,
         "correct": "", "accuracy_pct": (by_pitch["Dual CNN"]["accuracy_pct"] + by_pitch["Swapped"]["accuracy_pct"]
                                              - by_pitch["Divisi"]["accuracy_pct"] - by_pitch["Dual ConvNeXt-lite"]["accuracy_pct"]) / 2},
    ])
    write_csv(OUT / "pooled_scores.csv", pooled_rows)
    dotted_deltas = []
    for work in dotted_notes:
        left = dotted_notes[work]["dual"]
        right = dotted_notes[work]["cnn_cnn"]
        if left["n"] and right["n"]:
            dotted_deltas.append(100 * left["correct"] / left["n"] - 100 * right["correct"] / right["n"])
    comparison_rows.append({
        "comparison": "Dotted duration accuracy",
        "left_arm": "Divisi",
        "right_arm": "Dual CNN",
        "metric": "duration_accuracy_pct",
        "works": len(dotted_deltas),
        "mean_work_delta_pp": sum(dotted_deltas) / len(dotted_deltas),
        "median_work_delta_pp": sorted(dotted_deltas)[len(dotted_deltas) // 2],
        "positive_works": sum(value > 0 for value in dotted_deltas),
        "ties": sum(value == 0 for value in dotted_deltas),
        "negative_works": sum(value < 0 for value in dotted_deltas),
    })
    write_csv(OUT / "descriptive_work_paired_deltas.csv", comparison_rows)

    audit = {
        "source_csv": str(SOURCE.relative_to(ROOT)),
        "source_sha256": file_hash(SOURCE),
        "reference_projection": "MusicXML note type and explicit beam/dot tags, aligned by audited note ordinal",
        "work_unit": "OLiMPiC work identifier in the frozen binding references",
        "works": len(paired),
        "matched_notes_per_arm": sum(item["n"] for arms in all_notes.values() for arm, item in arms.items() if arm == ARMS[0]),
        "bootstrap": "not computed under repository AGENTS.md single-run/statistics policy",
        "event_f1_work_bootstrap": "not computed; source CSV records matched-note correctness, not unmatched predictions required for Event-F1",
        "limitations": [
            "Duration subtype mapping follows MusicXML type and absence of explicit beam/dot tags; other unbeamed note types are reported separately.",
            "Event-F1 cannot be reconstructed from matched-note rows alone because false positive events are not included.",
        ],
    }
    audit["outputs"] = {path.name: file_hash(path) for path in sorted(OUT.glob("*.csv"))}
    with (OUT / "audit.json").open("w", encoding="utf-8") as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
