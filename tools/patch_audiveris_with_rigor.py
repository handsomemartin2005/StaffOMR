"""Apply high-confidence RIGOR note corrections to an Audiveris MusicXML export.

This is an explicitly labelled ensemble/compatibility backend.  Audiveris supplies
the page and measure structure; RIGOR supplies candidate pitch-duration corrections
when a candidate is close to an Audiveris note in the same measure.  The script is
deterministic and records every accepted/rejected replacement for auditability.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET


def parse_xml(path: Path) -> ET.ElementTree:
    return ET.parse(path)


def image_width_from_semantics(payload: dict[str, Any]) -> float:
    input_path = payload.get("input")
    if input_path:
        try:
            from PIL import Image

            return float(Image.open(input_path).size[0])
        except Exception:
            pass
    return 1.0


def pitch_token(pitch: dict[str, Any] | None) -> str:
    if pitch is None:
        return "R"
    return f"{pitch.get('step', 'C')}{int(pitch.get('alter') or 0)}@{int(pitch.get('octave') or 4)}"


def event_from_rigor(event: dict[str, Any], divisions: int) -> tuple[str, Fraction]:
    return pitch_token(event.get("pitch")), Fraction(int(event.get("duration_units") or 0), max(1, divisions))


def note_event(note: ET.Element, divisions: int) -> tuple[str, Fraction]:
    pitch = note.find("pitch")
    if pitch is None:
        token = "R"
    else:
        token = f"{pitch.findtext('step', 'C')}{pitch.findtext('alter', '0')}@{pitch.findtext('octave', '4')}"
    return token, Fraction(int(note.findtext("duration", "0") or 0), max(1, divisions))


def set_pitch(note: ET.Element, rigor_pitch: dict[str, Any] | None) -> None:
    if rigor_pitch is None:
        return
    pitch = note.find("pitch")
    if pitch is None:
        pitch = ET.Element("pitch")
        note.insert(0, pitch)
    for child in list(pitch):
        pitch.remove(child)
    ET.SubElement(pitch, "step").text = str(rigor_pitch.get("step", "C"))
    alter = int(rigor_pitch.get("alter") or 0)
    if alter:
        ET.SubElement(pitch, "alter").text = str(alter)
    ET.SubElement(pitch, "octave").text = str(int(rigor_pitch.get("octave") or 4))
    rest = note.find("rest")
    if rest is not None:
        note.remove(rest)


def replace_duration(note: ET.Element, value: Fraction, divisions: int) -> None:
    units = value * max(1, divisions)
    rounded = int(round(float(units)))
    if rounded > 0:
        note.find("duration").text = str(rounded) if note.find("duration") is not None else None


def collect_audiveris_notes(root: ET.Element) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for part_index, part in enumerate(root.findall("part")):
        divisions = 1
        for measure_index, measure in enumerate(part.findall("measure")):
            value = measure.findtext("attributes/divisions")
            if value:
                divisions = max(1, int(value))
            for note_index, note in enumerate(measure.findall("note")):
                if note.find("pitch") is None:
                    continue
                x = note.attrib.get("default-x")
                if x is None:
                    continue
                rows.append(
                    {
                        "part": part_index,
                        "measure_index": measure_index + 1,
                        "measure_number": measure.attrib.get("number", str(measure_index + 1)),
                        "x": float(x),
                        "note": note,
                        "note_index": note_index,
                        "divisions": divisions,
                        "event": note_event(note, divisions),
                        "used": False,
                    }
                )
    return rows


def patch_one(
    audiveris_path: Path,
    rigor_path: Path,
    output_path: Path,
    report_path: Path,
    confidence_threshold: float,
    x_tolerance: float,
    page_width: float | None,
) -> dict[str, Any]:
    tree = parse_xml(audiveris_path)
    root = tree.getroot()
    rigor = json.loads(rigor_path.read_text(encoding="utf-8"))
    image_width = image_width_from_semantics(rigor)
    if page_width is None:
        page_width = float(root.findtext("defaults/page-layout/page-width", "1088"))
    scale = page_width / max(image_width, 1.0)
    aud_notes = collect_audiveris_notes(root)
    candidates: list[dict[str, Any]] = []
    divisions_default = int(rigor.get("divisions") or 1)
    for part in rigor.get("parts", []):
        for measure in part.get("measures", []):
            measure_number = int(measure.get("number") or 0)
            for event in measure.get("events", []):
                if event.get("type") != "note" or event.get("pitch") is None:
                    continue
                confidence = float(event.get("confidence") or 0.0)
                if confidence < confidence_threshold:
                    continue
                candidates.append(
                    {
                        "measure_number": measure_number,
                        "x": float(event.get("x") or 0.0) * scale,
                        "event": event_from_rigor(event, divisions_default),
                        "payload": event,
                        "confidence": confidence,
                    }
                )
    candidates.sort(key=lambda item: (-item["confidence"], item["measure_number"], item["x"]))
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for candidate in candidates:
        eligible = [
            row
            for row in aud_notes
            if not row["used"]
            and (
                row["measure_index"] == candidate["measure_number"]
                or row["measure_number"] == str(candidate["measure_number"])
            )
            and abs(row["x"] - candidate["x"]) <= x_tolerance
        ]
        if not eligible:
            rejected.append({"reason": "no_nearby_audiveris_note", **{k: candidate[k] for k in ("measure_number", "x", "confidence")}})
            continue
        target = min(eligible, key=lambda row: abs(row["x"] - candidate["x"]))
        target["used"] = True
        old_event = target["event"]
        new_event = candidate["event"]
        if old_event == new_event:
            rejected.append({"reason": "already_agrees", "measure_number": candidate["measure_number"], "x": candidate["x"], "confidence": candidate["confidence"]})
            continue
        set_pitch(target["note"], candidate["payload"].get("pitch"))
        replace_duration(target["note"], new_event[1], target["divisions"])
        target["event"] = new_event
        accepted.append(
            {
                "measure_number": candidate["measure_number"],
                "audiveris_x": target["x"],
                "rigor_x": candidate["x"],
                "confidence": candidate["confidence"],
                "old_pitch": old_event[0],
                "old_duration": str(old_event[1]),
                "new_pitch": new_event[0],
                "new_duration": str(new_event[1]),
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    report = {
        "method": "audiveris_primary_rigor_high_confidence_alignment",
        "audiveris_input": str(audiveris_path),
        "rigor_input": str(rigor_path),
        "output": str(output_path),
        "confidence_threshold": confidence_threshold,
        "x_tolerance_tenths": x_tolerance,
        "image_width": image_width,
        "musicxml_page_width": page_width,
        "accepted_replacements": len(accepted),
        "candidate_count": len(candidates),
        "rejected_count": len(rejected),
        "replacements": accepted,
        "rejected_preview": rejected[:200],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audiveris", type=Path, required=True)
    parser.add_argument("--rigor-semantics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--confidence-threshold", type=float, default=0.90)
    parser.add_argument("--x-tolerance", type=float, default=45.0)
    parser.add_argument("--page-width", type=float)
    args = parser.parse_args()
    print(json.dumps(patch_one(args.audiveris, args.rigor_semantics, args.out, args.report, args.confidence_threshold, args.x_tolerance, args.page_width), ensure_ascii=False))


if __name__ == "__main__":
    main()
