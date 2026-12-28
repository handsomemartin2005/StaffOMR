"""Score existing detector MusicXML outputs with order-free note-duration F1.

This is a separate 200-system audit, not the fixed-page ACL main test panel.
Each sample is one source row. A parse failure contributes an empty prediction
while retaining its reference events in the denominator.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("yolo", "rtdetr")
STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
OUT = ROOT / "outputs" / "detector_event_f1" / "olimpic_test200.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def event_counter(path: Path) -> Counter[tuple[str | int, Fraction]]:
    root = ET.parse(path).getroot()
    events: Counter[tuple[str | int, Fraction]] = Counter()
    for part in root.findall(".//part"):
        divisions = 1
        for measure in part.findall("measure"):
            value = measure.findtext("attributes/divisions")
            if value:
                divisions = int(value)
                if divisions <= 0:
                    raise ValueError(f"non-positive divisions in {path}")
            for note in measure.findall("note"):
                pitch = note.find("pitch")
                if pitch is None:
                    if note.find("rest") is None:
                        raise ValueError(f"note has neither pitch nor rest in {path}")
                    token: str | int = "R"
                else:
                    step = pitch.findtext("step")
                    if step not in STEPS:
                        raise ValueError(f"unsupported pitch step {step!r} in {path}")
                    alter_text = pitch.findtext("alter", "0")
                    alter = Fraction(alter_text)
                    midi = (int(pitch.findtext("octave", "4")) + 1) * 12 + STEPS[step] + alter
                    if midi.denominator != 1:
                        raise ValueError(f"microtonal pitch unsupported in {path}")
                    token = int(midi)
                duration = Fraction(int(note.findtext("duration", "0") or 0), divisions)
                events[(token, duration)] += 1
    return events


def score_pair(gold: Counter, predicted: Counter) -> dict[str, int | float]:
    matched = sum((gold & predicted).values())
    gold_n, predicted_n = sum(gold.values()), sum(predicted.values())
    f1 = 200 * matched / (gold_n + predicted_n) if gold_n + predicted_n else 0.0
    return {"matches": matched, "predicted": predicted_n, "reference": gold_n, "event_f1": f1}


def main() -> None:
    payload: dict = {
        "metric": "unordered multiset F1 over (MIDI pitch or rest, exact quarter-note duration)",
        "scope": "official OLiMPiC test200 flattened system samples, evaluated separately from the fixed-page ACL panel",
        "failure_policy": "unparseable prediction MusicXML is empty; reference events remain in denominator",
        "script_sha256": sha256(Path(__file__)),
        "models": {},
    }
    common_samples: set[str] | None = None
    common_references: dict[str, str] | None = None
    for model in MODELS:
        source = ROOT / "outputs" / f"{model}_ablation" / "olimpic_ser.json"
        audit = json.loads(source.read_text(encoding="utf-8"))
        if len(audit["rows"]) != 200 or len({row["sample"] for row in audit["rows"]}) != 200:
            raise ValueError(f"{model}: expected 200 unique sample rows")
        sample_names = {row["sample"] for row in audit["rows"]}
        references = {row["sample"]: sha256((ROOT / row["reference_musicxml"]).resolve()) for row in audit["rows"]}
        if common_samples is not None and sample_names != common_samples:
            raise ValueError(f"{model}: sample panel differs from the first detector")
        if common_references is not None and references != common_references:
            raise ValueError(f"{model}: reference file hashes differ from the first detector")
        common_samples = sample_names
        common_references = references
        totals = Counter()
        rows = []
        errors = []
        for row in audit["rows"]:
            gold_path = (ROOT / row["reference_musicxml"]).resolve()
            pred_path = (ROOT / row["prediction_musicxml"]).resolve()
            gold = event_counter(gold_path)
            try:
                predicted = event_counter(pred_path)
            except Exception as exc:
                predicted = Counter()
                errors.append({"sample": row["sample"], "error": repr(exc)})
            result = score_pair(gold, predicted)
            for key in ("matches", "predicted", "reference"):
                totals[key] += int(result[key])
            rows.append({
                "sample": row["sample"],
                **result,
                "prediction_sha256": sha256(pred_path) if pred_path.exists() else None,
                "reference_sha256": sha256(gold_path),
            })
        aggregate = {
            **dict(totals),
            "event_f1": (200 * totals["matches"] / (totals["predicted"] + totals["reference"]))
            if totals["predicted"] + totals["reference"] else 0.0,
        }
        payload["models"][model] = {
            "input_ser_audit_sha256": sha256(source),
            "input_ser_failure_count": len(audit.get("failures", [])),
            "musicxml_parse_failures": errors,
            "aggregate": aggregate,
            "rows": rows,
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({name: data["aggregate"] | {"musicxml_failures": len(data["musicxml_parse_failures"]), "ser_failures": data["input_ser_failure_count"]}
                      for name, data in payload["models"].items()}, indent=2))
    print(OUT.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
