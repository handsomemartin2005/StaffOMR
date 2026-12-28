"""Representation adapters and explicit content/measure-onset metrics.

Content matching retains the submitted pitch-duration definition. The additional
measure/onset sequence metric preserves measure boundaries and inferred onset
order, but does not evaluate voice identity or staff assignment.
"""
from __future__ import annotations

import contextlib
import io
import re
import sys
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

try:
    from .rebuttal_common import ROOT, read_json
except ImportError:
    from rebuttal_common import ROOT, read_json

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.paper_evidence_metrics import Event, aggregate_counts, multiset_counts, musicxml_element_events


def xml_root(path: Path) -> ET.Element:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            container = ET.fromstring(archive.read("META-INF/container.xml"))
            member = next(x.attrib["full-path"] for x in container.iter() if x.tag.rsplit("}", 1)[-1] == "rootfile")
            root = ET.fromstring(archive.read(member))
    else:
        root = ET.parse(path).getroot()
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    if root.tag != "score-partwise":
        raise ValueError(f"Unsupported MusicXML root: {root.tag}")
    return root


def semantics_events(path: Path) -> list[Event]:
    value = read_json(path)
    divisions = max(1, int(value.get("divisions") or 1))
    events = []
    for part in value.get("parts", []):
        for measure in part.get("measures", []):
            for event in measure.get("events", []):
                if event.get("type") not in {"note", "rest"}:
                    continue
                pitch = event.get("pitch")
                token = "R" if pitch is None else f"{pitch.get('step', 'C')}{int(pitch.get('alter') or 0)}@{int(pitch.get('octave') or 4)}"
                events.append(Event(token, Fraction(int(event.get("duration_units") or 0), divisions)))
    return events


def normalized_kern(text: str) -> str:
    return text.replace("@", "").replace("\u00b7", "").replace("**ekern", "**kern").replace("**bekern", "**kern")


def kern_events(text: str, *, grace_zero: bool = False) -> tuple[list[Event], dict]:
    events = []
    skipped = Counter()
    for line in normalized_kern(text).splitlines():
        for cell in line.split("\t"):
            if not cell or cell[0] in "*=!" or cell == ".":
                continue
            for atom in cell.split():
                match = re.match(r"^(\d+)(\.*)", atom)
                if match is None:
                    skipped["no_reciprocal_duration"] += 1
                    continue
                denominator = match[1]
                base = Fraction(4 * 2 ** len(denominator)) if set(denominator) == {"0"} else Fraction(4, int(denominator))
                duration = base * sum((Fraction(1, 2 ** i) for i in range(len(match[2]) + 1)), Fraction())
                suffix = atom[match.end():]
                if grace_zero and "q" in suffix.lower():
                    duration = Fraction()
                if "r" in suffix:
                    events.append(Event("R", duration))
                    continue
                pitch = re.search(r"([A-Ga-g]+)([#n-]*)", suffix)
                if pitch is None:
                    skipped["no_pitch_or_rest"] += 1
                    continue
                letters, accidentals = pitch.groups()
                octave = 4 - len(letters) if letters[0].isupper() else 3 + len(letters)
                alter = accidentals.count("#") - accidentals.count("-")
                events.append(Event(f"{letters[0].upper()}{alter}@{octave}", duration))
    return events, dict(skipped)


def kern_to_xml(text: str) -> ET.Element:
    from music21 import converter
    from music21.musicxml.m21ToXml import GeneralObjectExporter
    text = normalized_kern(text).strip()
    if not text:
        raise ValueError("Empty kern input")
    # Released decoders omit the exclusive interpretation line. Infer its width
    # from their first non-comment record, without repairing generated spines.
    first = next(line for line in text.splitlines() if line and not line.startswith("!"))
    if not first.startswith("**"):
        text = "\t".join(["**kern"] * len(first.split("\t"))) + "\n" + text
    with contextlib.redirect_stderr(io.StringIO()):
        score = converter.parseData(text, format="humdrum")
        return ET.fromstring(GeneralObjectExporter(score).parse())


def lmx_to_xml(text: str) -> ET.Element:
    root = str(ROOT / ".local-tools/olimpic-icdar24")
    if root not in sys.path:
        sys.path.insert(0, root)
    from app.linearization.Delinearizer import Delinearizer
    from app.symbolic.part_to_score import part_to_score
    with contextlib.redirect_stderr(io.StringIO()):
        decoder = Delinearizer()
        decoder.process_text(text)
        return part_to_score(decoder.part_element).getroot()


def export_semantics(path: Path) -> ET.Element:
    from tools.export_v2_1_semantics import semantic_to_musicxml
    root = semantic_to_musicxml(read_json(path)).getroot()
    if Counter(musicxml_element_events(root)) != Counter(semantics_events(path)):
        raise ValueError(f"Semantic/MusicXML event mismatch: {path}")
    return root


def measure_onset_tokens(root: ET.Element) -> list[str]:
    """Canonical measure/onset sequence, invariant to voice and chord ordering.

    Measure positions are ordinal within each part, preserving order but not
    publisher-specific measure labels. All parts' simultaneous events are
    merged, without inferring missing voices, correcting rhythm or aligning GT.
    """
    measures: dict[int, dict[Fraction, list[str]]] = defaultdict(lambda: defaultdict(list))
    for part in root.findall("part"):
        divisions = 1
        for index, measure in enumerate(part.findall("measure")):
            current = Fraction()
            previous_onset = Fraction()
            measures[index]
            for child in measure:
                if child.tag == "attributes":
                    value = child.findtext("divisions")
                    if value:
                        divisions = max(1, int(value))
                elif child.tag in {"backup", "forward"}:
                    step = Fraction(int(child.findtext("duration", "0")), divisions)
                    current += step if child.tag == "forward" else -step
                elif child.tag == "note":
                    duration = Fraction(int(child.findtext("duration", "0") or 0), divisions)
                    onset = previous_onset if child.find("chord") is not None else current
                    pitch = child.find("pitch")
                    token = "R" if pitch is None else f"{pitch.findtext('step', 'C')}{pitch.findtext('alter', '0')}@{pitch.findtext('octave', '4')}"
                    measures[index][onset].append(f"event:{token}:{duration}")
                    if child.find("chord") is None:
                        previous_onset = onset
                        current += duration
    tokens = []
    for index in sorted(measures):
        tokens.append("measure")
        for onset, events in sorted(measures[index].items()):
            tokens.append(f"onset:{onset}")
            tokens.extend(sorted(events))
    return tokens


def edit_counts(gold: list[str], pred: list[str]) -> dict:
    from rapidfuzz.distance import Levenshtein
    cost = Levenshtein.distance(gold, pred)
    return {"edit_cost": cost, "gold_tokens": len(gold), "predicted_tokens": len(pred), "error_percent": 100 * cost / len(gold) if gold else None}


def kern_measure_onset_tokens(text: str) -> list[str]:
    """Read Humdrum spine timing directly, preserving every projected event.

    Split, join, exchange and termination records modify active spine clocks.
    Invalid widths and unsupported event atoms raise instead of dropping notes.
    Pitches use the same explicit-accidental contract as kern_events.
    """
    ends = []
    now = Fraction()
    measure_start = Fraction()
    index = 0
    measures = defaultdict(lambda: defaultdict(list))
    for line_number, line in enumerate(normalized_kern(text).splitlines(), 1):
        if not line or line.startswith("!!"):
            continue
        cells = line.split("\t")
        if not ends:
            ends = [now] * len(cells)
        if len(cells) != len(ends):
            raise ValueError(f"Spine width mismatch at line {line_number}: {len(cells)} vs {len(ends)}")
        if all(cell.startswith("!") for cell in cells):
            continue
        if any(cell.startswith("*") for cell in cells):
            if not all(cell.startswith("*") for cell in cells):
                raise ValueError(f"Mixed interpretation/data record at line {line_number}")
            exchanges = [j for j,cell in enumerate(cells) if cell == "*x"]
            if len(exchanges) % 2:
                raise ValueError(f"Unpaired spine exchange at line {line_number}")
            for a,b in zip(exchanges[::2],exchanges[1::2]):
                ends[a],ends[b]=ends[b],ends[a]
            changed=[]
            j=0
            while j<len(cells):
                if cells[j]=="*v":
                    k=j+1
                    while k<len(cells) and cells[k]=="*v":
                        k+=1
                    if k-j<2:
                        raise ValueError(f"Single spine join at line {line_number}")
                    changed.append(max(ends[j:k]))
                    j=k
                    continue
                if cells[j]=="*^":
                    changed.extend([ends[j],ends[j]])
                elif cells[j]=="*+":
                    changed.extend([ends[j],now])
                elif cells[j]!="*-":
                    if cells[j].startswith("**") and cells[j]!="**kern":
                        raise ValueError(f"Unsupported spine type {cells[j]}")
                    changed.append(ends[j])
                j+=1
            ends=changed
            continue
        if any(cell.startswith("=") for cell in cells):
            if not all(cell.startswith("=") for cell in cells):
                raise ValueError(f"Unaligned barline at line {line_number}")
            if measures.get(index):
                index+=1
            measure_start=now
            continue
        has_grace=False
        for j,cell in enumerate(cells):
            if cell==".":
                continue
            events,skipped=kern_events(cell)
            if skipped or not events:
                raise ValueError(f"Unsupported data atom at line {line_number}: {cell}")
            grace=any("q" in atom.lower() for atom in cell.split())
            has_grace=has_grace or grace
            if len({event.duration for event in events})!=1:
                raise ValueError(f"Unequal chord durations at line {line_number}")
            for event in events:
                measures[index][now-measure_start].append(f"event:{event.pitch}:{0 if grace else event.duration}")
            if not grace:
                ends[j]=now+events[0].duration
        future=[end for end in ends if end>now]
        if future and not has_grace:
            now=min(future)
    tokens=[]
    for measure in sorted(measures):
        tokens.append("measure")
        for onset,events in sorted(measures[measure].items()):
            tokens.append(f"onset:{onset}")
            tokens.extend(sorted(events))
    return tokens
