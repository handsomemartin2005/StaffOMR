"""Recover shared barlines and staff placement for a cropped piano system."""

from collections import Counter, defaultdict
from fractions import Fraction
from math import lcm
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from staff_query_data import CLEFS, LETTERS, MID, SPACE, strips
from staff_query_glimpse import original_ink
from staff_query_model import CLEF_BASES


def system_bars(ink, geometry):
    upper, lower = geometry
    start = max(0, round(upper[1] - 2 * SPACE / upper[2]))
    stop = min(len(ink), round(lower[1] + 2 * SPACE / lower[2]) + 1)
    strokes = cv2.dilate(ink[start:stop], np.ones((1, 3), np.uint8))
    peaks = np.flatnonzero((strokes > 65).mean(0) >= .94)
    if not peaks.size:
        return peaks
    runs = np.split(peaks, np.flatnonzero(np.diff(peaks) > 2) + 1)
    return np.asarray([round(float(np.median(run))) for run in runs])


def clef_base(events):
    bases = Counter()
    for event in events:
        if event["pitch"] == "R":
            continue
        name, octave = event["pitch"].split("@")
        pitch = int(octave) * 7 + LETTERS.index(name[0])
        base = pitch - (MID + 2 * SPACE - event["y"]) // (SPACE // 2)
        if base in CLEF_BASES:
            bases[base] += 1
    return bases.most_common(1)[0][0] if bases else None


def write_clef(attributes, staff, base):
    forms = [(sign, line, octave) for octave in (0, 1, -1) for sign, value in CLEFS.items()
             for line in range(1, 6) if value - 2 * (line - 1) + 7 * octave == base]
    if not forms:
        return
    sign, line, octave = forms[0]
    clef = ET.SubElement(attributes, "clef", number=str(staff))
    ET.SubElement(clef, "sign").text = sign
    ET.SubElement(clef, "line").text = str(line)
    if octave:
        ET.SubElement(clef, "clef-octave-change").text = str(octave)


def shared_onsets(rows, spacing, divisions, relations=None):
    """Fit a common clock to visual columns and the durations on each staff."""
    slots = []
    linked = None if relations is None else relations.links(rows, spacing)
    order = sorted(range(len(rows)), key=lambda i: (rows[i][0], rows[i][1], rows[i][2]["y"]))
    for index in order:
        x, staff, event, note = rows[index]
        ticks = int(Fraction(event["duration"]) * divisions)
        grace = ticks == 0
        if slots:
            first, entries = slots[-1]
            same_staff = any(entry[0] == staff for entry in entries)
            cross_staff = [member for other_staff, _, _, member in entries if other_staff != staff]
            compatible = (x - first <= spacing / 2 if linked is None or not cross_staff else
                          any(frozenset((index, member)) in linked for member in cross_staff))
            if (compatible and grace == (entries[0][1] == 0)
                    and (not same_staff or x == first or note.find("chord") is not None)):
                entries.append((staff, ticks, note, index))
                continue
        slots.append((x, [(staff, ticks, note, index)]))

    # A beam state remembers the last onset and viable note ends on each staff.
    # When two staves share a column, the candidate onset must serve both.
    beam = [(0., (), 0, ((0,), (0,)))]
    prior_grace = True
    for _, entries in slots:
        lengths = {staff: tuple(sorted({ticks for s, ticks, _, _ in entries if s == staff}))
                   for staff in {row[0] for row in entries}}
        grace = entries[0][1] == 0
        next_beam = {}
        for cost, history, last, ends in beam:
            earliest = last if prior_grace or grace else last + 1
            options = {tick for row in ends for tick in row if tick >= earliest}
            if not options:
                options = {earliest}
            for tick in sorted(options):
                deviation = [min(abs(tick - expected) for expected in ends[s - 1]) for s in lengths]
                score = cost + sum(min(2., error / divisions) for error in deviation)
                updated = tuple(tuple(tick + delta for delta in lengths[s]) if s in lengths and not grace
                                else ends[s - 1] for s in (1, 2))
                key = (tick, updated)
                if key not in next_beam or score < next_beam[key][0]:
                    next_beam[key] = (score, (*history, tick), tick, updated)
        beam = sorted(next_beam.values())[:16]
        prior_grace = grace
    return list(zip(beam[0][1], ([(staff, ticks, note) for staff, ticks, note, _ in entries]
                                  for _, entries in slots), strict=True))


def write_tuplets(timeline):
    """Write complete same-unit tuplet groups from the decoded voice timeline."""
    group = []
    signature = None
    for onset, ticks, notes in timeline:
        lead = notes[0]
        ratio = lead.find("time-modification")
        if ratio is None or not ticks:
            group.clear()
            signature = None
            continue
        count = int(ratio.findtext("actual-notes"))
        normal = int(ratio.findtext("normal-notes"))
        current = (count, normal, ticks)
        if current != signature or (group and onset != group[-1][0] + ticks):
            group.clear()
        signature = current
        group.append((onset, lead))
        if len(group) == count:
            heads = [note for _, note in group]
            fully_beamed = all(any(mark.get("number") == "1" for mark in note.findall("beam")) for note in heads)
            start = ET.SubElement(heads[0], "notations")
            stop = ET.SubElement(heads[-1], "notations")
            ET.SubElement(start, "tuplet", type="start", number="1", bracket="no" if fully_beamed else "yes")
            ET.SubElement(stop, "tuplet", type="stop", number="1")
            group.clear()


def write_shared_measure(measure, onsets, *, beams=None, strips_by_staff=None, event_by_note=None,
                         mark_tuplets=False):
    voices = defaultdict(list)
    for onset, entries in onsets:
        chords = defaultdict(list)
        for staff, ticks, note in entries:
            pitched = note.find("pitch") is not None
            chords[staff, ticks, pitched, 0 if pitched else len(chords)].append(note)
        for (staff, ticks, _, _), notes in chords.items():
            occupied = voices[staff]
            voice = next((i for i, (end, _) in enumerate(occupied) if end <= onset), len(occupied))
            if voice == len(occupied):
                occupied.append((0, []))
            _, timeline = occupied[voice]
            timeline.append((onset, ticks, notes))
            occupied[voice] = (onset + ticks, timeline)

    cursor = 0
    lower_voice_offset = max(4, len(voices.get(1, ())))
    for staff, staff_voices in sorted(voices.items()):
        for voice, (_, timeline) in enumerate(staff_voices, 1):
            if beams is not None:
                beams.write(strips_by_staff[staff], timeline, event_by_note)
            if mark_tuplets:
                write_tuplets(timeline)
            for onset, ticks, notes in timeline:
                if cursor != onset:
                    kind = "forward" if cursor < onset else "backup"
                    ET.SubElement(ET.SubElement(measure, kind), "duration").text = str(abs(onset - cursor))
                for index, note in enumerate(notes):
                    old_chord = note.find("chord")
                    if old_chord is not None:
                        note.remove(old_chord)
                    if index:
                        note.insert(int(note.find("grace") is not None), ET.Element("chord"))
                    value = note.find("duration")
                    if value is not None:
                        value.text = str(ticks)
                    voice_tag = ET.Element("voice")
                    voice_tag.text = str(voice + lower_voice_offset * (staff - 1))
                    note.insert(list(note).index(note.find("type")), voice_tag)
                    staff_tag = ET.Element("staff")
                    staff_tag.text = str(staff)
                    first_beam = note.find("beam")
                    following = first_beam if first_beam is not None else note.find("notations")
                    note.insert(len(note) if following is None else list(note).index(following), staff_tag)
                    measure.append(note)
                cursor = onset + ticks


def piano_system_xml(image, events, flat_score, *, align_onsets=False, onset_relations=None, beams=None,
                     mark_tuplets=False):
    """Serialize a detected two-staff system using a shared image-space measure grid."""
    sections = strips(image, True, False)
    if len(sections) != 2 or {e["staff"] for e in events} != {1, 2}:
        return flat_score
    geometry = [transform for _, transform in sections]
    bars = system_bars(original_ink(cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)), geometry)
    staff_events = {s: sorted((e for e in events if e["staff"] == s), key=lambda e: (e["x"], e["y"]))
                    for s in (1, 2)}
    positions = {s: np.array([left + e["x"] / scale for e in staff_events[s]])
                 for s, (left, _, scale) in enumerate(geometry, 1)}
    first = min(x[0] for x in positions.values())
    last = max(x[-1] for x in positions.values())
    boundaries = bars[(bars > first) & (bars < last)]
    spacing = np.median([SPACE / transform[2] for transform in geometry])
    divisions = lcm(*(Fraction(e["duration"]).denominator for e in events))
    part_data = {}
    for s in (1, 2):
        notes = flat_score.findall(f"part[@id='P{s}']/measure/note")
        part_data[s] = list(zip(np.searchsorted(boundaries, positions[s]), positions[s],
                                staff_events[s], notes, strict=True))
    strips_by_staff = {staff: strip for staff, (strip, _) in enumerate(sections, 1)}

    score = ET.Element("score-partwise", version="4.0")
    part_list = ET.SubElement(score, "part-list")
    ET.SubElement(ET.SubElement(part_list, "score-part", id="P1"), "part-name").text = "Piano"
    part = ET.SubElement(score, "part", id="P1")
    for number in range(len(boundaries) + 1):
        measure = ET.SubElement(part, "measure", number=str(number + 1))
        if number == 0:
            attributes = ET.SubElement(measure, "attributes")
            ET.SubElement(attributes, "divisions").text = str(divisions)
            ET.SubElement(attributes, "staves").text = "2"
            for staff, rows in staff_events.items():
                write_clef(attributes, staff, clef_base(rows))
        if align_onsets:
            measure_rows = [(x, staff, event, note) for staff, rows in part_data.items()
                            for index, x, event, note in rows if index == number]
            write_shared_measure(measure, shared_onsets(measure_rows, spacing, divisions, onset_relations),
                                 beams=beams, strips_by_staff=strips_by_staff,
                                 event_by_note={note: event for _, _, event, note in measure_rows},
                                 mark_tuplets=mark_tuplets)
            continue
        cursor = 0
        for staff, rows in part_data.items():
            selected = [(event, note) for index, _, event, note in rows if index == number]
            if not selected:
                continue
            if cursor:
                ET.SubElement(ET.SubElement(measure, "backup"), "duration").text = str(cursor)
                cursor = 0
            current = None
            for event, note in selected:
                duration = Fraction(event["duration"]) * divisions
                chord = note.find("chord")
                identity = (duration, event["pitch"] != "R")
                if chord is not None and (current != identity or not identity[1]):
                    note.remove(chord)
                    chord = None
                if chord is None:
                    cursor += int(duration)
                    current = identity
                value = note.find("duration")
                if value is not None:
                    value.text = str(int(duration))
                staff_tag = ET.Element("staff")
                staff_tag.text = str(staff)
                time_modification = note.find("time-modification")
                if time_modification is None:
                    note.append(staff_tag)
                else:
                    note.insert(list(note).index(time_modification) + 1, staff_tag)
                measure.append(note)
    return ET.ElementTree(score)
