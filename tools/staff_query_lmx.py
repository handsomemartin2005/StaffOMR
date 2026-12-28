"""Project the staff-query one-part-per-staff export into the single LMX piano part."""
from fractions import Fraction
from math import lcm
from xml.etree import ElementTree as ET


def staff_query_parts(root):
    parts = root.findall("part")
    names = {p.get("id"): p.findtext("part-name") for p in root.findall("part-list/score-part")}
    for part in parts:
        ident = part.get("id", "")
        if not ident.startswith("P") or not ident[1:].isdigit() or names.get(ident) != "Staff " + ident[1:]:
            return []
        bars = part.findall("measure")
        if len(bars) != 1:
            return []
        attributes = bars[0].find("attributes")
        if (attributes is None or [el.tag for el in attributes] != ["divisions"]
                or any(el.tag not in {"attributes", "note"} for el in bars[0])
                or bars[0].find("note/staff") is not None):
            return []
    return parts


def piano_part(parts):
    # score_xml numbers the detected physical staves top-to-bottom. This adapter
    # operates on a piano system, not an orchestral score or a multi-system page.
    if len(parts) > 3:
        raise ValueError("LMX supports at most three staves per system")
    bars = [p.findall("measure") for p in parts]
    if any(len(group) != 1 for group in bars):
        raise ValueError("Expected the staff-query single-measure export")
    measures = [group[0] for group in bars]
    units = [int(m.findtext("attributes/divisions")) for m in measures]
    divisions = lcm(*units)
    part = ET.Element("part", id="P1")
    bar = ET.SubElement(part, "measure", number="1")
    attributes = ET.SubElement(bar, "attributes")
    ET.SubElement(attributes, "divisions").text = str(divisions)
    if len(parts) > 1:
        ET.SubElement(attributes, "staves").text = str(len(parts))

    def move(start, end):
        if start != end:
            tag = "forward" if end > start else "backup"
            ET.SubElement(ET.SubElement(bar, tag), "duration").text = str(abs(end - start))

    cursor = 0
    for staff, (measure, unit) in enumerate(zip(measures, units), 1):
        move(cursor, 0)
        cursor = original_cursor = onset = 0
        previous_pitched = False
        for note in measure.findall("note"):
            duration = int(note.findtext("duration", "0")) * (divisions // unit)
            if note.find("duration") is not None:
                note.find("duration").text = str(duration)
            chord = note.find("chord")
            pitched = note.find("pitch") is not None
            if chord is None:
                onset = original_cursor
                original_cursor += duration
            # A rest has no pitch to join into a chord. Write the simultaneous
            # event at its original onset using cursor movements instead.
            if chord is None or not (pitched and previous_pitched):
                if chord is not None:
                    note.remove(chord)
                move(cursor, onset)
                cursor = onset + duration
            if len(parts) > 1:
                ET.SubElement(note, "staff").text = str(staff)
            bar.append(note)
            previous_pitched = pitched
    return part


def linearize_staff_query(parts, linearizer_type, errout):
    return linearize_piano(piano_part(parts), linearizer_type, errout)


def linearize_piano(part, linearizer_type, errout):
    from app.linearization.vocabulary import NOTE_TYPE_TO_QUARTER_MULTIPLE, TIME_MODIFICATION_TOKENS

    class StaffLinearizer(linearizer_type):
        def shift(self, element):
            ticks = int(element.findtext("duration"))
            remaining = Fraction(ticks, self._divisions)
            # Whole quarters can always be encoded without tuplets. For the
            # fractional residue choose the first exact binary/tuplet grid.
            def emit_span(amount, scale, ratio):
                for typ, base in reversed(NOTE_TYPE_TO_QUARTER_MULTIPLE.items()):
                    step = base * scale
                    count, amount = divmod(amount, step)
                    for _ in range(count):
                        self._emit(element.tag)
                        self._emit(typ)
                        if ratio:
                            self._emit(ratio)
                assert amount == 0

            whole = int(remaining)
            emit_span(Fraction(whole), Fraction(1), None)
            tail = remaining - whole
            if tail:
                for ratio in [None, *TIME_MODIFICATION_TOKENS]:
                    scale = Fraction(1)
                    if ratio:
                        actual, normal = map(int, ratio.split("in"))
                        scale = Fraction(normal, actual)
                    if (tail / (scale * min(NOTE_TYPE_TO_QUARTER_MULTIPLE.values()))).denominator == 1:
                        emit_span(tail, scale, ratio)
                        break
                else:
                    raise ValueError(f"Unrepresentable LMX cursor movement: {remaining}")
            self._onset += ticks if element.tag == "forward" else -ticks
            if element.tag == "backup":
                self._voice = self._staff = self._stem_orientation = None

        def process_backup(self, element, measure):
            self.shift(element)

        def process_forward(self, element):
            self.shift(element)

    writer = StaffLinearizer(errout=errout)
    writer.process_part(part)
    return " ".join(writer.output_tokens)
