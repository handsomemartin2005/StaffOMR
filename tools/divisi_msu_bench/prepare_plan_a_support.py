"""Build five MSU support pages by aligning two-voice ABC to printed PDF glyphs.

This reader is deliberately restricted to the notation on the five registered
pages. Every symbol must align, including repeats, rests and chord members.
Only support pages supply training labels. Test ABC is used for overlap checks.
"""

import csv
import re
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import pymupdf as fitz

from layout import systems
from plan_a_inputs import OUT, PANEL, SUPPORT_IDS, WORK, check_inputs, lock, read_json, sha256
from plan_a_inputs import sha256_bytes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from staff_query_data import LETTERS, MID, SPACE, strips  # noqa: E402


SUPPORT = OUT / "support"
# SMuFL, legacy MScore and Bravura alternate noteheads in the registered PDFs.
HEADS = {0xE0A4: 4, 0xE0A3: 5, 0xE0A2: 6, 0xE12D: 4, 0xE12C: 5,
         0xE12B: 6, 0xF4BE: 4, 0xF4BD: 5}
RESTS = {0xE4E4: 5, 0xE4E5: 4, 0xE4E6: 3, 0xE4E7: 2,
         0xE107: 4, 0xE101: 5, 0xE100: 6}
CLEFS = {0xE050: 30, 0xE062: 18, 0xE19E: 30, 0xE19C: 18}
DOTS = {0xE1E7, 0xE127}
KEYS = {"C": 0, "D": 2, "E": 4, "Eb": -3}
PITCH = re.compile(r"([=^_]*)([A-Ga-g])([,']*)")
CHORD = re.compile(r"(\[[A-Ga-g,=^_'-]+\]|z|[=^_]*[A-Ga-g][,']*)(\d*/?\d*)([<>]?)")
LENGTHS = {Fraction(2) ** (kind - 4) * mult: (kind, dots)
           for kind in range(2, 7) for dots, mult in [(0, 1), (1, Fraction(3, 2))]}


def clean_abc(abc):
    return re.sub(r'"[^"]*"|![^!]*!|%[^\n]*|\[[A-Za-z]:[^\]]*\]', "", abc)


def note_sequences(abc, bars=None):
    """Conservative exact runs of written letter/octave, ignoring accidentals and duration."""
    data = clean_abc(abc)
    voices = re.split(r"(?m)^V:[^\n]*\n", data)
    found = defaultdict(list)
    for voice in voices:
        body = re.sub(r"(?m)^[a-zA-Z]:.*$", "", voice)
        if bars is not None:
            body = "|".join(body.split("|")[:bars])
        notes = [(note, bar) for bar, segment in enumerate(body.split("|"), 1)
                 for note in re.findall(r"[A-Ga-g][,']*", segment)]
        for i in range(len(notes) - 19):
            key = tuple(n for n, _ in notes[i:i+20])
            found[key].append((notes[i][1], notes[i+19][1]))
    return found


def screen_passages(support, testing, rows, regions):
    # Include the entire visible test system, even when a binding question
    # refers to a different bar of that system. Retain off-input hits for review.
    visible = defaultdict(set)
    for row in rows:
        info = regions[row["region"]]
        visible[row["song_id"]].update(range(info["start"], info["start"] + len(info["x"]) - 1))
    review = []
    for src, passages in support.items():
        for song, test in testing.items():
            for key in sorted(passages.keys() & test.keys()):
                for start, end in test[key]:
                    if visible[song].intersection(range(start, end + 1)):
                        raise ValueError(f"Shared 20-note passage in test image: {src}, {song}, {start}-{end}")
                    review.append({"support": src, "support_bars": [list(v) for v in passages[key]],
                                   "other_work": song, "other_bars": [start, end],
                                   "bars_in_test_images": sorted(visible[song])})
    return review


def pitch_value(token, fifths, local):
    sign, name, suffix = PITCH.fullmatch(token).groups()
    octave = 4 + int(name.islower()) + suffix.count("'") - suffix.count(",")
    letter = name.upper()
    step = octave * 7 + LETTERS.index(letter)
    signature = "FCGDAEB"[:fifths] if fifths >= 0 else "BEADGCF"[:-fifths]
    default = (1 if fifths > 0 else -1) if letter in signature else 0
    if sign:
        local[step] = sign.count("^") - sign.count("_")
    return step, local.get(step, default)


def parse_bar(bar, fifths):
    # Clef changes are read from printed symbols at their exact x position.
    bar = re.sub(r"[\s():T-]", "", bar).lstrip("12")
    local = {}
    onset, carry = Fraction(0), Fraction(1)
    events = []
    while bar:
        match = CHORD.match(bar)
        if not match:
            raise ValueError(f"Unsupported support ABC at {bar[:12]!r}")
        group, length, broken = match.groups()
        bar = bar[match.end():]
        if "/" in length:
            top, bottom = length.split("/")
            units = Fraction(int(top or "1"), int(bottom or "2"))
        else:
            units = Fraction(int(length or "1"))
        duration = carry * units / 2
        carry = Fraction(1)
        if broken:
            duration *= Fraction(3 if broken == ">" else 1, 2)
            carry = Fraction(1 if broken == ">" else 3, 2)
        kind, dots = LENGTHS[duration]
        if group == "z":
            notes = [(None, 0)]
        else:
            members = group.strip("[]")
            tokens = [m[0] for m in PITCH.finditer(members)]
            if "".join(tokens) != members:
                raise ValueError("Unsupported chord member")
            notes = [pitch_value(t, fifths, local) for t in tokens]
        for step, alter in notes:
            events.append((onset, step, alter, kind, dots))
        onset += duration
    if carry != 1 or not events:
        raise ValueError("Incomplete support measure")
    return events, onset


def parse_voices(abc, count):
    if re.search(r"(?m)^L:1/8\s*$", abc) is None:
        raise ValueError("Unexpected ABC length unit")
    fifths = KEYS[re.search(r"(?m)^K:(\S+)", abc)[1]]
    sections = re.split(r"(?m)^V:(\d+) *$", clean_abc(abc))
    if sections[1::2] != ["1", "2"]:
        raise ValueError("Expected exactly one ABC voice per staff")
    voices = [[parse_bar(bar, fifths) for bar in text.split("|")[:count]] for text in sections[2::2]]
    if len(voices[0]) != count or [b[1] for b in voices[0]] != [b[1] for b in voices[1]]:
        raise ValueError("ABC voice durations disagree")
    return fifths, voices


def printed_events(page, groups):
    centers = [(idx, staff, top, gap) for idx, sysrow in enumerate(groups)
               for staff, (top, gap) in enumerate(sysrow["staff"])]
    clefs = defaultdict(list)
    glyphs = []
    dot_count = 0
    for span in page.get_texttrace():
        for code, _, (x, y), box in span["chars"]:
            if code in DOTS:
                dot_count += 1
            if code not in HEADS and code not in RESTS and code not in CLEFS:
                continue
            system, staff, top, gap = min(centers, key=lambda c: abs((y - c[2]) / c[3] - 2))
            if code in CLEFS:
                clefs[system, staff].append((x, CLEFS[code]))
                continue
            # PDF character origin is the left edge. Use the advance box center.
            position = (box[0] + box[2]) / 2
            half_steps = (top + 4 * gap - y) * 2 / gap
            if abs(half_steps - round(half_steps)) > 0.05:
                raise ValueError("Glyph does not land on a line or half-space")
            glyphs.append((system, staff, position, round(half_steps), code))

    by_bar = defaultdict(list)
    for system, staff, x, steps, code in glyphs:
        base = max((pos, base) for pos, base in clefs[system, staff] if pos < x)[1]
        xs = groups[system]["x"]
        bar = bisect_right(xs, x) - 1
        if not 0 <= bar < len(xs) - 1:
            raise ValueError("Glyph outside printed measure")
        step = None if code in RESTS else base + steps
        shape = RESTS[code] if code in RESTS else HEADS[code]
        by_bar[system, staff, bar].append((x, step, base, shape))
    return by_bar, dot_count


def align_bar(abc, glyphs, gap, ident):
    # Match unisons in printed order. A second in a chord may displace its
    # notehead horizontally, so the pitch is part of the match key.
    available = defaultdict(list)
    for x, step, base, shape in sorted(glyphs, reverse=True):
        available[step, shape].append((x, base))
    aligned = []
    for onset, step, alter, kind, dots in abc:
        shape = kind if step is None else max(4, kind)
        if not available[step, shape]:
            raise ValueError(f"Missing glyph {ident} at {onset}: step={step}, kind={kind}, "
                             f"remaining={[(k, len(v)) for k, v in available.items() if v]}")
        x, base = available[step, shape].pop()
        if aligned:
            prior_x, prior_onset = aligned[-1][:2]
            if onset > prior_onset and x <= prior_x:
                raise ValueError(f"Nonmonotonic onsets at {ident}")
            if onset == prior_onset and abs(x - prior_x) > 1.6 * gap:
                raise ValueError(f"Dispersed chord at {ident}")
        aligned.append((x, onset, base, step, alter, kind, dots))
    if any(available.values()):
        raise ValueError(f"Unmatched glyph at {ident}")
    return aligned


def render_system(page, group, path):
    top, space = group["staff"][0]
    bottom, gap = group["staff"][-1]
    xs = group["x"]
    factor = SPACE / space
    clip = fitz.Rect(xs[0] - space, top - 6 * space, xs[-1] + space, bottom + 10 * gap)
    pix = page.get_pixmap(matrix=fitz.Matrix(factor, factor), clip=clip, colorspace=fitz.csGRAY, alpha=False)
    pix.save(str(path))
    crops = strips(path, True, False, True)
    if len(crops) != 2:
        raise ValueError(f"Failed two-staff strip check: {path}")
    return crops, factor, pix.x


def build_page(index, source):
    with fitz.open(stream=source["pdf"], filetype="pdf") as doc:
        page = doc[0]
        groups = systems(page)
        count = sum(len(s["x"]) - 1 for s in groups)
        fifths, voices = parse_voices(source["abc_notation"], count)
        printed, dot_count = printed_events(page, groups)
        stats = Counter()
        rows = []
        offset = 0
        for i, group in enumerate(groups):
            if len(group["staff"]) != 2 or not group["same"] or group["printed"] not in (None, offset + 1):
                raise ValueError(f"Support layout changed: {index}, system {i + 1}")
            key = f"msu_s{index:03d}_p01_sys{i+1:02d}"
            path = SUPPORT / f"{key}.png"
            crops, factor, origin = render_system(page, group, path)
            data = {}
            n_bars = len(group["x"]) - 1
            for j, (image, geometry) in enumerate(crops):
                left, _, scale, _ = geometry
                labels = []
                for k in range(n_bars):
                    abc, _ = voices[j][offset + k]
                    matches = align_bar(abc, printed[i, j, k], group["staff"][j][1], (key, j, k))
                    for position, _, base, step, alter, kind, dots in matches:
                        x = (position * factor - origin - left) * scale
                        y = MID if step is None else MID + 2 * SPACE - (step - base) * SPACE / 2
                        if not (0 <= x < image.shape[1] and 0 < y < 126):
                            raise ValueError(f"Off-strip label {key} ({x}, {y})")
                        labels.append([x, y, int(step is None), kind, dots, 0, alter + 2, base, fifths, 0])
                        stats["rests" if step is None else "notes"] += 1
                        stats["dots"] += dots
                data[f"im{j}"] = image
                data[f"labels{j}"] = np.asarray(labels, dtype=np.float32).reshape(-1, 10)
            cache = SUPPORT / f"{key}.npz"
            np.savez_compressed(cache, **data)
            rows.append({"id": key, "bars": n_bars, "image_sha256": sha256(path),
                         "cache_sha256": sha256(cache), "events": len(data["labels0"]) + len(data["labels1"])})
            offset += n_bars
        if stats["notes"] + stats["rests"] != sum(map(len, printed.values())) or stats["dots"] != dot_count:
            raise ValueError(f"Glyph coverage mismatch for {index}: {stats}, PDF dots {dot_count}")
    return {
        "index": index, "song_id": source["song_id"], "page": 1, "bars": count, "fifths": fifths,
        "pdf_sha256": sha256_bytes(source["pdf"]), "page_sha256": sha256_bytes(source["images"][0]["bytes"]),
        "abc_sha256": sha256_bytes(source["abc_notation"].encode()), **stats, "systems": rows,
    }


def main():
    cv2.setNumThreads(1)
    rows, _, regions, _ = check_inputs()
    manifest = read_json(PANEL)
    for rel, digest in manifest["parquet_sha256"].items():
        if sha256(WORK / "data" / rel) != digest:
            raise ValueError(f"Dataset checksum mismatch: {rel}")
    with (WORK / "work/audit.csv").open(encoding="utf-8-sig", newline="") as handle:
        blocked = {row["song_id"] for row in csv.DictReader(handle)}
    testing = {r["song_id"] for r in rows}
    frozen = {row["song_id"]: row for row in manifest["page_units"]}
    SUPPORT.mkdir(exist_ok=True, parents=True)
    pages, test_sequences = [], {}
    index = 0
    support_sequences = {}
    for path in sorted((WORK / "data/nested").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2, columns=["song_id", "abc_notation", "pdf", "images"]):
            for source in batch.to_pylist():
                index += 1
                song = source["song_id"]
                if song in testing:
                    test_sequences[song] = note_sequences(source["abc_notation"])
                if song in frozen:
                    record = frozen[song]
                    image = source["images"][record["page"] - 1]["bytes"]
                    if (sha256_bytes(image) != record["page_sha256"]
                            or sha256_bytes(source["pdf"]) != record["pdf_sha256"]):
                        raise ValueError("A locked test page changed")
                if index not in SUPPORT_IDS:
                    continue
                if song in blocked:
                    raise ValueError(f"Support/test collision at {song}")
                info = build_page(index, source)
                pages.append(info)
                support_sequences[song] = note_sequences(source["abc_notation"], info["bars"])
                print(index, len(info["systems"]), "systems", info["notes"], "notes",
                      info["rests"], "rests", info["dots"], "dots", flush=True)
    if index != 150 or len(support_sequences) != 5 or len(test_sequences) != 90:
        raise ValueError("Unexpected split size")
    review = screen_passages(support_sequences, test_sequences, rows, regions)
    lock(SUPPORT / "manifest.json", {
        "revision": manifest["dataset_revision"], "panel_sha256": sha256(PANEL),
        "selection": "First page of five distinct non-candidate two-staff scores with one voice per staff, supported ABC and a full glyph alignment.",
        "supervision": "Printed PDF noteheads/rests and clefs aligned to ABC by bar, staff, diatonic step, glyph class and order. Includes every system on each support page.",
        "excluded_song_ids": len(blocked), "tested_song_ids": len(testing),
        "score_id_collisions": 0, "shared_20_note_windows_in_test_systems": 0,
        "outside_test_systems": review,
        "overlap_screen": "Voice-wise ABC written letters with octave marks. Ignores alterations and durations.",
        "pages": pages,
    })


if __name__ == "__main__":
    main()
