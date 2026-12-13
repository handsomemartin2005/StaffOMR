"""Generate positioned source supervision with MuseScore's Leland engraving."""
import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF, archive_scores, note_attributes, work
from staff_query_data import HEIGHT, MID, SPACE, save, strips


DEST = GRANDSTAFF / "musescore"
MSCORE = Path("C:/Program Files/MuseScore 4/bin/MuseScore4.exe")
NOTEHEADS = {0xE0A0, 0xE0A1, 0xE0A2, 0xE0A3, 0xE0A4}
RESTS = set(range(0xE4E2, 0xE4EB))
SCALE = 2.5


def extract(pdf, labels, destination):
    import pymupdf

    arrays, positions, retained = {}, 0, set()
    with pymupdf.open(pdf) as doc:
        for page_index, page in enumerate(doc):
            pix = page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), alpha=False)
            # Event IDs use only the green and blue channels. Red keeps glyphs black.
            gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)[:, :, 0]
            image = destination.with_name(f"{destination.name}-p{page_index}.png")
            if not cv2.imwrite(str(image), gray):
                raise OSError(f"Could not write {image}")
            sections = strips(image)
            if not sections or len(sections) % 2:
                return None
            rows = [[] for _ in sections]
            boxes = page.get_bboxlog()
            for span in page.get_texttrace():
                color = span["color"]
                if span["font"] != "Leland" or not isinstance(color, tuple) or len(color) != 3:
                    continue
                red, green, blue = (round(channel*255) for channel in color)
                identifier = f"event-{red*65536 + green*256 + blue}"
                if identifier not in labels or identifier in retained:
                    continue
                attributes = labels[identifier]
                rest, *_, clef, key, grace, duration, degree = attributes
                for char in span["chars"]:
                    code, _, origin, extent = char
                    if code not in (RESTS if rest else NOTEHEADS):
                        continue
                    box = boxes[span["seqno"]][1] if len(span["chars"]) == 1 else extent
                    xp = SCALE*(box[0] + box[2])/2
                    yp = SCALE*((box[1]+box[3])/2 if rest else origin[1])
                    candidates = [(i, (yp-middle)*scale + MID)
                                  for i, (_, (_, middle, scale)) in enumerate(sections)]
                    if rest:
                        index, y = min(candidates, key=lambda item: abs(item[1]-MID))
                    else:
                        expected = MID + 2*SPACE - (degree-clef)*SPACE/2
                        index, y = min(candidates, key=lambda item: abs(item[1]-expected))
                        if abs(y-expected) > 2.5:
                            continue
                        y = expected
                    strip, (left, _, scale) = sections[index]
                    x = (xp-left)*scale
                    if 0 <= x < strip.shape[1] and 3 <= y < HEIGHT-3:
                        rows[index].append([x, y, *attributes[:8]])
                        retained.add(identifier)
                        break
            for (strip, _), events in zip(sections, rows, strict=True):
                index = len(arrays)//2
                arrays[f"im{index}"] = strip
                arrays[f"y{index}"] = np.asarray(events, dtype=np.float32).reshape(-1, 10)
                positions += len(events)
    if positions >= .9*len(labels) and positions:
        temporary = destination.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(destination.with_suffix(".npz"))
        return dict(positions=positions, labeled=len(labels), staves=len(arrays)//2)
    return None


def engrave(jobs):
    if not jobs:
        return
    job = DEST / "jobs.json"
    save(job, jobs)
    try:
        result = subprocess.run([str(MSCORE), "-j", str(job)], timeout=240,
                                stdout=subprocess.DEVNULL)
        if result.returncode == 0:
            return
    except subprocess.TimeoutExpired:
        pass
    remaining = [entry for entry in jobs if not Path(entry["out"]).is_file()]
    if len(jobs) == 1:
        print("engraving failed", jobs[0]["in"], flush=True)
        return
    middle = (len(remaining)+1)//2
    engrave(remaining[:middle])
    engrave(remaining[middle:])


def prepare(train_count, validation_count):
    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    source = json.loads((GRANDSTAFF / "manifest.json").read_bytes())
    excluded = set(source["excluded_test_works"])
    rng = random.Random(77141)
    selected = {}
    for stage, count in (("train", train_count), ("validation", validation_count)):
        pool = [row for row in metadata if row["stage"] == stage]
        for row in rng.sample(pool, min(count, len(pool))):
            if row["identity"] not in source[stage] or work(row["identity"]) in excluded:
                raise ValueError(f"Source split mismatch for {row['identity']}")
            selected[row["identity"]] = row
    jobs = []
    pending = []
    for identity, raw in archive_scores():
        if identity not in selected:
            continue
        row = selected[identity]
        if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError(f"Source score changed for {identity}")
        stem = DEST / row["stage"] / f"{row['index']:04}"
        stem.parent.mkdir(parents=True, exist_ok=True)
        root = ET.fromstring(raw)
        part = root.find("part")
        labels = note_attributes(part)
        for note in part.findall("measure/note"):
            identifier = note.get("id")
            if identifier in labels:
                note.set("color", f"#{int(identifier.split('-')[-1]):06x}")
        xml, pdf = stem.with_suffix(".musicxml"), stem.with_suffix(".pdf")
        if not pdf.is_file():
            ET.ElementTree(root).write(xml, encoding="utf-8", xml_declaration=True)
            jobs.append({"in": str(xml), "out": str(pdf)})
        pending.append((row, labels, stem, pdf))
        if len(pending) == len(selected):
            break
    if len(pending) != len(selected):
        raise ValueError("Some source scores are missing from the archive")
    for start in range(0, len(jobs), 60):
        engrave(jobs[start:start+60])
        print("attempted engraving", min(start+60, len(jobs)), "/", len(jobs), flush=True)
    completed = []
    for index, (row, labels, stem, pdf) in enumerate(pending, 1):
        result = extract(pdf, labels, stem) if pdf.is_file() else None
        if result is not None:
            completed.append(dict(stage=row["stage"], index=row["index"], identity=row["identity"],
                                  source_sha256=row["source_sha256"], **result))
        if index % 50 == 0 or index == len(pending):
            print("verified", len(completed), "/", index, flush=True)
    save(DEST / "rendered.json", completed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=320)
    parser.add_argument("--validation", type=int, default=80)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    sys.path.append(str(GRANDSTAFF / "deps"))
    prepare(args.train, args.validation)
