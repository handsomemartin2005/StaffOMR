"""Render GrandStaff-LMX source scores from disjoint works with glyph-center labels."""
import argparse
import hashlib
import json
import random
import re
import sys
import tarfile
from collections import defaultdict
from fractions import Fraction
from pathlib import PurePosixPath
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import verovio

from staff_query_data import HEIGHT, LETTERS, MID, OUT, RATIOS, ROOT, TYPES, note_clef_bases, save, strips
from staff_ten_per_dataset import MANIFEST


DEST = OUT / "grandstaff_source"
SHARED = ROOT / "data/shared_training_sources"
ARCHIVE = SHARED / "grandstaff-lmx.2024-02-12.tar.gz"
NS = {"svg": "http://www.w3.org/2000/svg"}


def work(identity):
    return PurePosixPath(identity).parent.as_posix()


def archive_scores():
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for item in archive:
            if item.name.endswith(".musicxml"):
                name = item.name.split("/", 1)[1].removesuffix(".musicxml")
                yield name, archive.extractfile(item).read()


def source_plan(train_count, validation_count):
    panel = json.loads(MANIFEST.read_bytes())["pages"]
    refs = {hashlib.sha256(ET.tostring(ET.parse(ROOT / item["reference"]).getroot())).digest()
            for page in panel if page["dataset"] == "GrandStaff-LMX" for item in page["items"]}
    splits = {name: (SHARED / f"samples.{name}.txt").read_text().split()
              for name in ("train", "dev", "test")}
    matched = defaultdict(set)
    test_ids = set(splits["test"])
    for identity, data in archive_scores():
        if identity in test_ids:
            digest = hashlib.sha256(ET.tostring(ET.fromstring(data))).digest()
            if digest in refs:
                matched[digest].add(identity)
    if set(matched) != refs:
        raise ValueError("No official test identity for at least one frozen reference")
    excluded = {work(identity) for names in matched.values() for identity in names}
    validation_pool = {work(identity) for identity in splits["dev"] if work(identity) not in excluded}
    rng = random.Random(77141)
    validation_works = set(rng.sample(sorted(validation_pool), min(30, len(validation_pool))))
    plan = {}
    for stage, split, maximum in (("train", "train", train_count), ("validation", "dev", validation_count)):
        by_excerpt = defaultdict(list)
        for identity in splits[split]:
            piece = work(identity)
            if piece in excluded or (piece in validation_works) != (stage == "validation"):
                continue
            measure_range = re.search(r"_m-\d+-\d+$", identity)
            if measure_range:
                by_excerpt[piece, measure_range.group()].append(identity)
        pool = [rng.choice(choices) for choices in by_excerpt.values()]
        plan[stage] = rng.sample(pool, min(maximum, len(pool)))
    if not plan["train"] or not plan["validation"]:
        raise ValueError("The disjoint GrandStaff-LMX source split is empty")
    plan["excluded_test_works"] = sorted(excluded)
    plan["frozen_manifest_sha256"] = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    return plan


def note_attributes(part):
    based = note_clef_bases(part)
    attributes = {}
    division = 1
    key = 0
    for index, node in enumerate((n for m in part.findall("measure") for n in m), 1):
        if node.tag == "attributes":
            division = int(node.findtext("divisions", str(division)))
            key = int(node.findtext("key/fifths", str(key)))
        if node.tag != "note":
            continue
        identifier = f"event-{index}"
        node.set("id", identifier)
        pitch = node.find("pitch")
        rest = node.find("rest") is not None
        if node.get("print-object") == "no" or (pitch is None and not rest):
            continue
        grace = node.find("grace") is not None
        actual = int(node.findtext("time-modification/actual-notes", "1"))
        normal = int(node.findtext("time-modification/normal-notes", "1"))
        ratio = next((i for i, (a, b) in enumerate(RATIOS) if Fraction(b, a) == Fraction(normal, actual)), -1)
        length = Fraction(int(node.findtext("duration", "0")), division)
        dots = min(3, len(node.findall("dot")))
        typ = node.findtext("type")
        if typ not in TYPES and rest:
            typ = next((name for i, name in enumerate(TYPES) if Fraction(2)**(i - 4) == length), None)
        if typ not in TYPES:
            continue
        if not grace and ratio >= 0:
            calculated = Fraction(2)**(TYPES.index(typ) - 4) * (2 - Fraction(1, 2**dots)) * Fraction(normal, actual)
            if calculated != length:
                ratio = -1
        base = based[node]
        alter = 0 if rest else int(float(pitch.findtext("alter", "0")))
        diatonic = None if rest else 7 * int(pitch.findtext("octave")) + LETTERS.index(pitch.findtext("step"))
        attributes[identifier] = (int(rest), TYPES.index(typ), dots, ratio, alter + 2, base, key, int(grace),
                                  length, diatonic)
    return attributes


def render(data, destination, toolkit, rasterize):
    root = ET.fromstring(data)
    parts = root.findall("part")
    if len(parts) != 1:
        return None
    attributes = note_attributes(parts[0])
    if not toolkit.loadData(ET.tostring(root, encoding="unicode")):
        return None
    svg = toolkit.renderToSVG(1)
    tree = ET.fromstring(svg)
    viewport = tree.find("svg:svg", NS)
    margin = viewport.find("svg:g[@class='page-margin']", NS)
    if margin is None:
        return None
    translation = re.fullmatch(r"translate\((-?\d+),\s*(-?\d+)\)", margin.get("transform", ""))
    if translation is None:
        return None
    x_offset, y_offset = map(int, translation.groups())
    _, _, width, height = map(float, viewport.get("viewBox").split())
    png = rasterize(svg_string=svg, background="white")
    gray = cv2.imdecode(np.frombuffer(bytes(png), np.uint8), cv2.IMREAD_GRAYSCALE)
    image = destination.with_suffix(".png")
    if not cv2.imwrite(str(image), gray):
        raise OSError(f"Could not write {image}")
    sections = strips(image)
    if len(sections) != 2:
        return None
    rows = [[], []]
    offsets = []
    for box in margin.iterfind(".//svg:g", NS):
        identifier = box.get("id", "").removeprefix("bbox-")
        if not box.get("id", "").startswith("bbox-event-") or identifier not in attributes or len(box) != 1:
            continue
        rect = box[0]
        if rect.tag != f"{{{NS['svg']}}}rect":
            continue
        x = (float(rect.get("x")) + float(rect.get("width"))/2 + x_offset) * gray.shape[1]/width
        y = (float(rect.get("y")) + float(rect.get("height"))/2 + y_offset) * gray.shape[0]/height
        staff = min(range(len(sections)), key=lambda i: abs(y-sections[i][1][1]))
        im, (left, mid, scale) = sections[staff]
        x = (x-left)*scale
        y = MID+(y-mid)*scale
        *label, length, diatonic = attributes[identifier]
        if diatonic is not None:
            offsets.append(abs(y-(MID+16-4*(diatonic-label[5]))))
        if 0 <= x < im.shape[1] and 3 < y < HEIGHT-3:
            rows[staff].append([x, y, *label])
    counts = sum(len(labels) for labels in rows)
    if not counts or not offsets or np.median(offsets) > 2.5:
        return None
    arrays = {f"im{i}": section[0] for i, section in enumerate(sections)}
    arrays.update({f"y{i}": np.asarray(labels, np.float32).reshape(-1, 10) for i, labels in enumerate(rows)})
    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(destination.with_suffix(".npz"))
    return dict(positions=counts, labeled=len(attributes), median_pitch_row_error=float(np.median(offsets)))


def generate(train_count, validation_count):
    sys.path.insert(0, str(DEST / "deps"))
    from resvg_py import svg_to_bytes

    DEST.mkdir(exist_ok=True, parents=True)
    plan = source_plan(train_count, validation_count)
    save(DEST / "manifest.json", plan)
    lookup = {identity: (stage, index) for stage in ("train", "validation")
              for index, identity in enumerate(plan[stage])}
    toolkit = verovio.toolkit()
    toolkit.setOptions(dict(svgBoundingBoxes=True, adjustPageHeight=True, breaks="none", pageWidth=6000, scale=55))
    completed = []
    processed = 0
    for identity, raw in archive_scores():
        if identity not in lookup:
            continue
        stage, index = lookup[identity]
        path = DEST / stage / f"{index:04}"
        path.parent.mkdir(exist_ok=True)
        try:
            diagnostics = render(raw, path, toolkit, svg_to_bytes)
        except (AttributeError, ValueError, ZeroDivisionError):
            diagnostics = None
        processed += 1
        if diagnostics is not None:
            completed.append(dict(stage=stage, index=index, identity=identity,
                                  source_sha256=hashlib.sha256(raw).hexdigest(), **diagnostics))
        if processed % 50 == 0 or processed == len(lookup):
            print("rendered", len(completed), "/", processed, "of", len(lookup), flush=True)
    save(DEST / "rendered.json", completed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=600)
    parser.add_argument("--validation", type=int, default=100)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    generate(args.train, args.validation)
