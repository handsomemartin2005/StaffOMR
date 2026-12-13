"""Train clef localization with exact positions from the same rendered staff images."""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import torch
import verovio
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF, NS, archive_scores
from staff_query_b1 import H1_BASES
from staff_query_b1_refiner import REFINER_DIR
from staff_query_clef_glyphs import ClefGlyphHead, clef_peaks, header_peak
from staff_query_data import CLEFS, HEIGHT, MID, SPACE, save, strips
from train_staff_query_tuplet_marks import XLINK, engraving

DEST = REFINER_DIR / "clef_glyphs"
GLYPHS = {"#E050": "G", "#E062": "F", "#E05C": "C", "#E07A": "G", "#E07B": "C", "#E07C": "F"}


def centers(margin, sections, transform):
    dx, dy, sx, sy = transform
    labels = [[] for _ in sections]
    for node in margin.iterfind(".//svg:g[@class='clef']", NS):
        glyph = node.find("svg:use", NS)
        box = node.find("svg:g/svg:rect", NS)
        if glyph is None or box is None:
            continue
        sign = GLYPHS.get(glyph.get(XLINK, "").split("-")[0])
        anchor = re.search(r"translate\((-?\d+),\s*(-?\d+)\)", glyph.get("transform", ""))
        if sign is None or anchor is None:
            continue
        x = (float(box.get("x")) + float(box.get("width"))/2 + dx)*sx
        y = (int(anchor[2])+dy)*sy
        staff = min(range(len(sections)), key=lambda i: abs(y - sections[i][1][1]))
        strip, (left, middle, scale) = sections[staff]
        x, y = (x-left)*scale, MID+(y-middle)*scale
        line = round((MID + 2 * SPACE - y)/SPACE)
        base = CLEFS[sign] - 2*line
        if 0 <= x < strip.shape[1] and 0 <= y < HEIGHT and 0 <= line <= 4 and base in H1_BASES:
            labels[staff].append((x, y, H1_BASES.index(base)))
    return labels


def extract():
    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    lookup = {row["identity"]: row for row in metadata}
    toolkit = verovio.toolkit()
    toolkit.setOptions(dict(svgBoundingBoxes=True, adjustPageHeight=True, breaks="none", pageWidth=6000, scale=55))
    counts = Counter()
    for identity, raw in archive_scores():
        if identity not in lookup:
            continue
        row = lookup[identity]
        if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError(f"Source score changed for {identity}")
        stage, index = row["stage"], row["index"]
        image = GRANDSTAFF / stage / f"{index:04}.png"
        _, margin, sections, transform = engraving(raw, image, toolkit)
        labels = centers(margin, sections, transform)
        dest = DEST / stage / f"{index:04}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"image{i}": strip for i, (strip, _) in enumerate(sections)}
        arrays.update({f"clef{i}": np.asarray(rows, np.float32).reshape(-1, 3) for i, rows in enumerate(labels)})
        np.savez_compressed(dest, **arrays)
        counts["scores"] += 1
        counts["centers"] += sum(map(len, labels))
        counts["printed_changes"] += sum(max(0, len(staff)-1) for staff in labels)
        if counts["scores"] % 200 == 0:
            print(dict(counts), flush=True)
    save(DEST / "data.json", dict(counts))
    print(dict(counts), flush=True)


def augment():
    sys.path.insert(0, str(GRANDSTAFF / "deps"))
    from resvg_py import svg_to_bytes

    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    rng = np.random.default_rng(77141)
    selected = {}
    for stage, count in (("train", 240), ("validation", 84)):
        pool = [r for r in metadata if r["stage"] == stage]
        selected.update({pool[i]["identity"]: pool[i] for i in rng.choice(len(pool), count, replace=False)})
    toolkit = verovio.toolkit()
    toolkit.setOptions(dict(svgBoundingBoxes=True, adjustPageHeight=True, breaks="none", pageWidth=6000, scale=55))
    totals = Counter()
    for identity, raw in archive_scores():
        if identity not in selected:
            continue
        row = selected[identity]
        document = ET.fromstring(raw)
        measures = document.findall("part/measure")
        if len(measures) < 3:
            continue
        staff = int(rng.integers(1, 3))
        original = next((c.findtext("sign") for c in measures[0].findall("attributes/clef")
                         if c.get("number", "1") == str(staff)), None)
        if original not in ("G", "F"):
            continue
        at = int(rng.integers(1, len(measures)-1))
        changed = "G" if original == "F" else "F"
        updates = [(at, changed)]
        if at + 1 < len(measures) - 1 and rng.random() < .55:
            updates.append((int(rng.integers(at + 1, len(measures))), original))
        for index, kind in updates:
            attrs = measures[index].find("attributes")
            if attrs is None:
                attrs = ET.Element("attributes")
                measures[index].insert(0, attrs)
            for previous in attrs.findall("clef"):
                if previous.get("number", "1") == str(staff):
                    attrs.remove(previous)
            clef = ET.SubElement(attrs, "clef", number=str(staff))
            ET.SubElement(clef, "sign").text = kind
            ET.SubElement(clef, "line").text = "2" if kind == "G" else "4"
        modified = ET.tostring(document, encoding="unicode")
        if not toolkit.loadData(modified):
            continue
        svg = toolkit.renderToSVG(1)
        tree = ET.fromstring(svg)
        viewport = tree.find("svg:svg", NS)
        margin = viewport.find("svg:g[@class='page-margin']", NS)
        dx, dy = map(int, re.findall(r"-?\d+", margin.get("transform")))
        _, _, width, height = map(float, viewport.get("viewBox").split())
        raw_png = svg_to_bytes(svg_string=svg, background="white")
        gray = cv2.imdecode(np.frombuffer(bytes(raw_png), np.uint8), cv2.IMREAD_GRAYSCALE)
        dest = DEST / ("inline_" + row["stage"]) / f"{row['index']:04}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest.with_suffix(".png")), gray)
        sections = strips(dest.with_suffix(".png"), normalize_paper=True)
        if len(sections) != 2:
            continue
        labels = centers(margin, sections, (dx, dy, gray.shape[1]/width, gray.shape[0]/height))
        if not any(len(group) > 1 for group in labels):
            continue
        arrays = {f"image{i}": strip for i, (strip, _) in enumerate(sections)}
        arrays.update({f"clef{i}": np.asarray(group, np.float32).reshape(-1, 3)
                       for i, group in enumerate(labels)})
        np.savez_compressed(dest.with_suffix(".npz"), **arrays)
        totals[row["stage"]] += 1
        totals["inline"] += sum(max(0, len(group)-1) for group in labels)
    save(DEST / "inline_data.json", dict(totals))
    print(dict(totals), flush=True)


def source(stage):
    rows = []
    for path in sorted((DEST / stage).glob("*.npz")):
        with np.load(path) as archive:
            for key in archive.files:
                if key.startswith("image"):
                    rows.append((archive[key], archive["clef" + key[5:]]))
    return rows


def batch(rows, rng, inline=False):
    images = np.zeros((len(rows), HEIGHT, 240), np.uint8)
    target = np.zeros((len(rows), len(H1_BASES), HEIGHT//4, 60), np.bool_)
    for i, (image, centers) in enumerate(rows):
        if inline and len(centers) > 1 and rng.random() < .7:
            index = int(rng.integers(1, len(centers)))
            start = int(sorted(centers[:, 0])[index] - rng.integers(45, 195))
        else:
            start = int(rng.integers(-32, 10)) if rng.random() < .65 else int(
                rng.integers(0, max(1, image.shape[1]-240)))
        a, b = max(0, start), min(image.shape[1], start+240)
        images[i, :, a-start:b-start] = image[:, a:b]
        for x, y, clef in centers:
            x = int(round((x-start)/4))
            y = int(round(y/4))
            if 0 <= x < 60 and 0 <= y < HEIGHT//4:
                target[i, int(clef), y, x] = True
    pixels = torch.as_tensor(images, device="cuda")[:, None].float()/255
    pixels = (pixels*torch.empty((len(rows), 1, 1, 1), device="cuda").uniform_(.75, 1.25) +
              torch.randn_like(pixels)*.02).clamp(0, 1)
    return pixels, torch.as_tensor(target, device="cuda")


@torch.inference_mode()
def validate(model, development):
    votes = []
    for image, visible in development:
        pixels = torch.as_tensor(image[:, :128], device="cuda")[None, None].float()/255
        clef, score = header_peak(model(pixels)[0], 91)
        known = int(visible[np.argmin(visible[:, 0]), 2]) if len(visible) else -1
        votes.append((score, clef == known, known >= 0))
    scores, matches, labeled = np.asarray(votes).T
    choices = []
    for threshold in (.55, .65, .75, .85, .9, .925, .95, .975, .99, .999):
        accepted = scores >= threshold
        correct = int(matches[accepted].sum())
        errors = int(accepted.sum()) - correct
        choices.append((correct-5*errors, threshold, correct, errors))
    _, threshold, correct, errors = max(choices)
    return dict(threshold=threshold, correct=correct, false_accept=errors, known=int(labeled.sum()))


@torch.inference_mode()
def validate_inline(model, development):
    candidates = {t: Counter() for t in (.5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .99)}
    for image, labels in development:
        pixels = torch.as_tensor(image, device="cuda")[None, None].float()/255
        logits = model(pixels)[0]
        for threshold, scores in candidates.items():
            detected = np.asarray(clef_peaks(logits, threshold)).reshape(-1, 2)
            distance = np.abs(detected[:, None, 0] - labels[None, :, 0])
            valid = (distance <= 12) & (detected[:, None, 1] == labels[None, :, 2])
            rows, cols = linear_sum_assignment(np.where(valid, distance, 1000))
            matched = valid[rows, cols]
            true_inline = labels[:, 0] > 50
            scores.update(correct=int(matched.sum()), false_accept=len(detected)-int(matched.sum()),
                          known=len(labels), inline_labeled=int(true_inline.sum()),
                          correct_inline=int((matched & true_inline[cols]).sum()))
    threshold, counts = max(candidates.items(), key=lambda item: (
        item[1]["correct"] - 5*item[1]["false_accept"], item[0]))
    return dict(threshold=threshold, **counts)


def train(steps, inline=False):
    torch.manual_seed(77141)
    rng = np.random.default_rng(77141)
    training, development = source("train"), source("validation")
    if inline:
        training.extend(source("inline_train") * 2)
        development.extend(source("inline_validation"))
    model = ClefGlyphHead().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0001)
    history = []
    best = -10**9
    for step in range(1, steps+1):
        model.train()
        pixels, target = batch([training[i] for i in rng.integers(len(training), size=16)], rng, inline=inline)
        logits = model(pixels)
        probability = logits.sigmoid()
        mask = F.max_pool2d(target.float(), 3, 1, 1).bool()
        loss = (F.softplus(-logits)*(1-probability).square()*target +
                F.softplus(logits)*probability.square()*~mask).sum()/max(1, int(target.sum()))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 100 and step != steps:
            continue
        evaluation = validate_inline if inline else validate
        record = dict(step=step, inline=inline, **evaluation(model.eval(), development))
        history.append(record)
        label = "inline" if inline else "best"
        save(DEST / ("inline_training.json" if inline else "training.json"), history)
        print(record, flush=True)
        gain = record["correct"] - 5*record["false_accept"]
        if gain > best:
            best = gain
            temporary = DEST / (label + ".tmp")
            torch.save(dict(weights=model.state_dict(), **record), temporary)
            temporary.replace(DEST / (label + ".pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["extract", "augment", "train"])
    parser.add_argument("--inline", action="store_true")
    parser.add_argument("--steps", type=int, default=750)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.command == "extract":
        extract()
    elif args.command == "augment":
        augment()
    else:
        train(args.steps, inline=args.inline)
