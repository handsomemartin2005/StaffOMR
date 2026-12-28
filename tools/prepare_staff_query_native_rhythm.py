"""Align original GrandStaff training images to symbolic duration labels."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF, SHARED, note_attributes, work
from staff_query_b1_refiner import B1RefinedReader, NATURAL, REFINER_DIR, refine_staff, staff_inputs
from staff_query_data import MID, ROOT, SPACE, save
from staff_ten_per_dataset import MANIFEST


NATIVE = ROOT / "data/ijcv_samples/grandstaff-lmx-train1000"
DEST = REFINER_DIR / "native_rhythm"


def reference_groups(path):
    return part_groups(ET.parse(path).getroot().find("part"))


WRITTEN_ACCIDENTALS = {"flat-flat": 1, "double-flat": 1, "flat": 2, "natural": 3,
                       "sharp": 4, "double-sharp": 5, "sharp-sharp": 5}


def part_groups(part, *, pitch=False, written_accidental=False, event_attributes=False, note_index=False):
    annotations = note_attributes(part)
    groups = defaultdict(lambda: defaultdict(list))
    measure_start = 0.
    index = 0
    for measure in part.findall("measure"):
        for note in measure.findall("note"):
            index += 1
            attrs = annotations.get(note.get("id"))
            default = note.get("default-x")
            if attrs is None or default is None:
                continue
            rest, typ, dots, ratio, alter, clef, key, grace, _, degree = attrs
            staff = int(note.findtext("staff", "1"))
            position = round((measure_start+float(default))/3)
            symbol = -1 if rest else round((MID+2*SPACE-(degree-clef)*SPACE/2)/4)
            target = (typ, dots, ratio, grace)
            if pitch:
                target += (-1 if rest else (degree//7 + 1)*12 + NATURAL[degree % 7] + alter-2,)
            if written_accidental:
                mark = note.find("accidental")
                visible = mark is not None and mark.get("print-object") != "no"
                target += (WRITTEN_ACCIDENTALS.get(mark.text, -1) if visible else 0,)
            if event_attributes:
                target += (alter, clef, key)
            if note_index:
                target += (index,)
            groups[staff][position].append((symbol, target))
        measure_start += float(measure.get("width", "0"))
    return {staff: sorted(columns.items()) for staff, columns in groups.items()}


@torch.inference_mode()
def extract_score(network, image, groups):
    _, staffs, hand = network.base.predict(image, return_context=True, rhythm_context=True,
                                          capture_event_pitch=True)
    arrays, events_count, aligned = {}, 0, 0
    if hand or len(staffs) > 2:
        return arrays, events_count, aligned
    for staff in staffs:
        base = staff["events"]
        staff_id = base[0]["staff"]
        events_count += len(base)
        matches = align(groups.get(staff_id, []), base)
        if not matches:
            continue
        events = refine_staff(network.model, staff, hand, network.threshold, tuplet_decoder=network.tuplets)
        data = staff_inputs(dict(staff, events=events), hand=False, rhythm=True)
        target = np.full((len(events), 4), -1, dtype=np.int64)
        for index, attributes in matches.items():
            target[index] = attributes
        data.update(rhythm_pixels=staff["rhythm_pixels"], event_logits=staff["event_logits"],
                    duration_target=target)
        arrays.update({f"{staff_id}:{name}": value for name, value in data.items()})
        aligned += len(matches)
    return arrays, events_count, aligned


def event_columns(events):
    groups = defaultdict(list)
    for index, event in enumerate(events):
        symbol = -1 if event["pitch"] == "R" else event["y"]//4
        groups[event["x"]].append((symbol, index))
    return sorted(groups.items())


def normalized_positions(groups):
    x = np.array([position for position, _ in groups], dtype=np.float64)
    return (x-x[0]) / max(1, x[-1]-x[0])


def monotone_alignment(reference, observed, position_weight):
    if not reference or not observed:
        return {}
    ref_counts = [Counter(symbol for symbol, _ in group) for _, group in reference]
    obs_counts = [Counter(symbol for symbol, _ in group) for _, group in observed]
    ref_x, obs_x = normalized_positions(reference), normalized_positions(observed)
    ref_size = np.asarray([count.total() for count in ref_counts])
    obs_size = np.asarray([count.total() for count in obs_counts])
    overlap = np.array([[(a&b).total() for b in obs_counts] for a in ref_counts])
    mismatch = ref_size[:, None]+obs_size[None, :]-2*overlap
    scores = 2*overlap-.75*mismatch-position_weight*abs(ref_x[:, None]-obs_x[None, :])
    scores[overlap == 0] = -np.inf
    rows, cols = scores.shape
    table = np.zeros((rows+1, cols+1))
    move = np.zeros((rows+1, cols+1), dtype=np.int8)
    table[1:, 0] = -.75*ref_size.cumsum()
    table[0, 1:] = -.75*obs_size.cumsum()
    for i in range(1, rows+1):
        for j in range(1, cols+1):
            diagonal = table[i-1, j-1]+scores[i-1, j-1]
            delete = table[i-1, j]-.75*ref_size[i-1]
            insert = table[i, j-1]-.75*obs_size[j-1]
            best = max(diagonal, delete, insert)
            table[i, j] = best
            move[i, j] = 0 if best == diagonal else 1 if best == delete else 2

    matches = {}
    i, j = rows, cols
    while i and j:
        direction = move[i, j]
        if direction == 0:
            labels = defaultdict(set)
            for symbol, target in reference[i-1][1]:
                labels[symbol].add(target)
            for symbol, index in observed[j-1][1]:
                if len(labels[symbol]) == 1 and obs_counts[j-1][symbol] == ref_counts[i-1][symbol]:
                    matches[index] = (i-1, next(iter(labels[symbol])))
        i -= direction != 2
        j -= direction != 1
    return matches


def align(reference, events):
    observed = event_columns(events)
    weak = monotone_alignment(reference, observed, 2)
    strong = monotone_alignment(reference, observed, 9)
    concordant = {index: target for index, (column, target) in weak.items()
                  if strong.get(index) == (column, target)}
    return concordant if len(concordant) >= .72*sum(len(values) for _, values in reference) else {}


def reader():
    return B1RefinedReader(print_checkpoint=GRANDSTAFF / "events/best.pt",
                           tuplet_checkpoint=REFINER_DIR / "tuplet_marks/marks.pt",
                           ratio_checkpoint=REFINER_DIR / "tuplet_marks/ratio.pt")


@torch.inference_mode()
def audit(limit):
    path = GRANDSTAFF / "musescore"
    rows = [row for row in json.loads((path/"rendered.json").read_bytes())
            if row["stage"] == "validation" and row["staves"] == 2]
    network, totals = reader(), Counter()
    for row in rows[:limit]:
        stem = path / "validation" / f"{row['index']:04}"
        groups = reference_groups(stem.with_suffix(".musicxml"))
        _, staffs, hand = network.base.predict(stem.with_name(stem.name+"-p0.png"),
                                               return_context=True)
        totals["scores"] += 1
        with np.load(stem.with_suffix(".npz")) as gold:
            for staff in staffs:
                events = staff["events"]
                staff_id = events[0]["staff"]
                exact = gold[f"y{staff_id-1}"]
                if not len(exact) or staff_id not in groups:
                    continue
                matches = align(groups[staff_id], events)
                coordinates = np.asarray([(event["x"], event["y"]) for event in events])
                delta = coordinates[:, None]-exact[None, :, :2]
                distance = np.hypot(delta[..., 0]/7, delta[..., 1]/4)
                compatible = np.asarray([e["pitch"] == "R" for e in events])[:, None] == exact[None, :, 2]
                distance[~compatible] = np.inf
                expected = np.asarray(exact[:, (3, 4, 5, 9)], dtype=int)
                i, j = linear_sum_assignment(np.where(distance <= 1, distance, 1000))
                totals.update(reference=len(exact), aligned=len(matches))
                for prediction, reference in zip(i, j, strict=True):
                    if prediction in matches and distance[prediction, reference] <= 1:
                        totals["checked"] += 1
                        totals["duration_agreement"] += int(tuple(expected[reference]) == matches[prediction])
    save(DEST / "alignment_audit.json", dict(totals))
    print(dict(totals), flush=True)


@torch.inference_mode()
def extract():
    plan = json.loads((GRANDSTAFF / "manifest.json").read_bytes())
    manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if plan["frozen_manifest_sha256"] != manifest_hash:
        raise ValueError("GrandStaff source-plan hash differs from the current fixed panel")
    forbidden = set(plan["excluded_test_works"]) | {work(name) for name in plan["validation"]}
    official = set((SHARED / "samples.train.txt").read_text().split())
    manifest = json.loads((NATIVE / "manifest.json").read_bytes())
    rows = [row for row in manifest if row["source_stem"] in official and work(row["source_stem"]) not in forbidden]
    network, stats, accepted = reader(), Counter(), []
    for index, row in enumerate(rows, 1):
        path = NATIVE / (row["sample"]+".png")
        groups = reference_groups(path.with_suffix(".musicxml"))
        arrays, events_count, aligned = extract_score(network, path, groups)
        stats.update(scores=1, events=events_count, aligned=aligned)
        if arrays:
            destination = DEST / "train" / f"{row['sample']}.npz"
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **arrays)
            temporary.replace(destination)
            accepted.append(dict(sample=row["sample"], identity=row["source_stem"], aligned=aligned,
                                 events=events_count, sha256=hashlib.sha256(destination.read_bytes()).hexdigest()))
        if index % 50 == 0 or index == len(rows):
            print(dict(stats), flush=True)
    save(DEST / "source.json", dict(manifest_sha256=manifest_hash, stats=dict(stats), training=accepted))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "extract"])
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.command == "audit":
        audit(args.limit)
    else:
        extract()
