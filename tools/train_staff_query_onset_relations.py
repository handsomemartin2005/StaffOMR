"""Train cross-staff onset relations on work-disjoint GrandStaff-LMX sources."""

import argparse
import hashlib
import json
import random
import tempfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from prepare_staff_query_grandstaff import SHARED, archive_scores, work
from prepare_staff_query_multiwork_rhythm import DEST as MULTIWORK
from prepare_staff_query_native_rhythm import align, part_groups
from staff_query_b1_refiner import REFINER_DIR, event_duration
from staff_query_data import SPACE, save, strips
from staff_query_onset_relations import pair_inputs, relation_head
from staff_ten_per_dataset import MANIFEST
from train_staff_query_native_rhythm import load


def note_times(part):
    divisions = 1
    times = {}
    index = 0
    for number, measure in enumerate(part.findall("measure")):
        cursor = onset = Fraction()
        for node in measure:
            if node.tag == "attributes":
                divisions = int(node.findtext("divisions", str(divisions)))
            elif node.tag in ("backup", "forward"):
                delta = Fraction(int(node.findtext("duration")), divisions)
                cursor += delta if node.tag == "forward" else -delta
            elif node.tag == "note":
                index += 1
                if node.find("chord") is None:
                    onset = cursor
                if node.find("grace") is None:
                    times[index] = number, onset
                    if node.find("chord") is None:
                        cursor += Fraction(int(node.findtext("duration", "0")), divisions)
    return times


def collect(source, train_limit, *, annotations=note_times, make_examples=None):
    manifest = json.loads(source.read_bytes())
    panel_digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if manifest["manifest_sha256"] != panel_digest:
        raise ValueError("Native event labels belong to a different frozen panel")
    train, validation = ([row for row in manifest["rows"] if row["stage"] == stage]
                         for stage in ("train", "validation"))
    if {work(row["identity"]) for row in train} & {work(row["identity"]) for row in validation}:
        raise ValueError("Training and validation works overlap")
    train = random.Random(77141).sample(train, min(train_limit, len(train)))
    rows = {row["identity"]: row for row in train + validation}
    references = {}
    for identity, raw in archive_scores():
        if identity in rows:
            if hashlib.sha256(raw).hexdigest() != rows[identity]["source_sha256"]:
                raise ValueError(f"Reference changed for {identity}")
            part = ET.fromstring(raw).find("part")
            references[identity] = part_groups(part, note_index=True), annotations(part)
    if references.keys() != rows.keys():
        raise ValueError("Missing MusicXML references")
    shards = defaultdict(dict)
    for row in rows.values():
        shards[row["shard"]][row["row"]] = row

    samples = defaultdict(list)
    counts = defaultdict(int)
    with tempfile.TemporaryDirectory(prefix="staff-onset-") as temporary:
        image = Path(temporary) / "image.jpg"
        for shard, entries in shards.items():
            offset = 0
            for batch in pq.ParquetFile(SHARED / shard).iter_batches(batch_size=128, columns=["image"]):
                for index, record in enumerate(batch.to_pylist()):
                    row = entries.get(offset + index)
                    if row is None:
                        continue
                    stage = row["stage"]
                    content = record["image"]["bytes"]
                    cached = MULTIWORK / stage / row["cache"]
                    if (hashlib.sha256(content).hexdigest() != row["image_sha256"] or
                            hashlib.sha256(cached.read_bytes()).hexdigest() != row["sha256"]):
                        raise ValueError(f"Native input changed for {row['identity']}")
                    image.write_bytes(content)
                    sections = strips(image, True, False)
                    geometry = [transform for _, transform in sections]
                    cached_staves = load(cached)
                    if len(geometry) != 2 or set(cached_staves) != {"1", "2"}:
                        continue
                    groups, timing = references[row["identity"]]
                    events, targets = [], []
                    for staff, (left, _, scale) in enumerate(geometry, 1):
                        cache = cached_staves[str(staff)]
                        detected = [dict(x=int(x), y=int(y), pitch="R" if pitch < 0 else "note",
                                         duration=str(event_duration(duration)), typ=int(duration[0]))
                                    for (x, y), pitch, duration in zip(cache["xy"] * 4, cache["original"],
                                                                     cache["duration_original"], strict=True)]
                        matches = align(groups.get(staff, []), detected)
                        events.extend((left + event["x"] / scale, staff, event) for event in detected)
                        targets.extend(timing.get(matches[i][-1]) if i in matches else None for i in range(len(detected)))
                    spacing = np.median([SPACE / transform[2] for transform in geometry])
                    if make_examples is None:
                        a, b, inputs = pair_inputs(events, spacing)
                        valid = np.asarray([targets[i] is not None and targets[j] is not None for i, j in zip(a, b)], dtype=bool)
                        labels = np.asarray([targets[i] == targets[j] for i, j in zip(a[valid], b[valid])], dtype=np.float32)
                        examples = inputs[valid], labels
                    else:
                        examples = make_examples(sections, events, targets)
                    if len(examples[1]):
                        samples[stage].append(examples)
                        counts[stage] += 1
                offset += batch.num_rows
    return {stage: tuple(np.concatenate(values) for values in zip(*samples[stage], strict=True))
            for stage in ("train", "validation")}, dict(counts)


def train(source, destination, train_limit):
    data, counts = collect(source, train_limit)
    torch.manual_seed(77141)
    model = relation_head()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    x, y = (torch.from_numpy(values) for values in data["train"])
    development, labels = (torch.from_numpy(values) for values in data["validation"])
    for _ in range(15):
        for batch in torch.randperm(len(x)).split(512):
            loss = F.binary_cross_entropy_with_logits(model(x[batch])[:, 0], y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    def measure(predicted):
        positives = labels.bool()
        matches = (predicted & positives).sum().item()
        return dict(f1=2 * matches / max(1, predicted.sum().item() + positives.sum().item()),
                    matches=matches, predicted=predicted.sum().item(), positive=positives.sum().item())

    with torch.inference_mode():
        probability = model(development)[:, 0].sigmoid()
    threshold = max((.35, .45, .5, .55, .65, .75), key=lambda cut: measure(probability >= cut)["f1"])
    result = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), excerpts=counts,
                  pairs={stage: len(values[0]) for stage, values in data.items()}, threshold=threshold,
                  learned=measure(probability >= threshold), fixed_distance=measure(development[:, 1] <= .5))
    destination.mkdir(parents=True, exist_ok=True)
    save(destination / "training.json", result)
    torch.save(dict(**result, weights=model.state_dict()), destination / "best.pt")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=MULTIWORK / "source_4800.json")
    parser.add_argument("--destination", type=Path, default=REFINER_DIR / "onset_relations")
    parser.add_argument("--train-limit", type=int, default=1200)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    train(args.source, args.destination, args.train_limit)
