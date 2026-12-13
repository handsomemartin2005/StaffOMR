"""Extract aligned event supervision from work-disjoint original GrandStaff scores."""
import argparse
import hashlib
import json
import random
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF, SHARED, archive_scores, work
from prepare_staff_query_native_rhythm import DEST as NATIVE, extract_score, part_groups, reader
from staff_query_data import save
from staff_ten_per_dataset import MANIFEST
from train_staff_query_pitch_fusion import EXPERT


DEST = NATIVE / "multiwork"
INDEX = GRANDSTAFF / "native_index.json"
FIELDS = {"xy", "hidden", "confidence", "original", "duration_original", "duration_target",
          "event_logits", "rhythm_pixels"}


def select(rows, train_limit):
    rng = random.Random(77141)
    passages = defaultdict(lambda: defaultdict(list))
    train, validation = [], []
    for row in rows:
        if row["stage"] == "validation":
            validation.append(row)
            continue
        identity = row["identity"]
        excerpt = re.search(r"_m-\d+-\d+$", identity)
        passages[work(identity)][excerpt[0] if excerpt else Path(identity).name].append(row)
    pools = [[rng.choice(choices) for choices in groups.values()] for groups in passages.values()]
    for pool in pools:
        rng.shuffle(pool)
    while pools and len(train) < train_limit:
        rng.shuffle(pools)
        for pool in pools[:train_limit-len(train)]:
            train.append(pool.pop())
        pools = [pool for pool in pools if pool]
    return train + validation


def extract(train_limit, source_output=None):
    index = json.loads(INDEX.read_bytes())
    panel_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if index["manifest_sha256"] != panel_hash:
        raise ValueError("Native source index belongs to a different fixed panel")
    rows = select(index["rows"], train_limit)
    reference_rows = {row["identity"]: row for row in rows}
    groups = {}
    for identity, raw in archive_scores():
        if identity in reference_rows:
            if hashlib.sha256(raw).hexdigest() != reference_rows[identity]["source_sha256"]:
                raise ValueError(f"Source MusicXML changed for {identity}")
            groups[identity] = part_groups(ET.fromstring(raw).find("part"))
    if set(groups) != set(reference_rows):
        raise ValueError("Missing MusicXML for some indexed images")
    network = reader()
    provenance = dict(index_sha256=hashlib.sha256(INDEX.read_bytes()).hexdigest(),
                      manifest_sha256=panel_hash, expert_sha256=hashlib.sha256(EXPERT.read_bytes()).hexdigest())
    by_shard = defaultdict(dict)
    for row in rows:
        by_shard[row["shard"]][row["row"]] = row
    totals = {"train": Counter(), "validation": Counter()}
    accepted = []
    with tempfile.TemporaryDirectory(prefix="staff-native-") as scratch:
        image = Path(scratch) / "source.jpg"
        for shard, indices in sorted(by_shard.items()):
            file = SHARED / shard
            if hashlib.sha256(file.read_bytes()).hexdigest() != index["shards"][shard]:
                raise ValueError(f"Native image shard changed: {shard}")
            offset = 0
            for batch in pq.ParquetFile(file).iter_batches(batch_size=100, columns=["image"]):
                for column, item in enumerate(batch.to_pylist()):
                    row = indices.get(offset+column)
                    if row is None:
                        continue
                    content = item["image"]["bytes"]
                    if hashlib.sha256(content).hexdigest() != row["image_sha256"]:
                        raise ValueError(f"JPEG changed for {row['identity']}")
                    stage = row["stage"]
                    key = hashlib.sha256(row["identity"].encode()).hexdigest()[:24]
                    target = DEST / stage / (key+".npz")
                    cache = target.with_suffix(".json")
                    if cache.is_file():
                        observed = json.loads(cache.read_bytes())
                    else:
                        image.write_bytes(content)
                        arrays, events, matches = extract_score(network, image, groups[row["identity"]])
                        observed = dict(events=events, aligned=matches, **provenance)
                        if arrays:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            keep = {name: value for name, value in arrays.items() if name.split(":", 1)[1] in FIELDS}
                            temporary = target.with_suffix(".tmp.npz")
                            np.savez_compressed(temporary, **keep)
                            temporary.replace(target)
                            observed["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
                        save(cache, observed)
                    if any(observed[key] != value for key, value in provenance.items()):
                        raise ValueError(f"Cache provenance changed for {row['identity']}")
                    totals[stage].update(scores=1, events=observed["events"], aligned=observed["aligned"])
                    if "sha256" in observed:
                        accepted.append(dict(row, cache=target.name, sha256=observed["sha256"],
                                             events=observed["events"], aligned=observed["aligned"]))
                    if sum(counts["scores"] for counts in totals.values()) % 100 == 0:
                        print({name: dict(counts) for name, counts in totals.items()}, flush=True)
                offset += batch.num_rows
    if sum(counts["scores"] for counts in totals.values()) != len(rows):
        raise ValueError("Native extraction did not visit every selected image")
    save(source_output or DEST / "source.json", dict(**provenance, stats=totals, rows=accepted))
    print({name: dict(counts) for name, counts in totals.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=1600)
    parser.add_argument("--source-output", type=Path, help="Write a separate manifest while reusing validated alignment caches")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    extract(args.train, args.source_output)
