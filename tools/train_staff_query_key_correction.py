"""Train and calibrate key-signature corrections on work-disjoint native scores."""
import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from prepare_staff_query_grandstaff import SHARED, archive_scores
from prepare_staff_query_multiwork_rhythm import DEST as MULTIWORK
from staff_query_accidental_state import B1AccidentalState, propose_pitch
from staff_query_b1_refiner import REFINER_DIR
from staff_query_data import save, strips
from staff_query_key_correction import KeySignatureHead, key_candidates, key_crop
from train_staff_query_native_accidentals import DEST as ACCIDENTAL, load, tensor

DEST = REFINER_DIR / "key_correction"


def opening_key(raw):
    part = ET.fromstring(raw).find("part")
    keys = {int(node.findtext("fifths")) for node in part.findall("measure/attributes/key")
            if node.find("fifths") is not None}
    if len(keys) > 1:
        return None
    return next(iter(keys), 0)


def extract():
    source = MULTIWORK / "source.json"
    rows = {row["identity"]: row for row in json.loads(source.read_bytes())["rows"]}
    labels = {}
    for identity, raw in archive_scores():
        if identity in rows:
            if hashlib.sha256(raw).hexdigest() != rows[identity]["source_sha256"]:
                raise ValueError(f"MusicXML changed for {identity}")
            key = opening_key(raw)
            if key is not None and -7 <= key <= 7:
                labels[identity] = key
    shards = defaultdict(dict)
    for row in rows.values():
        if row["identity"] in labels:
            shards[row["shard"]][row["row"]] = row
    samples = defaultdict(list)
    with tempfile.TemporaryDirectory(prefix="staff-key-") as scratch:
        image = Path(scratch) / "score.jpg"
        for shard, entries in shards.items():
            offset = 0
            for batch in pq.ParquetFile(SHARED / shard).iter_batches(batch_size=128, columns=["image"]):
                for index, item in enumerate(batch.to_pylist()):
                    row = entries.get(offset+index)
                    if row is None:
                        continue
                    file = ACCIDENTAL / row["stage"] / row["cache"]
                    if not file.exists():
                        continue
                    content = item["image"]["bytes"]
                    if hashlib.sha256(content).hexdigest() != row["image_sha256"]:
                        raise ValueError(f"Image changed for {row['identity']}")
                    image.write_bytes(content)
                    sections = strips(image, True, False)
                    for staff_id, staff in load(file).items():
                        crop = key_crop(sections[int(staff_id)-1][0], int(staff["xy"][:, 0].min())*4)
                        samples[row["stage"]].append((crop, labels[row["identity"]],
                                                      row["cache"], staff_id))
                offset += batch.num_rows
    DEST.mkdir(parents=True, exist_ok=True)
    for stage, data in samples.items():
        crops, target, files, ids = zip(*data, strict=True)
        path = DEST / (stage+".npz")
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, crops=np.stack(crops), target=target, files=files, ids=ids)
        temporary.replace(path)
        print(stage, len(data), flush=True)
    save(DEST / "source.json", dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                   counts={stage: len(data) for stage, data in samples.items()}))


@torch.inference_mode()
def validation_data():
    checkpoint = ACCIDENTAL / "best.pt"
    accidental = B1AccidentalState(checkpoint)
    with np.load(DEST / "validation.npz") as archive:
        crops = torch.as_tensor(archive["crops"], device="cuda")
        target = torch.as_tensor(archive["target"], device="cuda")
        staves = []
        for name, staff_id in zip(archive["files"], archive["ids"], strict=True):
            data = tensor(load(ACCIDENTAL / "validation" / name)[staff_id])
            score, candidate = propose_pitch(accidental.model, data, accidental.memory)
            baseline = torch.where(score >= accidental.threshold, candidate, data["baseline"])
            staves.append((data, baseline, accidental.model.logits(data)))
    return accidental.model, crops, target, staves


@torch.inference_mode()
def validate(head, development):
    accidental, crops, labels, staves = development
    confidence, key = head(crops).softmax(1).max(1)
    key -= 7
    rows = []
    old_keys = []
    for i, (data, baseline, logits) in enumerate(staves):
        current = data["key"][0]
        old_keys.append(current)
        candidate, score, _, _ = key_candidates(accidental, data, baseline, key[i], logits)
        target = data["target"]
        valid = target >= 0
        rows.append(torch.stack((confidence[i].expand_as(score), score, (key[i] != current).expand_as(score),
                                 candidate == target, baseline == target), 1)[valid])
    key_score, score, different, corrected, baseline = torch.cat(rows).T
    trials = []
    for key_cutoff in (.4, .5, .6, .7, .8, .9, .95, .99, 1.01):
        for note_cutoff in (.5, .65, .75, .85, .9, .95, .99):
            mask = (key_score >= key_cutoff) & (score >= note_cutoff) & different.bool()
            correct = int(torch.where(mask, corrected, baseline).sum())
            trials.append((correct, key_cutoff, note_cutoff, int(mask.sum())))
    correct, key_cutoff, note_cutoff, changed = max(trials)
    return dict(correct=correct, baseline=int(baseline.sum()), total=len(baseline), changed=changed,
                key_correct=int((key == labels).sum()), key_baseline=int((torch.stack(old_keys) == labels).sum()),
                key_total=len(labels), thresholds=dict(key=key_cutoff, note=note_cutoff))


def train(steps):
    torch.manual_seed(77141)
    development = validation_data()
    with np.load(DEST / "train.npz") as source:
        crops = torch.as_tensor(source["crops"], device="cuda")
        target = torch.as_tensor(source["target"], device="cuda")+7
    model = KeySignatureHead().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    records, best = [], (-1, -1)
    for step in range(1, steps+1):
        model.train()
        idx = torch.randint(len(crops), (64,), device="cuda")
        loss = F.cross_entropy(model(crops[idx]), target[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 and step != steps:
            continue
        record = dict(step=step, **validate(model.eval(), development))
        records.append(record)
        print(record, flush=True)
        save(DEST / "training.json", records)
        score = (record["correct"], record["key_correct"])
        if score > best:
            best = score
            temporary = DEST / "best.tmp"
            torch.save(dict(**record, weights=model.state_dict(),
                            accidental_sha256=hashlib.sha256((ACCIDENTAL/"best.pt").read_bytes()).hexdigest()),
                       temporary)
            temporary.replace(DEST / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("extract", "train"))
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    extract() if args.command == "extract" else train(args.steps)
