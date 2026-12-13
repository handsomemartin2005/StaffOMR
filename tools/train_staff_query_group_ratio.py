"""Fit triplet-span decisions on native and rendered source scores."""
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
from prepare_staff_query_native_rhythm import align, part_groups
from staff_query_b1 import B1Reader
from staff_query_b1_refiner import B1TupletDecoder, REFINER_DIR, staff_inputs
from staff_query_data import save, strips
from staff_query_repaired import RepairedReader
from staff_query_tuplets import (TRIPLET_RATIOS, TupletGroupFusion, group_event_probability,
                                group_ratio_features, ratio_changes)
from train_staff_query_native_rhythm import load
from train_staff_query_tuplets import part_tuplet_groups


DEST = REFINER_DIR / "tuplet_marks"


def native_staves(manifest, reader=None, decoder=None, *, annotated_spans=False):
    shards = defaultdict(dict)
    for row in manifest["rows"]:
        shards[row["shard"]][row["row"]] = row
    references = {}
    groups = {}
    if reader is not None:
        source = {row["identity"]: row for row in manifest["rows"]}
        for identity, raw in archive_scores():
            if identity not in source:
                continue
            if hashlib.sha256(raw).hexdigest() != source[identity]["source_sha256"]:
                raise ValueError(f"Source MusicXML changed for {identity}")
            part = ET.fromstring(raw).find("part")
            references[identity] = part_groups(part, note_index=annotated_spans)
            if annotated_spans:
                groups[identity] = part_tuplet_groups(part)
        if references.keys() != source.keys():
            raise ValueError("Missing MusicXML for some native source images")
    with tempfile.TemporaryDirectory(prefix="staff-triplet-") as scratch:
        image = Path(scratch) / "score.jpg"
        for shard, rows in shards.items():
            offset = 0
            for batch in pq.ParquetFile(SHARED / shard).iter_batches(batch_size=128, columns=["image"]):
                for index, source in enumerate(batch.to_pylist()):
                    row = rows.get(offset+index)
                    if row is None:
                        continue
                    content = source["image"]["bytes"]
                    if hashlib.sha256(content).hexdigest() != row["image_sha256"]:
                        raise ValueError(f"Source image changed for {row['identity']}")
                    image.write_bytes(content)
                    if reader is not None:
                        _, context, hand = reader.predict(image, return_context=True,
                                                          rhythm_context=True, capture_event_pitch=True)
                        if hand:
                            continue
                        for staff in context:
                            staff_id = staff["events"][0]["staff"]
                            matches = align(references[row["identity"]].get(staff_id, []), staff["events"])
                            if matches:
                                data = staff_inputs(staff, hand=False, rhythm=True)
                                target = np.full((len(staff["events"]), 4), -1, dtype=np.int64)
                                for index, values in matches.items():
                                    target[index] = values[:4]
                                data.update(duration_target=target, staff_pixels=staff["staff_pixels"],
                                            event_logits=staff["event_logits"], rhythm_pixels=staff["rhythm_pixels"])
                                if annotated_spans:
                                    index_to_event = {values[4]: index for index, values in matches.items()}
                                    membership = []
                                    for group in groups[row["identity"]].get(staff_id, []):
                                        matched = [index_to_event[note] for note in group if note in index_to_event]
                                        if len(matched) >= 2 and len(matched)*3 >= len(group)*2:
                                            mask = np.zeros(len(target), dtype=bool)
                                            mask[matched] = True
                                            membership.append(mask)
                                    data.update(ratio=target[:, 2], membership=np.asarray(membership, dtype=bool).reshape(-1, len(target)))
                                    yield row["stage"], "native_replay", data, None
                                else:
                                    tensors = {key: torch.as_tensor(value, device="cuda") for key, value in data.items()}
                                    data["duration_original"] = decoder.corrected_durations(tensors).cpu().numpy()
                                    yield row["stage"], "native_replay", data, tensors["duration_original"]
                        continue
                    sections = strips(image, True, False)
                    path = MULTIWORK / row["stage"] / row["cache"]
                    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                        raise ValueError(f"Source alignment changed for {row['identity']}")
                    for key, staff in load(path).items():
                        staff["staff_pixels"] = sections[int(key)-1][0]
                        yield row["stage"], "native", staff, None
                offset += batch.num_rows


def rendered_staves(decoder):
    for stage in ("train", "validation"):
        for path in sorted((REFINER_DIR / "stem_duration" / stage).glob("*.npz")):
            target = load(path)
            raw = load(DEST / stage / path.name)
            for staff in target.values():
                matching = [row for row in raw.values() if row["xy"].shape == staff["xy"].shape
                            and (row["xy"] == staff["xy"]).all() and (row["hidden"] == staff["hidden"]).all()]
                if len(matching) != 1:
                    continue
                data = {name: torch.as_tensor(value, device="cuda") for name, value in matching[0].items()}
                staff["duration_original"] = decoder.corrected_durations(data).cpu().numpy()
                staff["staff_pixels"] = matching[0]["staff_pixels"]
                yield stage, "rendered", staff, None


@torch.inference_mode()
def collect(decoder, manifest, reader=None):
    training = defaultdict(list)
    development = defaultdict(list)
    for source in (native_staves(manifest, reader, decoder), rendered_staves(decoder)):
        for stage, domain, staff, before_group in source:
            data = {name: torch.as_tensor(value, device="cuda") for name, value in staff.items()}
            data["hand"] = torch.zeros_like(data["confidence"])
            if before_group is not None:
                data["duration_original"] = before_group
            output, marks = decoder.model(data)
            if before_group is not None:
                data["duration_original"] = torch.as_tensor(staff["duration_original"], device="cuda")
            features, masks, current, eligible = group_ratio_features(output, marks, data, data["duration_original"])
            target = data["duration_target"][:, 2]
            positive = torch.isin(target, target.new_tensor(TRIPLET_RATIOS))
            known = eligible & (positive | (target == 0))
            if stage == "validation":
                development[domain].append((features, masks, current, known, positive))
                continue
            labeled = (masks & known).sum(1)
            ratio = (masks & positive & known).sum(1) / labeled.clamp_min(1)
            valid = (labeled >= 2) & (labeled * 5 >= masks.sum(1) * 4) & ((ratio == 0) | (ratio == 1))
            training[domain].append(torch.cat((features[valid], ratio[valid, None]), 1))
    return {domain: torch.cat(rows) for domain, rows in training.items()}, development


@torch.inference_mode()
def validate(model, development):
    grids = (.35, .5, .6, .7, .8, .9, .95, .975, .99, 1.01)
    observations = {}
    for domain, staves in development.items():
        rows = []
        for features, masks, current, known, reference in staves:
            p = group_event_probability(model(features), masks)
            rows.append(torch.stack((p, current, masks.any(0), reference), 1)[known])
        p, current, eligible, reference = torch.cat(rows).T
        observations[domain] = p, current.bool(), eligible.bool(), reference.bool()
    candidates = []
    for add_cut in grids:
        for remove_cut in grids:
            thresholds = dict(add=add_cut, remove=remove_cut)
            result = {}
            for domain, (p, current, eligible, reference) in observations.items():
                add, remove = ratio_changes(p, current, eligible, thresholds)
                pred = (current | add) & ~remove
                result[domain] = dict(total=len(p), baseline=int((current == reference).sum()),
                                      predicted=int((pred == reference).sum()), added=int(add.sum()),
                                      removed=int(remove.sum()), positive=int(reference.sum()),
                                      prior_positive=int((current & reference).sum()),
                                      correct_positive=int((pred & reference).sum()))
            if any(row["correct_positive"] < row["prior_positive"] for row in result.values()):
                continue
            gain = sum((row["predicted"]-row["baseline"])/row["total"] for row in result.values())/len(result)
            candidates.append((gain, add_cut, remove_cut, result))
    gain, add_cut, remove_cut, result = max(candidates, key=lambda item: item[:3])
    return dict(gain_pct=gain*100, thresholds=dict(add=add_cut, remove=remove_cut), domains=result)


def train(steps, expert=None):
    marks = DEST / "marks.pt"
    base = DEST / "ratio.pt"
    source = MULTIWORK / "source.json"
    decoder = B1TupletDecoder(marks, base)
    reader = B1Reader(reader=RepairedReader(print_checkpoint=expert)) if expert is not None else None
    training, development = collect(decoder, json.loads(source.read_bytes()), reader)
    training = {domain: rows.clone() for domain, rows in training.items()}
    print("labeled spans", {domain: (len(rows), int(rows[:, -1].sum())) for domain, rows in training.items()}, flush=True)
    torch.manual_seed(77141)
    model = TupletGroupFusion().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    result_name = "group_ratio" if expert is None else "group_ratio_replay"
    best, history = -1., []
    for step in range(1, steps+1):
        samples = torch.cat([rows[torch.randint(len(rows), (512,), device="cuda")]
                             for rows in training.values()])
        target = samples[:, -1]
        loss = F.binary_cross_entropy_with_logits(model(samples[:, :-1]), target, pos_weight=target.new_tensor(3.))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 and step != steps:
            continue
        result = dict(step=step, **validate(model, development))
        history.append(result)
        save(DEST / f"{result_name}_training.json", history)
        print(result, flush=True)
        if result["gain_pct"] > best:
            best = result["gain_pct"]
            temporary = DEST / f"{result_name}.tmp"
            torch.save(dict(weights=model.state_dict(), marks_sha256=hashlib.sha256(marks.read_bytes()).hexdigest(),
                            ratio_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),
                            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                            expert_sha256=None if expert is None else hashlib.sha256(expert.read_bytes()).hexdigest(),
                            **result), temporary)
            temporary.replace(DEST / f"{result_name}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--expert", type=Path, help="Align source events to this expert's current predictions")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train(args.steps, args.expert)
