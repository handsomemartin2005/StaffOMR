"""Tune the staff-relative pitch grammar on work-disjoint original scores."""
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

from prepare_staff_query_grandstaff import SHARED, archive_scores
from prepare_staff_query_multiwork_rhythm import DEST as MULTIWORK
from prepare_staff_query_native_rhythm import align, part_groups
from staff_query_accidental_state import B1AccidentalState
from staff_query_b1_refiner import B1EventRefiner, B1PitchFusion, B1RefinedReader, PITCHES, REFINER_DIR, refine_staff
from staff_query_clef_glyphs import B1ClefGlyphDecoder
from staff_query_data import save
from staff_query_native_pitch import pitch_change_band, pitch_inputs
from staff_ten_per_dataset import MANIFEST
from train_staff_query_b1_refiner import batch
from train_staff_query_native_rhythm import load
from train_staff_query_pitch_fusion import EXPERT


DEST = REFINER_DIR / "native_pitch"


@torch.inference_mode()
def extract(expert=EXPERT, destination=DEST, *, source=None):
    source = source or MULTIWORK / "source.json"
    source_data = json.loads(source.read_bytes())
    if source_data["manifest_sha256"] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest():
        raise ValueError("Native pitch alignments belong to a different fixed panel")
    rows = source_data["rows"]
    replay = expert != EXPERT
    by_work = {row["identity"]: row for row in rows}
    references = {}
    for identity, xml in archive_scores():
        row = by_work.get(identity)
        if row is not None:
            if hashlib.sha256(xml).hexdigest() != row["source_sha256"]:
                raise ValueError(f"MusicXML changed for {identity}")
            references[identity] = part_groups(ET.fromstring(xml).find("part"), pitch=True)
    clef = B1ClefGlyphDecoder(REFINER_DIR / "clef_glyphs/inline.pt")
    accidental_path = REFINER_DIR / "accidental_state/state.pt"
    residual_path = accidental_path.parent / "native/best.pt" if replay else None
    accidental = B1AccidentalState(accidental_path, residual_path)
    fusion = B1PitchFusion(REFINER_DIR / "pitch_fusion/best.pt")
    network = B1RefinedReader(print_checkpoint=expert)
    by_shard = defaultdict(dict)
    for row in rows:
        by_shard[row["shard"]][row["row"]] = row
    stats = {s: dict(scores=0, staves=0, labeled=0) for s in ("train", "validation")}
    with tempfile.TemporaryDirectory(prefix="staff-pitch-") as scratch:
        image = Path(scratch) / "image.jpg"
        for shard, shard_rows in by_shard.items():
            offset = 0
            for images in pq.ParquetFile(SHARED / shard).iter_batches(batch_size=128, columns=["image"]):
                for index, raw in enumerate(images.to_pylist()):
                    row = shard_rows.get(offset+index)
                    if row is None:
                        continue
                    content = raw["image"]["bytes"]
                    if hashlib.sha256(content).hexdigest() != row["image_sha256"]:
                        raise ValueError(f"Image changed for {row['identity']}")
                    stage = row["stage"]
                    image.write_bytes(content)
                    _, context, hand = network.base.predict(image, return_context=True, rhythm_context=True,
                                                            capture_event_pitch=True)
                    cached = {} if replay else load(MULTIWORK / stage / row["cache"])
                    data = {}
                    for staff in context:
                        base = staff["events"]
                        staff_id = base[0]["staff"]
                        prior = cached.get(str(staff_id))
                        if hand or (not replay and prior is None):
                            continue
                        matches = align(references[row["identity"]].get(staff_id, []), base)
                        events = refine_staff(network.model, staff, False, network.threshold, pitch_fusion=fusion,
                                              clef_decoder=clef, accidental_decoder=accidental)
                        inputs = pitch_inputs(staff, events, clef)
                        if not replay and not np.array_equal(inputs["xy"].cpu().numpy(), prior["xy"]):
                            raise ValueError(f"Event coordinates differ for {row['identity']}")
                        target = np.full(len(base), -1, dtype=np.int64)
                        for event, label in matches.items():
                            if 0 <= label[4] < PITCHES and (replay or np.array_equal(label[:4], prior["duration_target"][event])):
                                target[event] = label[4]
                        if (target >= 0).any():
                            data.update({f"{staff_id}:{name}": value.cpu().numpy() for name, value in inputs.items()})
                            data[f"{staff_id}:target"] = target
                            stats[stage]["staves"] += 1
                            stats[stage]["labeled"] += int((target >= 0).sum())
                    if data:
                        path = destination / stage / row["cache"]
                        path.parent.mkdir(parents=True, exist_ok=True)
                        tmp = path.with_suffix(".tmp.npz")
                        np.savez_compressed(tmp, **data)
                        tmp.replace(path)
                        stats[stage]["scores"] += 1
                        if stats[stage]["scores"] % 200 == 0:
                            print(stats, flush=True)
                offset += images.num_rows
    save(destination / "source.json", dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                           expert_sha256=hashlib.sha256(expert.read_bytes()).hexdigest(),
                                           stats=stats))
    print(stats, flush=True)


@torch.inference_mode()
def validation_predictions(model, development):
    rows = []
    for start in range(0, len(development), 8):
        staves = development[start:start+8]
        data, groups = batch(staves)
        confidence, candidate = model(data, groups, len(staves)).max(1)
        target = data["target"]
        valid = target >= 0
        rows.append(torch.stack((confidence, candidate, target, data["original"]), 1)[valid])
    return torch.cat(rows).T


def validate(model, development):
    confidence, candidate, target, old = validation_predictions(model, development)
    trials = []
    for threshold in (.35, .45, .5, .55, .6, .65, .7, .75, .85, .9, 1.01):
        predicted = torch.where(confidence >= threshold, candidate, old)
        trials.append((int((predicted == target).sum()), threshold, int((predicted != old).sum())))
    correct, threshold, changed = max(trials)
    return dict(threshold=threshold, correct=correct, changed=changed, baseline=int((old == target).sum()), total=len(old))


def calibrate_changes(destination):
    checkpoint = destination / "best.pt"
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = B1EventRefiner(**state["options"]).cuda().eval()
    model.load_state_dict(state["weights"])
    development = [staff for path in sorted((destination / "validation").glob("*.npz"))
                   for staff in load(path).values()]
    confidence, candidate, target, old = validation_predictions(model, development)
    eligible = (old >= 0) & (candidate != old)
    bands = pitch_change_band(old, candidate)
    cutoffs = sorted({.35, .45, .5, .55, .6, .65, .7, .75, .85, .9, .95, .99, 1.01,
                      state["threshold"]})
    new = old.clone()
    by_band = []
    for band in range(3):
        mask = eligible & (bands == band)
        correct_old = old[mask] == target[mask]
        correct_candidate = candidate[mask] == target[mask]
        scores = confidence[mask]
        count, cutoff = max((int(torch.where(scores >= cut, correct_candidate, correct_old).sum()), cut)
                            for cut in cutoffs)
        use = mask & (confidence >= cutoff)
        new[use] = candidate[use]
        by_band.append(dict(threshold=cutoff, eligible=int(mask.sum()), correct=count,
                            original=int(correct_old.sum()), changed=int(use.sum())))
    uniform = torch.where(eligible & (confidence >= state["threshold"]), candidate, old)
    result = dict(total=len(old), uniform_correct=int((uniform == target).sum()),
                  calibrated_correct=int((new == target).sum()), bands=by_band)
    save(destination / "change_calibration.json", result)
    temporary = destination / "calibrated.tmp"
    torch.save(dict(state, change_thresholds=[row["threshold"] for row in by_band],
                    calibration_parent_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()), temporary)
    temporary.replace(destination / "calibrated.pt")
    print(result, flush=True)


def train(steps, destination=DEST):
    source = destination / "source.json"
    metadata = json.loads(source.read_bytes())
    train_rows, development = ([staff for path in sorted((destination / stage).glob("*.npz")) for staff in load(path).values()]
                               for stage in ("train", "validation"))
    torch.manual_seed(77141)
    rng = np.random.default_rng(77141)
    base = torch.load(REFINER_DIR / "aligned_full/best.pt", weights_only=True, map_location="cpu")
    model = B1EventRefiner(**base["options"]).cuda()
    model.load_state_dict(base["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0004)
    history, best = [], -1
    for step in range(1, steps+1):
        staves = [train_rows[i] for i in rng.integers(len(train_rows), size=12)]
        data, groups = batch(staves)
        model.train()
        output, proposal, _ = model(data, groups, len(staves), return_components=True)
        valid = data["target"] >= 0
        target = data["target"][valid, None]
        failed = (data["target"][valid] != data["original"][valid]).float()
        probability = output[valid].gather(1, target)[:, 0]
        candidate = proposal[valid].gather(1, target)[:, 0]
        loss = -(probability.clamp_min(1e-8).log()*(1+failed)).mean()
        loss -= .15*candidate.clamp_min(1e-8).log().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % 100 and step != steps:
            continue
        result = dict(step=step, **validate(model.eval(), development))
        history.append(result)
        save(destination / "training.json", history)
        print(result, flush=True)
        if result["correct"] > best:
            best = result["correct"]
            torch.save(dict(**result, weights=model.state_dict(), options=base["options"],
                            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                            expert_sha256=metadata.get("expert_sha256") if destination != DEST else None),
                       destination / "best.tmp")
            (destination / "best.tmp").replace(destination / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("extract", "train", "calibrate-changes"))
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--expert", type=Path, help="Replay source scores with the chosen B1 event expert")
    parser.add_argument("--source", type=Path, help="Read native alignments from this manifest")
    parser.add_argument("--destination", type=Path, help="Write this run to a separate checkpoint directory")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    expert = args.expert.resolve() if args.expert is not None else EXPERT
    destination = args.destination or (DEST if args.expert is None else DEST / hashlib.sha256(expert.read_bytes()).hexdigest())
    if args.command == "extract":
        extract(expert, destination, source=args.source)
    elif args.command == "train":
        train(args.steps, destination)
    else:
        calibrate_changes(destination)
