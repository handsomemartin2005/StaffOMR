"""Supervise written accidentals and their measure-local effect on original scores."""
import argparse
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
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
from staff_query_accidental_state import AccidentalStateHead, barlines, clef_segments, measure_index, propose_pitch
from staff_query_b1_refiner import REFINER_DIR
from staff_query_data import save, strips
from train_staff_query_native_pitch import DEST as NATIVE_PITCH
from train_staff_query_native_rhythm import load


DEST = REFINER_DIR / "accidental_state/native"
PARENT = DEST.parent / "state.pt"


def extract(native_pitch_dir=NATIVE_PITCH, destination=DEST, parent=PARENT):
    source = MULTIWORK / "source.json"
    anchors = json.loads((native_pitch_dir / "source.json").read_bytes())
    if anchors["source_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError("Original pitch labels came from a different native index")
    rows = {row["identity"]: row for row in json.loads(source.read_bytes())["rows"]}
    parent_state = torch.load(parent, map_location="cpu", weights_only=True)
    state_model = AccidentalStateHead().cuda().eval()
    state_model.load_state_dict(parent_state["weights"])
    state_threshold = parent_state["threshold"]
    use_memory = parent_state.get("memory", True)
    references = {}
    for identity, raw in archive_scores():
        if identity not in rows:
            continue
        if hashlib.sha256(raw).hexdigest() != rows[identity]["source_sha256"]:
            raise ValueError(f"MusicXML changed for {identity}")
        references[identity] = part_groups(ET.fromstring(raw).find("part"), pitch=True, written_accidental=True)
    shards = defaultdict(dict)
    for row in rows.values():
        shards[row["shard"]][row["row"]] = row
    stats = {stage: Counter() for stage in ("train", "validation")}
    with tempfile.TemporaryDirectory(prefix="staff-accidentals-") as directory:
        image = Path(directory) / "score.jpg"
        for shard, entries in shards.items():
            offset = 0
            for batch in pq.ParquetFile(SHARED / shard).iter_batches(batch_size=128, columns=["image"]):
                for index, item in enumerate(batch.to_pylist()):
                    row = entries.get(offset+index)
                    if row is None:
                        continue
                    stage = row["stage"]
                    source_path = native_pitch_dir / stage / row["cache"]
                    if not source_path.is_file():
                        continue
                    content = item["image"]["bytes"]
                    if hashlib.sha256(content).hexdigest() != row["image_sha256"]:
                        raise ValueError(f"Image changed for {row['identity']}")
                    image.write_bytes(content)
                    sections = strips(image, True, False)
                    arrays = {}
                    for staff_id, staff in load(source_path).items():
                        x, y = staff["xy"].T
                        baseline = staff["original"]
                        clef = staff["clef"].argmax(1)
                        visual_bars = barlines(sections[int(staff_id)-1][0])
                        state_data = {name: torch.as_tensor(staff[name], device="cuda")
                                      for name in ("xy", "key", "pixels", "hidden")}
                        state_data["active_clef"] = torch.as_tensor(clef, device="cuda")
                        state_data["segment"] = torch.as_tensor(clef_segments(x, clef), device="cuda")
                        state_data["measure"] = torch.as_tensor(measure_index(x, visual_bars), device="cuda")
                        state_data["baseline"] = torch.as_tensor(baseline, device="cuda")
                        confidence, candidate = propose_pitch(state_model, state_data, memory=use_memory)
                        baseline = torch.where(confidence >= state_threshold, candidate,
                                               state_data["baseline"]).cpu().numpy()
                        events = [{"x": int(a)*4, "y": int(b)*4, "pitch": "R" if old < 0 else "note"}
                                  for a, b, old in zip(x, y, baseline, strict=True)]
                        matches = align(references[row["identity"]].get(int(staff_id), []), events)
                        labels = np.full(len(events), -1, dtype=np.int64)
                        for note, label in matches.items():
                            if staff["target"][note] >= 0 and label[4] == staff["target"][note]:
                                labels[note] = label[5]
                        if not (labels >= 0).any():
                            continue
                        fields = dict(xy=staff["xy"], key=staff["key"], baseline=baseline, pixels=staff["pixels"],
                                      hidden=staff["hidden"], active_clef=clef, segment=clef_segments(x, clef),
                                      measure=measure_index(x, visual_bars), written=labels, target=staff["target"])
                        arrays.update({f"{staff_id}:{name}": value for name, value in fields.items()})
                        stats[stage].update(staves=1, written=int((labels > 0).sum()), labeled=int((labels >= 0).sum()))
                    if arrays:
                        target = destination / stage / row["cache"]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        temporary = target.with_suffix(".tmp.npz")
                        np.savez_compressed(temporary, **arrays)
                        temporary.replace(target)
                        stats[stage]["scores"] += 1
                offset += batch.num_rows
    save(destination / "source.json", dict(multiwork_sha256=anchors["source_sha256"],
                                             native_pitch_dir=str(native_pitch_dir),
                                             expert_sha256=anchors.get("expert_sha256"),
                                             memory=use_memory,
                                             parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
                                             stats=stats))
    print(stats, flush=True)


def read(stage, destination=DEST):
    return [staff for path in sorted((destination / stage).glob("*.npz")) for staff in load(path).values()]


def tensor(staff):
    return {field: torch.as_tensor(values, device="cuda") for field, values in staff.items()}


@torch.inference_mode()
def validate(model, development, *, memory=True):
    counts = Counter()
    records = []
    for staff in development:
        data = tensor(staff)
        valid = data["target"] >= 0
        confidence, candidate = propose_pitch(model, data, memory=memory)
        records.append(torch.stack((confidence, data["baseline"], candidate, data["target"]), 1)[valid])
        labels = data["written"]
        written = model.logits(data).argmax(1)
        counts.update(printed=int((labels > 0).sum()), guessed=int(((written > 0) & (labels >= 0)).sum()),
                      correct=int(((written == labels) & (labels > 0)).sum()))
    confidence, old, candidate, target = torch.cat(records).T
    trials = []
    for cutoff in (.15, .25, .35, .45, .55, .65, .75, .85, .95, 1.01):
        pred = torch.where(confidence >= cutoff, candidate, old)
        trials.append((int((pred == target).sum()), cutoff, int((pred != old).sum())))
    best, threshold, changed = max(trials)
    return dict(total=len(old), baseline=int((old == target).sum()), correct=best,
                threshold=threshold, changed=changed, glyphs=dict(counts))


def train(steps, destination=DEST, parent_path=PARENT):
    torch.manual_seed(77141)
    rng = np.random.default_rng(77141)
    training, development = read("train", destination), read("validation", destination)
    parent = torch.load(parent_path, map_location="cpu", weights_only=True)
    metadata = json.loads((destination / "source.json").read_bytes())
    use_memory = metadata.get("memory", True)
    model = AccidentalStateHead().cuda()
    model.load_state_dict(parent["weights"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0004)
    history, best = [], -1
    for step in range(1, steps+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for i in rng.integers(len(training), size=8):
            data = tensor(training[i])
            logits = model.logits(data)
            labels = data["written"]
            mask = labels >= 0
            loss = F.cross_entropy(logits[mask], labels[mask], weight=logits.new_tensor((1., 2., 2., 2., 2., 2.)))
            delta = data["target"] - model.natural_pitch(data)[1]
            known = (data["target"] >= 0) & (delta.abs() <= 2)
            if known.any():
                distribution, _, _ = model.propagate(logits, data, memory=use_memory)
                posterior = distribution[known].gather(1, delta[known, None]+2)
                loss -= .3*posterior.clamp_min(1e-8).log().mean()
            (loss/8).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step % 100 and step != steps:
            continue
        result = dict(step=step, **validate(model.eval(), development, memory=metadata.get("memory", True)))
        history.append(result)
        print(result, flush=True)
        save(destination / "training.json", history)
        if result["correct"] > best:
            best = result["correct"]
            temporary = destination / "best.tmp"
            torch.save(dict(**result, weights=model.state_dict(), memory=use_memory,
                            parent_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
                            expert_sha256=metadata.get("expert_sha256")), temporary)
            temporary.replace(destination / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("extract", "train"))
    parser.add_argument("--steps", type=int, default=650)
    parser.add_argument("--native-pitch-dir", type=Path, default=NATIVE_PITCH)
    parser.add_argument("--destination", type=Path, default=DEST)
    parser.add_argument("--parent", type=Path, default=PARENT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.command == "extract":
        extract(args.native_pitch_dir.resolve(), args.destination, args.parent.resolve())
    else:
        train(args.steps, args.destination, args.parent.resolve())
