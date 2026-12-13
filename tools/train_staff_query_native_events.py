"""Train EventNet jointly on positioned rendered events and aligned native attributes."""
import argparse
import hashlib
import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF, SHARED, archive_scores
from prepare_staff_query_multiwork_rhythm import DEST as MULTIWORK
from prepare_staff_query_native_rhythm import align, part_groups
from staff_query_data import native_staff_image, save, split, strips
from staff_query_glimpse import original_ink
from staff_query_model import EventNet, Headers, loss_for, predict_strip, training_batch
from staff_ten_per_dataset import MANIFEST
from train_repaired_experts import load as olimpic_records
from train_staff_query_grandstaff import gold, records, validate
from train_staff_query_native_rhythm import load
from train_staff_query_pitch_fusion import EXPERT


DEST = GRANDSTAFF / "native_events"


def extract(source, *, original_staff_pixels=False):
    rows = {row["identity"]: row for row in json.loads(source.read_bytes())["rows"]}
    truth = {}
    for identity, raw in archive_scores():
        if identity in rows:
            if hashlib.sha256(raw).hexdigest() != rows[identity]["source_sha256"]:
                raise ValueError(f"MusicXML changed for {identity}")
            truth[identity] = part_groups(ET.fromstring(raw).find("part"), event_attributes=True)
    by_shard = defaultdict(dict)
    for row in rows.values():
        by_shard[row["shard"]][row["row"]] = row
    result = defaultdict(list)
    with tempfile.TemporaryDirectory(prefix="staff-native-event-") as scratch:
        image = Path(scratch) / "score.jpg"
        for shard, entries in by_shard.items():
            offset = 0
            for batch in pq.ParquetFile(SHARED / shard).iter_batches(batch_size=128, columns=["image"]):
                for i, sample in enumerate(batch.to_pylist()):
                    row = entries.get(offset+i)
                    if row is None:
                        continue
                    stage, name = row["stage"], row["cache"]
                    content = sample["image"]["bytes"]
                    if hashlib.sha256(content).hexdigest() != row["image_sha256"]:
                        raise ValueError(f"Native source image changed for {row['identity']}")
                    image.write_bytes(content)
                    sections = strips(image, True, False, with_warp=original_staff_pixels)
                    ink = original_ink(cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_GRAYSCALE)) if original_staff_pixels else None
                    path = MULTIWORK / stage / name
                    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                        raise ValueError(f"Native alignment cache changed for {row['identity']}")
                    for index, staff in load(path).items():
                        coordinates = staff["xy"]*4
                        rest = staff["original"] < 0
                        events = [dict(x=int(x), y=int(y), pitch="R" if r else "note")
                                  for (x, y), r in zip(coordinates, rest, strict=True)]
                        matches = align(truth[row["identity"]].get(int(index), []), events)
                        labels = []
                        for j, (typ, dots, ratio, grace, alter, clef, key) in matches.items():
                            if np.array_equal(staff["duration_target"][j], (typ, dots, ratio, grace)):
                                labels.append([*coordinates[j], int(rest[j]), typ, dots, ratio, alter, clef, key, grace])
                        if labels:
                            section = sections[int(index)-1]
                            strip = section[0]
                            entry = (name, index, strip, np.asarray(labels, dtype=np.float32))
                            if original_staff_pixels:
                                entry += (native_staff_image(ink, strip.shape, section[1]),)
                            result[stage].append(entry)
                offset += batch.num_rows
    return result


@torch.inference_mode()
def native_validation(model, entries, memory, cutoff):
    correct, total = 0, 0
    for i, (_, _, image, labels, *original) in enumerate(entries):
        peaks = predict_strip(model, image, memory[i:i+1],
                              feature_threshold=.0 if original else cutoff,
                              native_image=original[0] if original else None)
        found = {(x, y): row for (x, y), row, confidence in
                 zip(peaks["xy"], peaks["attrs"], peaks["confidence"], strict=True)
                 if confidence >= cutoff}
        for label in labels:
            expected = gold([label])
            if expected:
                total += 1
                x, y = map(int, label[:2])
                row = found.get((x, y))
                if row is not None:
                    from evaluate_staff_query_b1 import event_token
                    from staff_query_model import attrs_to_event
                    correct += int(event_token(*attrs_to_event(row, y)) in expected)
    return dict(correct=correct, total=total, accuracy=100*correct/max(total, 1))


def train(steps, staff_context=False, native_heat=False, context_width=512, event_jitter=0,
          init_checkpoint=None, jitter_all=False, original_staff_pixels=False,
          original_pixels_residual=False, rhythm_residual=False, source=None, destination_override=None):
    if original_pixels_residual:
        original_staff_pixels = True
    if native_heat and not staff_context:
        raise ValueError("native_heat requires staff_context")
    if event_jitter and not staff_context:
        raise ValueError("event_jitter requires staff_context")
    if jitter_all and not event_jitter:
        raise ValueError("jitter_all requires event_jitter")
    if native_heat and event_jitter:
        raise ValueError("Choose one training intervention per run")
    if original_staff_pixels and not staff_context:
        raise ValueError("original_staff_pixels requires staff_context")
    if rhythm_residual and (not staff_context or original_staff_pixels or native_heat):
        raise ValueError("Rhythm residual requires a staff-context attribute training run")
    source = source or MULTIWORK / "source.json"
    if json.loads(source.read_bytes())["manifest_sha256"] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest():
        raise ValueError("Native alignments belong to a different fixed panel")
    original = extract(source, original_staff_pixels=original_staff_pixels)
    rendered = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    olimpic = split()
    trains = {"native": original["train"], "rendered": records("train", rendered),
              "olimpic": olimpic_records(olimpic["train"][:520], True)}
    # Evaluate native labels at the accepted coordinate matches and retain full
    # event metrics on rendered and OLiMPiC staves.
    subset = random.Random(77141).sample(original["validation"], 240)
    development = {"native": subset, "rendered": records("validation", rendered),
                   "olimpic": olimpic_records(olimpic["validation"], True)}
    encoder = Headers()

    def encode(sets):
        return {domain: (rows, torch.cat([encoder([row[2] for row in rows[i:i+32]])
                                         for i in range(0, len(rows), 32)]))
                for domain, rows in sets.items()}

    print("native staves", {stage: len(rows) for stage, rows in original.items()}, flush=True)
    training = encode(trains)
    validation = encode(development)
    del encoder
    if rhythm_residual:
        parent_path = GRANDSTAFF / "staff_context_events_jitter" / "best.pt"
        destination = GRANDSTAFF / "staff_context_rhythm_residual"
    elif original_staff_pixels:
        parent_path = GRANDSTAFF / "staff_context_events_jitter" / "best.pt"
        name = "staff_context_original_residual" if original_pixels_residual else "staff_context_original_pixels"
        destination = GRANDSTAFF / name
    elif native_heat:
        parent_path = GRANDSTAFF / "staff_context_events" / "best.pt"
        destination = GRANDSTAFF / "staff_context_events_native_heat"
    elif event_jitter:
        parent_path = GRANDSTAFF / "staff_context_events" / "best.pt"
        width_label = f"wide{context_width}_" if context_width > 512 else ""
        domain_label = "_all" if jitter_all else ""
        destination = GRANDSTAFF / f"staff_context_events_{width_label}jitter{event_jitter}{domain_label}"
    else:
        parent_path = DEST / "best.pt" if staff_context else EXPERT
        destination = GRANDSTAFF / "staff_context_events" if staff_context else DEST
    parent_path = Path(init_checkpoint) if init_checkpoint is not None else parent_path
    destination = destination_override or destination
    parent = torch.load(parent_path, map_location="cpu", weights_only=True)
    options = dict(parent["options"], staff_context=True) if staff_context else parent["options"]
    if original_staff_pixels:
        options["original_staff_pixels"] = True
    if original_pixels_residual:
        options["original_pixels_residual"] = True
    if rhythm_residual:
        options["rhythm_residual"] = True
    model = EventNet(**options).cuda()
    residual = model.rhythm_residual if rhythm_residual else model.original_projection if original_pixels_residual else None
    missing, unexpected = model.load_state_dict(parent["model"], strict=residual is None)
    new_weight = "rhythm_residual.weight" if rhythm_residual else "original_projection.weight"
    if residual is not None and (missing != [new_weight] or unexpected):
        raise ValueError(f"Unexpected parent parameters: {missing}, {unexpected}")
    if residual is not None:
        model.requires_grad_(False)
        residual.requires_grad_(True)
        model.eval()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=.00025)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00004)
    torch.manual_seed(77141)
    rng = np.random.default_rng(77141)
    history, best = [], -1.
    native = validation.pop("native")
    for step in range(steps+1):
        if step:
            model.train(residual is None)
            values = []
            for domain, (rows, memory) in training.items():
                if original_pixels_residual and domain != "native":
                    continue
                width = context_width if staff_context else 256
                batch_size = 2 if width >= 2048 else 4 if width >= 1024 else (8 if staff_context else 12)
                data = training_batch(rows, memory, rng, n=batch_size, key_targets=True,
                                      width=width, native_input=original_staff_pixels and domain == "native")
                values.append(loss_for(model, data,
                                       supervise_heat=domain != "native" or native_heat,
                                       event_jitter=(event_jitter if (domain == "native" or jitter_all)
                                                     else 0)))
            loss = sum(values) / len(values)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5)
            optimizer.step()
            scheduler.step()
        if step % 150 and step != steps:
            continue
        model.eval()
        full = (validate(model, validation, (parent["threshold"],)) if rhythm_residual
                else validate(model, validation))
        fixed = native_validation(model, *native, cutoff=full["threshold"])
        combined = (2*full["score"]+fixed["accuracy"])/3
        result = dict(step=step, selection_score=combined, native_matched=fixed, **full)
        history.append(result)
        print(result, flush=True)
        save(destination / "training.json", history)
        if step and combined > best:
            best = combined
            tmp = destination / "best.tmp"
            torch.save(dict(**result, model=model.state_dict(), options=options,
                            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                            parent_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest()), tmp)
            tmp.replace(destination / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--staff-context", action="store_true")
    parser.add_argument("--native-heat", action="store_true",
                        help="Also supervise the event heatmap on aligned native staves")
    parser.add_argument("--context-width", type=int, default=512)
    parser.add_argument("--event-jitter", type=int, default=0,
                        help="Randomly perturb aligned-native event queries by this many feature cells")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Continue training from this EventNet checkpoint")
    parser.add_argument("--jitter-all", action="store_true",
                        help="Apply event-coordinate jitter in native, rendered, and OLiMPiC batches")
    parser.add_argument("--original-staff-pixels", action="store_true",
                        help="Read original image pixels in the sparse local branch on aligned native staves")
    parser.add_argument("--original-pixels-residual", action="store_true",
                        help="Train an additive original-pixel projection over a frozen EventNet")
    parser.add_argument("--rhythm-residual", action="store_true",
                        help="Train a ratio correction on frozen sparse event features")
    parser.add_argument("--source", type=Path, help="Use this native alignment manifest")
    parser.add_argument("--destination", type=Path, help="Write the experiment to this checkpoint directory")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train(args.steps, args.staff_context, args.native_heat, args.context_width,
          args.event_jitter, args.init_checkpoint, args.jitter_all, args.original_staff_pixels,
          args.original_pixels_residual, args.rhythm_residual, args.source, args.destination)
