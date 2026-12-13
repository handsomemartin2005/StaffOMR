"""Adapt B1's print expert using exact rendered symbol positions and OLiMPiC replay."""
import argparse
import hashlib
import json
from collections import Counter

import cv2
import numpy as np
import torch

from evaluate_staff_query_b1 import event_token
from prepare_staff_query_grandstaff import DEST
from staff_query_data import OUT, save, split
from staff_query_model import CLEF_BASES, EventNet, Headers, attrs_to_event, loss_for, predict_strip, training_batch
from train_repaired_experts import load


def records(stage, metadata, directory=DEST):
    rows = []
    for item in metadata:
        if item["stage"] != stage:
            continue
        sample = f"{item['index']:04}"
        with np.load(directory / stage / (sample + ".npz")) as archive:
            for staff in range(item.get("staves", 2)):
                labels = archive[f"y{staff}"]
                if len(labels):
                    rows.append((sample, str(staff), archive[f"im{staff}"], labels))
    return rows


def gold(rows):
    reference = Counter()
    for _, y, rest, typ, dots, ratio, alter, base, key, grace in rows:
        if ratio < 0 or base not in CLEF_BASES:
            continue
        attrs = [rest, typ, dots, ratio, alter, CLEF_BASES.index(base), grace]
        pitch, duration = attrs_to_event(attrs, y)
        reference[event_token(pitch, duration)] += 1
    return reference


@torch.inference_mode()
def validate(model, sets, thresholds=(.15, .25, .35, .45, .55, .65, .75)):
    counts = {domain: np.zeros((len(thresholds), 3), dtype=int) for domain in sets}
    for domain, (entries, memories) in sets.items():
        for index, (_, _, image, labels) in enumerate(entries):
            truth = gold(labels)
            events = predict_strip(model, image, memories[index:index+1])
            tokens = [(confidence, event_token(pitch, duration)) for confidence, pitch, duration, *_ in events]
            for i, threshold in enumerate(thresholds):
                found = Counter(token for confidence, token in tokens if confidence >= threshold)
                counts[domain][i] += ((found & truth).total(), found.total(), truth.total())
    scores = {domain: 200 * value[:, 0] / np.maximum(1, value[:, 1]+value[:, 2])
              for domain, value in counts.items()}
    combined = np.mean(list(scores.values()), 0)
    best = int(combined.argmax())
    return dict(score=float(combined[best]), threshold=thresholds[best],
                source_f1={name: float(values[best]) for name, values in scores.items()})


def train(variant, steps):
    rendered = DEST / "rendered.json"
    metadata = json.loads(rendered.read_bytes())
    olympic = split()
    sets = {
        "train": {"grandstaff": records("train", metadata), "olimpic": load(olympic["train"][:520], True)},
        "validation": {"grandstaff": records("validation", metadata), "olimpic": load(olympic["validation"], True)},
    }
    musescore = variant == "musescore_events"
    extra = DEST / "musescore/rendered.json"
    if musescore:
        extra_metadata = json.loads(extra.read_bytes())
        for stage, group in sets.items():
            group["musescore"] = records(stage, extra_metadata, extra.parent)
            if not group["musescore"]:
                raise ValueError(f"No verified MuseScore source staves in {stage}")
    print({stage: {domain: len(rows) for domain, rows in group.items()} for stage, group in sets.items()},
          flush=True)
    rng = np.random.default_rng(77141)
    torch.manual_seed(77141)
    encoder = Headers()
    sets = {stage: {d: (rows, torch.cat([encoder([r[2] for r in rows[i:i+32]])
                                            for i in range(0, len(rows), 32)]))
                    for d, rows in group.items()} for stage, group in sets.items()}
    del encoder
    sparse = variant != "dense"
    options = dict(sparse_events=sparse, pitch_grammar=sparse, aligned_native=sparse,
                   phase_film=variant == "events_phase")
    model = EventNet(**options).cuda()
    base_path = DEST / "events/best.pt" if musescore else OUT / "repair_v1/print.pt"
    base = torch.load(base_path, weights_only=True, map_location="cpu")
    if variant == "events_phase":
        current = model.state_dict()
        compatible = {key: value for key, value in base["model"].items()
                      if key in current and value.shape == current[key].shape}
        model.load_state_dict(compatible, strict=False)
        model.fuse[0].weight.data.copy_(base["model"]["fuse.0.weight"][:, :model.fuse[0].weight.shape[1]])
    else:
        model.load_state_dict(base["model"], strict=musescore or not sparse)
    learning_rate = .0003 if musescore else .00065
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.000065)
    dest = DEST / variant
    dest.mkdir(exist_ok=True)
    best = -1
    history = []
    if musescore:
        initial = dict(step=0, **validate(model.eval(), sets["validation"]))
        history.append(initial)
        save(dest / "training.json", history)
        print(initial, flush=True)
    for step in range(1, steps+1):
        model.train()
        losses = []
        for rows, memories in sets["train"].values():
            data = training_batch(rows, memories, rng, n=12, key_targets=sparse)
            losses.append(loss_for(model, data))
        loss = sum(losses) / len(losses)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        scheduler.step()
        if step % 200 and step != steps:
            continue
        result = dict(step=step, loss=float(loss.detach()), **validate(model.eval(), sets["validation"]))
        history.append(result)
        save(dest / "training.json", history)
        print(result, flush=True)
        if result["score"] > best:
            best = result["score"]
            temporary = dest / "best.tmp"
            metadata = dict(source_sha256=hashlib.sha256(rendered.read_bytes()).hexdigest())
            if musescore:
                metadata.update(musescore_sha256=hashlib.sha256(extra.read_bytes()).hexdigest(),
                                initialized_from_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest())
            torch.save(dict(**result, model=model.state_dict(), options=options, **metadata), temporary)
            temporary.replace(dest / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["dense", "events", "events_phase", "musescore_events"])
    parser.add_argument("--steps", type=int, default=1400)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train(args.variant, args.steps)
