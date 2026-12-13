"""Learn printed accidental evidence from positioned source engravings."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import verovio
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF, NS, archive_scores
from staff_query_b1_refiner import B1PitchFusion, B1RefinedReader, REFINER_DIR, midi, staff_inputs, refine_staff
from staff_query_accidental_state import AccidentalStateHead, barlines, clef_segments, measure_index, propose_pitch
from staff_query_clef_glyphs import B1ClefGlyphDecoder
from staff_query_data import save
from train_staff_query_pitch_fusion import EXPERT
from train_staff_query_tuplet_marks import XLINK, annotations, engraving


DEST = REFINER_DIR / "accidental_state"
SIGNS = {"#E260": -1, "#E261": 0, "#E262": 1, "#E263": 2, "#E264": -2}


@torch.inference_mode()
def extract(destination=DEST, expert=EXPERT):
    sources = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    lookup = {row["identity"]: row for row in sources}
    reader = B1RefinedReader(print_checkpoint=expert)
    fusion = B1PitchFusion(REFINER_DIR / "pitch_fusion/best.pt")
    clef = B1ClefGlyphDecoder(REFINER_DIR / "clef_glyphs/inline.pt")
    toolkit = verovio.toolkit()
    toolkit.setOptions(dict(svgBoundingBoxes=True, adjustPageHeight=True, breaks="none", pageWidth=6000, scale=55))
    totals = Counter()
    skipped_dimension_replays = []
    for identity, raw in archive_scores():
        if identity not in lookup:
            continue
        row = lookup[identity]
        stage, number = row["stage"], row["index"]
        path = GRANDSTAFF / stage / f"{number:04}.png"
        cache = destination / stage / f"{number:04}.npz"
        cache.parent.mkdir(exist_ok=True, parents=True)
        if cache.exists():
            continue
        if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError(f"Source score changed for {identity}")
        try:
            engraving_data = engraving(raw, path, toolkit)
        except ValueError as error:
            if "Engraving replay dimensions differ" not in str(error):
                raise
            skipped_dimension_replays.append(identity)
            continue
        _, margin, _, transform = engraving_data
        dx, _, sx, _ = transform
        _, references = annotations(raw, path, toolkit, engraving_data=engraving_data)
        glyphs = {}
        for element in margin.iterfind(".//svg:g[@class='note']", NS):
            uses = element.findall("svg:g[@class='accid']/svg:use", NS)
            signs = [SIGNS[use.get(XLINK, "").split("-")[0]] for use in uses
                     if use.get(XLINK, "").split("-")[0] in SIGNS]
            glyphs[element.get("id")] = signs[0]+3 if len(signs) == 1 else 0 if not uses else -1
        bars = []
        for node in margin.iterfind(".//svg:g[@class='barLine']/svg:g/svg:rect", NS):
            bars.append((float(node.get("x"))+float(node.get("width"))/2+dx)*sx)
        _, context, hand = reader.base.predict(path, return_context=True, rhythm_context=True,
                                               capture_event_pitch=True)
        arrays = {}
        if not hand:
            for i, staff in enumerate(context):
                staff_index = staff["events"][0]["staff"]-1
                ids, positions, _, _ = references[staff_index]
                ref = np.asarray(positions, dtype=np.float32).reshape(-1, 10)
                if not len(ref):
                    continue
                inputs = staff_inputs(staff, hand)
                predicted = refine_staff(reader.model, staff, hand, reader.threshold, pitch_fusion=fusion,
                                         clef_decoder=clef)
                inputs["baseline"] = np.asarray([midi(event["pitch"]) for event in predicted])
                inputs["event_pitch"] = staff["event_pitch"]
                inputs["staff_pixels"] = staff["staff_pixels"]
                inputs["active_clef"] = clef.active_clefs(staff)
                left, _, scale, _ = staff["geometry"]
                inputs["bars"] = (np.asarray(bars)-left)*scale
                delta = inputs["xy"][:, None]*4 - ref[None, :, :2]
                distance = np.hypot(delta[..., 0]/7, delta[..., 1]/4)
                valid = (distance <= 1) & (ref[None, :, 2] == 0) & (inputs["baseline"][:, None] >= 0)
                a, b = linear_sum_assignment(np.where(valid, distance, 1000))
                keep = valid[a, b]
                a, b = a[keep], b[keep]
                label = np.full(len(predicted), -1, dtype=np.int64)
                effective = label.copy()
                label[a] = [glyphs.get(ids[j], -1) for j in b]
                effective[a] = ref[b, 6].astype(int)
                inputs["printed_accidental"] = label
                inputs["effective_accidental"] = effective
                arrays.update({f"{i}:{key}": value for key, value in inputs.items()})
                totals["matched"] += len(a)
                totals["glyphs"] += int((label > 0).sum())
        temporary = cache.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(cache)
        totals["pages"] += 1
        if totals["pages"] % 100 == 0:
            print(dict(totals), flush=True)
    save(destination / "extraction.json", dict(expert_sha256=hashlib.sha256(expert.read_bytes()).hexdigest(),
                                                totals=dict(totals),
                                                skipped_dimension_replays=skipped_dimension_replays))
    print(dict(totals), flush=True)


def source(stage, destination=DEST):
    staves = []
    for path in sorted((destination / stage).glob("*.npz")):
        with np.load(path) as archive:
            entries = {}
            for key in archive.files:
                group, feature = key.split(":")
                entries.setdefault(group, {})[feature] = archive[key]
            for entry in entries.values():
                x = entry["xy"][:, 0]
                entry["measure"] = measure_index(x, entry["bars"])
                entry["visual_measure"] = measure_index(x, barlines(entry["staff_pixels"]))
                entry["segment"] = clef_segments(x, entry["active_clef"])
                staves.append(entry)
    return staves


def tensor(staff, visual_bars=False):
    fields = ("xy", "key", "active_clef", "segment", "baseline", "pixels", "hidden",
              "printed_accidental", "effective_accidental")
    data = {key: torch.as_tensor(staff[key], device="cuda") for key in fields}
    kind = "visual_measure" if visual_bars else "measure"
    data["measure"] = torch.as_tensor(staff[kind], device="cuda")
    return data


@torch.inference_mode()
def validate(model, development):
    rows = {mode: [] for mode in ("state", "local")}
    accuracy = Counter()
    for staff in development:
        data = tensor(staff, visual_bars=True)
        labels = data["printed_accidental"]
        glyph = model.logits(data).argmax(1)
        explicit = labels > 0
        accuracy.update(printed=int(explicit.sum()), matched=int(((glyph == labels) & explicit).sum()),
                        predicted=int(((glyph > 0) & (labels >= 0)).sum()))
        _, natural = model.natural_pitch(data)
        target = data["effective_accidental"]
        valid = (target >= 0) & (target < 5)
        true_pitch = natural + target-2
        old_correct = data["baseline"] == true_pitch
        for mode in rows:
            score, pitch = propose_pitch(model, data, memory=mode == "state")
            rows[mode].append(torch.stack((score[valid], (pitch == true_pitch)[valid], old_correct[valid],
                                           explicit[valid]), 1).cpu().numpy())
    output = {}
    for mode, observations in rows.items():
        scores, candidate, old, explicit = np.concatenate(observations).T
        trials = []
        for threshold in (.15, .25, .35, .45, .55, .65, .75, .85, .95, 1.01):
            changed = scores >= threshold
            fixes = int((changed & (candidate > old)).sum())
            errors = int((changed & (candidate < old)).sum())
            inherited = int((changed & (candidate > old) & (explicit == 0)).sum())
            trials.append(dict(threshold=threshold, corrected=fixes, regressed=errors,
                               corrected_without_glyph=inherited, changes=int(changed.sum()),
                               labeled=len(scores), baseline=int(old.sum()), glyphs=dict(accuracy)))
        output[mode] = max(trials, key=lambda row: (row["corrected"]-row["regressed"], row["threshold"]))
    return output


def train(steps, destination=DEST, event_attention=False, global_event_attention=False):
    metadata = json.loads((destination / "extraction.json").read_bytes())
    training, development = source("train", destination), source("validation", destination)
    torch.manual_seed(77141)
    rng = np.random.default_rng(77141)
    event_attention = event_attention or global_event_attention
    model = AccidentalStateHead(event_attention=event_attention,
                                attention_residual=event_attention,
                                global_event_attention=global_event_attention).cuda()
    if event_attention:
        parent = torch.load(destination / "state.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(parent["weights"], strict=False)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("event_"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0001)
    best = {"state": -1, "local": -1}
    history = []
    run_name = ("global_relational_" if global_event_attention else
                "relational_residual_" if event_attention else "")
    print("source staves", len(training), len(development), flush=True)
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for index in rng.integers(len(training), size=6):
            data = tensor(training[index])
            logits = model.logits(data)
            explicit = data["printed_accidental"]
            mask = explicit >= 0
            loss = logits.sum()*0
            if mask.any():
                weights = logits.new_tensor((1., 3., 3., 3., 3., 3.))
                loss += F.cross_entropy(logits[mask], explicit[mask], weight=weights)
            distribution, _, _ = model.propagate(logits, data)
            target = data["effective_accidental"]
            known = (target >= 0) & (target < 5)
            if known.any():
                loss -= .3*distribution[known].gather(1, target[known, None]).clamp_min(1e-8).log().mean()
            (loss/6).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        schedule.step()
        if step % 200 and step != steps:
            continue
        choices = validate(model.eval(), development)
        result = dict(step=step, **choices)
        history.append(result)
        print(result, flush=True)
        save(destination / f"{run_name}training.json", history)
        for mode, score in choices.items():
            gain = score["corrected"]-score["regressed"]
            if gain > best[mode]:
                best[mode] = gain
                temporary = destination / f"{run_name}{mode}.tmp"
                torch.save(dict(weights=model.state_dict(), step=step, memory=mode == "state",
                                options={"event_attention": event_attention,
                                         "attention_residual": event_attention,
                                         "global_event_attention": global_event_attention},
                                expert_sha256=metadata["expert_sha256"], **score), temporary)
                temporary.replace(destination / f"{run_name}{mode}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["extract", "train"])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--expert", type=Path, default=EXPERT)
    parser.add_argument("--destination", type=Path, default=DEST)
    parser.add_argument("--event-attention", action="store_true",
                        help="Add sparse relative-position attention over event features within each measure")
    parser.add_argument("--global-event-attention", action="store_true",
                        help="Use staff-wide sparse event context in a zero-initialized residual head")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.command == "extract":
        extract(args.destination, args.expert.resolve())
    else:
        train(args.steps, args.destination, event_attention=args.event_attention,
              global_event_attention=args.global_event_attention)
