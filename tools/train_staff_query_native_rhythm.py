"""Train a duration decoder with native-image alignment and a matched replay control."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch

from prepare_staff_query_grandstaff import DEST as GRANDSTAFF, work
from prepare_staff_query_multiwork_rhythm import DEST as MULTIWORK, INDEX as NATIVE_INDEX
from prepare_staff_query_native_rhythm import DEST
from staff_query_b1_refiner import B1TupletDecoder, DurationFusion, REFINER_DIR
from staff_query_data import save
from train_staff_query_duration_fusion import fit, validate
from train_staff_query_pitch_fusion import EXPERT


INPUTS = ("xy", "hidden", "confidence", "original", "duration_original", "duration_target",
          "event_logits", "rhythm_pixels")


def load(path):
    staves = {}
    with np.load(path) as data:
        for name in data.files:
            staff, field = name.split(":", 1)
            staves.setdefault(staff, {})[field] = data[name]
    return staves


def native(source, cutoff):
    subsets = {"train": [], "validation": []}
    for row in source["training"]:
        first, last = map(int, re.search(r"_m-(\d+)-(\d+)$", row["identity"]).groups())
        if first <= cutoff < last:
            continue
        stage = "train" if last <= cutoff else "validation"
        path = DEST / "train" / (row["sample"]+".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Cached native labels changed for {row['sample']}")
        subsets[stage].extend({key: staff[key] for key in INPUTS} for staff in load(path).values())
    return subsets


def indexed_native(source, stages=("train", "validation")):
    if source["index_sha256"] != hashlib.sha256(NATIVE_INDEX.read_bytes()).hexdigest():
        raise ValueError("Native index differs from the one used for event alignment")
    if source["expert_sha256"] != hashlib.sha256(EXPERT.read_bytes()).hexdigest():
        raise ValueError("Native staves were extracted with a different event expert")
    subsets = {stage: [] for stage in stages}
    for row in source["rows"]:
        if row["stage"] not in subsets:
            continue
        path = MULTIWORK / row["stage"] / row["cache"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Native event labels changed for {row['identity']}")
        subsets[row["stage"]].extend({key: staff[key] for key in INPUTS} for staff in load(path).values())
    return subsets


@torch.inference_mode()
def synthetic(stage, decoder, excluded):
    metadata = json.loads((GRANDSTAFF / "rendered.json").read_bytes())
    staves, skipped = [], 0
    for row in metadata:
        if row["stage"] != stage or work(row["identity"]) in excluded:
            continue
        file = f"{row['index']:04}.npz"
        labeled = load(REFINER_DIR / "stem_duration" / stage / file)
        raw = load(REFINER_DIR / "tuplet_marks" / stage / file)
        for staff in labeled.values():
            matched = [rhythm for rhythm in raw.values() if np.array_equal(staff["xy"], rhythm["xy"])
                       and np.array_equal(staff["hidden"], rhythm["hidden"])]
            if len(matched) != 1:
                skipped += 1
                continue
            rhythm = matched[0]
            data = {key: torch.as_tensor(value, device="cuda") for key, value in rhythm.items()}
            staff["duration_original"] = decoder.corrected_durations(data).cpu().numpy()
            staves.append({key: staff[key] for key in INPUTS})
    print(f"{stage}: joined {len(staves)} synthetic staves, skipped {skipped}", flush=True)
    return staves


def train(steps, cutoff, multiwork=False):
    output = MULTIWORK if multiwork else DEST
    source_path = output / "source.json"
    source = json.loads(source_path.read_bytes())
    original = indexed_native(source) if multiwork else native(source, cutoff)
    works = set() if multiwork else {work(row["identity"]) for row in source["training"]}
    marks = REFINER_DIR / "tuplet_marks/marks.pt"
    ratio = marks.with_name("ratio.pt")
    decoder = B1TupletDecoder(marks, ratio)
    replay = {stage: synthetic(stage, decoder, works) for stage in original}
    development = {"rendered": replay["validation"], "native": original["validation"]}
    print({domain: {stage: len(groups) for stage, groups in values.items()}
           for domain, values in (("native", original), ("rendered", replay))}, flush=True)
    provenance = dict(expert_sha256=hashlib.sha256(EXPERT.read_bytes()).hexdigest(),
                      ratio_sha256=hashlib.sha256(ratio.read_bytes()).hexdigest(),
                      native_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest())
    if not multiwork:
        provenance["native_measure_split"] = cutoff
    for variant in ("aligned", "rendered_control"):
        training = {"rendered": replay["train"]}
        if variant == "aligned":
            training["native"] = original["train"]
        print(variant, flush=True)
        fit(True, steps, training, development, output / variant, provenance)


def calibrate_base_duration():
    source_path = MULTIWORK / "source.json"
    source = json.loads(source_path.read_bytes())
    original = indexed_native(source, ("validation",))["validation"]
    marks = REFINER_DIR / "tuplet_marks/marks.pt"
    decoder = B1TupletDecoder(marks, marks.with_name("ratio.pt"))
    development = {"native": original, "rendered": synthetic("validation", decoder, set())}
    parent = MULTIWORK / "aligned/best.pt"
    state = torch.load(parent, weights_only=True, map_location="cpu")
    model = DurationFusion(wide=state["wide"]).cuda().eval()
    model.load_state_dict(state["weights"])
    gain, threshold, domains = validate(model, development, keep_ratio=True)
    result = dict(step=state["step"], gain_pct=100*gain, threshold=threshold, domains=domains,
                  keep_ratio=True, parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
    destination = MULTIWORK / "base_duration"
    save(destination / "calibration.json", result)
    temporary = destination / "best.tmp"
    torch.save(dict(state, **result), temporary)
    temporary.replace(destination / "best.pt")
    print(result, flush=True)


def train_replayed_duration(expert, steps, *, calibrate_only=False):
    from train_staff_query_group_ratio import DEST as MARKS
    from train_staff_query_native_tuplet_spans import load_native_spans

    source = MULTIWORK / "source.json"
    hashes = {
        "expert_sha256": hashlib.sha256(expert.read_bytes()).hexdigest(),
        "native_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "spans_sha256": hashlib.sha256((MARKS / "native_spans.pt").read_bytes()).hexdigest(),
    }
    staves = load_native_spans(expert, source, with_durations=True)
    decoder = B1TupletDecoder(MARKS / "marks.pt", MARKS / "ratio.pt", MARKS / "group_ratio.pt",
                              expert_checkpoint=expert, native_span_checkpoint=MARKS / "native_spans.pt")
    original = {}
    for stage, entries in staves.items():
        original[stage] = []
        for staff in entries:
            data = {name: torch.as_tensor(value, device="cuda") for name, value in staff.items()}
            durations = decoder.corrected_durations(data).cpu().numpy()
            original[stage].append({**{name: staff[name] for name in INPUTS
                                      if name not in ("duration_original", "duration_target")},
                                    "duration_original": durations, "duration_target": staff["duration_target"]})
    destination = MULTIWORK / "replayed_duration"
    development = {"native": original["validation"]}
    if not calibrate_only:
        fit(True, steps, {"native": original["train"]}, development, destination, hashes)
    state = torch.load(destination / "best.pt", weights_only=True, map_location="cpu")
    if any(state.get(name) != value for name, value in hashes.items()):
        raise ValueError("Duration checkpoint and source calibration do not share the same inputs")
    model = DurationFusion(wide=state["wide"]).cuda().eval()
    model.load_state_dict(state["weights"])
    gain, threshold, domains = validate(model, development, keep_ratio=True)
    result = dict(gain_pct=100 * gain, threshold=threshold, domains=domains, keep_ratio=True)
    save(destination / "base_calibration.json", result)
    temporary = destination / "base.tmp"
    torch.save(dict(state, **result), temporary)
    temporary.replace(destination / "base.pt")
    print("Replayed base duration", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--cutoff", type=int, default=200)
    parser.add_argument("--multiwork", action="store_true")
    parser.add_argument("--calibrate-base-duration", action="store_true")
    parser.add_argument("--replay-expert", type=Path, help="Fit on this expert's replayed candidates after span decoding")
    parser.add_argument("--replay-calibrate-only", action="store_true",
                        help="Calibrate the existing replay checkpoint while preserving triplet ratios")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.replay_expert is not None:
        train_replayed_duration(args.replay_expert, args.steps, calibrate_only=args.replay_calibrate_only)
    elif args.calibrate_base_duration:
        calibrate_base_duration()
    else:
        train(args.steps, args.cutoff, args.multiwork)
