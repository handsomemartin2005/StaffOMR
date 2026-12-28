"""Select direction-three events against the complete B1 output.

Both readers are run on disjoint source pages.  The selector is fit only on
source-train disagreements and is checked on source-validation pages before
being replayed on the frozen ten-page panel.
"""
import argparse
import hashlib
import json
import random
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from staff_query_accidental_state import B1AccidentalState
from staff_query_b1_refiner import B1PitchFusion, B1RefinedReader, event_duration, midi
from staff_query_clef_glyphs import B1ClefGlyphDecoder
from staff_query_data import OUT, ROOT, split
from staff_query_native_pitch import B1NativePitch
from staff_ten_per_dataset import panel


REFINER = OUT / "b1_refiner"
EXPERT = OUT / "grandstaff_source" / "staff_context_events_jitter" / "best.pt"
CACHE = REFINER / "joint_event_v4" / "source_rhythm"
DEST = REFINER / "full_b1_selector_v11"


def reader_pair(direction_checkpoint=None):
    digest = hashlib.sha256(EXPERT.read_bytes()).hexdigest()
    marks = REFINER / "tuplet_marks"
    clef = B1ClefGlyphDecoder(REFINER / "clef_glyphs" / "inline.pt")
    # This is the complete configuration used by the strongest B1 report.
    full = B1RefinedReader(
        checkpoint=REFINER / "aligned_full" / "best.pt",
        tuplet_checkpoint=marks / "marks.pt", print_checkpoint=EXPERT,
        pitch_fusion=B1PitchFusion(REFINER / "pitch_fusion" / "best.pt"),
        clef_decoder=clef,
        accidental_decoder=B1AccidentalState(
            REFINER / "accidental_state" / "jitter" / "state.pt",
            REFINER / "accidental_state" / "jitter" / "native" / "best.pt",
            expert_sha256=digest),
        native_pitch=B1NativePitch(
            REFINER / "native_pitch" / digest / "best.pt", expert_sha256=digest),
        ratio_checkpoint=marks / "ratio.pt", group_checkpoint=marks / "group_ratio.pt",
        native_span_checkpoint=marks / "native_spans.pt")
    # The direction-three joint checkpoint's report configuration intentionally
    # omits the downstream native-pitch replay.  Its event posterior is the
    # proposed alternative and the standard accidental state remains active.
    direction3 = B1RefinedReader(
        checkpoint=direction_checkpoint or REFINER / "joint_event_v6" / "best.pt",
        tuplet_checkpoint=marks / "marks.pt", print_checkpoint=EXPERT,
        clef_decoder=clef,
        accidental_decoder=B1AccidentalState(
            REFINER / "accidental_state" / "state.pt",
            REFINER / "accidental_state" / "native" / "best.pt",
            expert_sha256=digest),
        ratio_checkpoint=marks / "ratio.pt", group_checkpoint=marks / "group_ratio.pt")
    return full, direction3


def page_path(name, domain):
    if domain == "print":
        return ROOT / ".local-tools" / "olimpic-1.0-synthetic" / (name + ".png")
    return OUT / "all_local_test" / "source" / "MUSCIMA++" / (name + ".png")


def source_names(domain, stage):
    if domain == "print":
        return split()[stage]
    return json.loads((OUT / "hand_split.json").read_bytes())[stage]


def cache_file(domain, stage, name):
    return CACHE / domain / stage / (name.replace("/", "_") + ".npz")


def load_groups(path):
    with np.load(path) as archive:
        groups = {}
        for key in archive.files:
            index, field = key.split(":")
            groups.setdefault(index, {})[field] = archive[key]
    return [groups[key] for key in sorted(groups, key=int)]


def pitch_value(value):
    return -1 if value == "R" else midi(value)


def duration_value(value):
    return Fraction(value)


def event_key(event):
    return pitch_value(event["pitch"]), duration_value(event["duration"])


def target_keys(group):
    result = {}
    for row, pitch, duration in zip(group["xy"], group["target"], group["duration_target"], strict=True):
        if pitch < 0 or (duration < 0).any():
            continue
        result[tuple(int(v) for v in row)] = (int(pitch), event_duration(duration))
    return result


def output_map(events):
    return {(int(event["staff"]), int(event["x"]) // 4, int(event["y"]) // 4): event
            for event in events}


def event_features(full, direction3):
    f_pitch, f_duration = event_key(full)
    d_pitch, d_duration = event_key(direction3)
    return np.asarray([
        float(full["confidence"]), float(direction3["confidence"]),
        float(f_pitch == d_pitch), float(f_duration == d_duration),
        np.clip(f_pitch, -1, 127) / 64, np.clip(d_pitch, -1, 127) / 64,
        float(f_duration == Fraction(0)), float(d_duration == Fraction(0)),
        np.log2(float(f_duration)) if f_duration > 0 else -8.,
        np.log2(float(d_duration)) if d_duration > 0 else -8.,
        float(full["attributes"][4]) / 4, float(direction3["attributes"][4]) / 4,
        (float(full["y"]) - 64) / 32, (float(direction3["y"]) - 64) / 32,
        float(full["attributes"][0]), float(direction3["attributes"][0]),
    ], dtype=np.float32)


def collect_pages(names, domain, stage, full_reader, direction_reader):
    rows = []
    for index, name in enumerate(names):
        cache = load_groups(cache_file(domain, stage, name))
        path = page_path(name, domain)
        full = full_reader.predict(path)
        direction3 = direction_reader.predict(path)
        fm, dm = output_map(full), output_map(direction3)
        for staff_index, group in enumerate(cache, 1):
            truth = target_keys(group)
            for xy, target in truth.items():
                key = (staff_index, xy[0], xy[1])
                if key not in fm or key not in dm:
                    continue
                f, d = fm[key], dm[key]
                fkey, dkey = event_key(f), event_key(d)
                if fkey == dkey:
                    continue
                rows.append(dict(features=event_features(f, d), full=fkey, direction3=dkey,
                                  truth=target, page=name, domain=domain))
        if (index + 1) % 20 == 0 or index + 1 == len(names):
            print("collected", domain, stage, index + 1, "/", len(names), flush=True)
    return rows


def fit(rows):
    useful = [row for row in rows if row["full"] != row["truth"] or row["direction3"] != row["truth"]]
    X = np.stack([row["features"] for row in useful])
    y = np.asarray([int(row["direction3"] == row["truth"] and row["full"] != row["truth"])
                    for row in useful])
    scaler = StandardScaler().fit(X)
    classifier = LogisticRegression(C=.1, class_weight="balanced", solver="liblinear",
                                    max_iter=500, random_state=77141)
    classifier.fit(scaler.transform(X), y)
    return scaler, classifier, dict(examples=len(y), direction3_helpful=int(y.sum()),
                                    full_helpful=int((y == 0).sum()))


def score(rows, scaler, classifier, cutoff=.5):
    if not rows:
        return dict(total=0)
    X = np.stack([row["features"] for row in rows])
    use = classifier.predict_proba(scaler.transform(X))[:, 1] >= cutoff
    prediction = [row["direction3"] if choose else row["full"]
                  for row, choose in zip(rows, use, strict=True)]
    full = sum(row["full"] == row["truth"] for row in rows)
    direction = sum(row["direction3"] == row["truth"] for row in rows)
    selected = sum(value == row["truth"] for value, row in zip(prediction, rows, strict=True))
    return dict(total=len(rows), full_correct=full, direction3_correct=direction,
                selected_correct=selected, selected_direction3=int(use.sum()),
                harmful=int(sum(choose and row["full"] == row["truth"]
                                for row, choose in zip(rows, use, strict=True))),
                helpful=int(sum(choose and row["direction3"] == row["truth"]
                                for row, choose in zip(rows, use, strict=True))))


def panel_score(scaler, classifier, cutoff=.5):
    root = OUT / "b1_refiner"
    source = root / "joint_event_v6_panel" / "predictions"
    best = root / "grandstaff_refiner_eval" / "predictions"
    fixed = []
    for page in panel():
        for index, item in enumerate(page["items"]):
            direction = json.loads((source / page["dataset"] / page["page"] / f"{index:02}.json").read_bytes())[
                "grandstaff_staff_context_gs_joint_event_v6"]
            full = json.loads((best / page["dataset"] / page["page"] / f"{index:02}.json").read_bytes())[
                "grandstaff_staff_context_jitter_state_native_spans_pitch"]
            fm, dm = output_map(full), output_map(direction)
            merged = []
            for event in full:
                key = (int(event["staff"]), int(event["x"]) // 4, int(event["y"]) // 4)
                alternative = dm.get(key)
                if alternative is None or event_key(event) == event_key(alternative):
                    merged.append(event)
                    continue
                choose = classifier.predict_proba(
                    scaler.transform(event_features(event, alternative)[None]))[0, 1] >= cutoff
                merged.append(alternative if choose else event)
            fixed.append((page, index, full, direction, merged))
    return fixed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-limit", type=int, default=240)
    parser.add_argument("--cutoff", type=float, default=.5)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    full_reader, direction_reader = reader_pair()
    rng = random.Random(77141)
    train_data = {}
    validation_data = {}
    for domain in ("print", "hand"):
        train = source_names(domain, "train")
        rng.shuffle(train)
        train = train[:args.train_limit] if domain == "print" else train
        train_data[domain] = collect_pages(train, domain, "train", full_reader, direction_reader)
        validation_data[domain] = collect_pages(source_names(domain, "validation"), domain, "validation",
                                                 full_reader, direction_reader)
    training = train_data["print"] + train_data["hand"]
    scaler, classifier, fit_info = fit(training)
    source_report = {domain: score(validation_data[domain], scaler, classifier, args.cutoff)
                     for domain in validation_data}
    fixed = panel_score(scaler, classifier, args.cutoff)
    report = dict(source_fit=fit_info, source_validation=source_report, cutoff=args.cutoff,
                  feature_count=16, manifest_sha256=hashlib.sha256(
                      (OUT.parent / "ten_per_dataset" / "manifest.json").read_bytes()).hexdigest())
    # Save classifier and an aggregate fixed-panel event audit.  Metric scoring
    # is kept separate so this artifact remains inspectable and reproducible.
    DEST.mkdir(parents=True, exist_ok=True)
    report["fixed_events"] = [{"dataset": page["dataset"], "page": page["page"], "item": index,
                                "full": len(full), "direction3": len(direction),
                                "selected": len(merged),
                                "selected_direction3": sum(event_key(a) != event_key(b)
                                                            for a, b in zip(full, merged, strict=True))}
                               for page, index, full, direction, merged in fixed]
    save_path = DEST / "selector_report.json"
    save_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    np.savez_compressed(DEST / "selector.npz", mean=scaler.mean_, scale=scaler.scale_,
                        weights=classifier.coef_[0], bias=classifier.intercept_,
                        cutoff=np.asarray([args.cutoff]))
    print(json.dumps(report, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
