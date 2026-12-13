"""Compare both B1 decoders on the fixed page panel."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from fractions import Fraction

import cv2
import torch

from evaluate_full_header import reference
from staff_query_b1 import B1Reader, EVENT_CHECKPOINT
from staff_query_data import OUT, ROOT, save
from staff_ten_per_dataset import panel, MANIFEST


DEST = OUT / "b1_events"
SEMITONES = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))


def event_token(pitch, duration):
    if pitch != "R":
        spelling, octave = pitch.split("@")
        pitch = 12 * (int(octave) + 1) + SEMITONES[spelling[0]] + Fraction(spelling[1:])
    return pitch, Fraction(duration)


def read_gold(item, page, manuscript_gold):
    if item["format"] == "symbols":
        return None
    if item["format"] == "muscima":
        return manuscript_gold[page]
    events, _ = reference(item)
    gold = Counter()
    for (pitch, duration), count in events.items():
        gold[event_token(pitch, duration)] += count
    return gold


def marginals(events):
    pitch, duration = Counter(), Counter()
    for (note, length), count in events.items():
        pitch[note] += count
        duration[length] += count
    return pitch, duration


def measure(gold, events):
    prediction = Counter(event_token(event["pitch"], event["duration"]) for event in events)
    counts = Counter(predicted=prediction.total())
    if gold is not None:
        gold_pitch, gold_duration = marginals(gold)
        pred_pitch, pred_duration = marginals(prediction)
        counts.update(gold=gold.total(), joint=(gold & prediction).total(),
                      pitch=(gold_pitch & pred_pitch).total(),
                      duration=(gold_duration & pred_duration).total())
    return counts


def summarize(counts):
    if "gold" not in counts:
        return dict(counts)
    denominator = counts["gold"] + counts["predicted"]
    return {**counts, **{metric + "_f1": 200 * counts[metric] / max(1, denominator)
                        for metric in ("joint", "pitch", "duration")}}


def anchors(events):
    return [(event["staff"], event["x"], event["y"], event["confidence"]) for event in events]


def main(cached=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    pages = panel()
    manuscript_gold = {}
    audit = OUT / "selective_base/reference_consistency_audit.csv"
    with audit.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["dataset"] == "MUSCIMA++":
                manuscript_gold.setdefault(row["page"], Counter())[
                    event_token(row["reviewed"], row["duration"])] += 1
    if not cached:
        historical = json.loads((ROOT / "outputs/external_comparison_v1/manifest.json").read_bytes())
        historical = {row["image_sha256"]: ROOT / row["cache"] for row in historical}
        reader = B1Reader(with_events=True)
    totals = {}
    results = []
    replay = Counter()
    for page in pages:
        dataset, name = page["dataset"], page["page"]
        per_page = {"B1": Counter(), "B1+events": Counter()}
        diagnostics = {"events_pitch_only": Counter(), "events_duration_only": Counter()}
        dataset_totals = totals.setdefault(dataset, dict(unit=page["unit"], pages=0, inputs=0,
                                                         B1=Counter(), **{"B1+events": Counter()}))
        for index, item in enumerate(page["items"]):
            path = ROOT / item["image"]
            gold = read_gold(item, name, manuscript_gold)
            prediction_path = DEST / "predictions" / dataset / name / f"{index:02}.json"
            if cached:
                prediction = json.loads(prediction_path.read_bytes())
                if prediction["item"] != item:
                    raise ValueError(f"Cached input differs from manifest on {path}")
                baseline, integrated = prediction["B1"], prediction["B1+events"]
                replay_matches = prediction["original_replay_matches"]
            else:
                baseline = reader.predict(path)
                integrated = reader.predict(path, decoder="events")
                cache = historical.get(item["image_sha256"])
                replay_matches = None
                if cache:
                    previous = json.loads(cache.read_bytes())
                    replay_matches = ([e["pitch"] for e in baseline] == previous["B1"]
                                      and [e["duration"] for e in baseline] ==
                                      [e["duration"] for e in previous["A"]])
                save(prediction_path, dict(item=item, original_replay_matches=replay_matches,
                                           B1=baseline, **{"B1+events": integrated}))
            if anchors(baseline) != anchors(integrated):
                raise ValueError(f"Candidate mismatch on {path}")
            replay[{True: "matched", False: "different", None: "unavailable"}[replay_matches]] += 1
            for method, events in (("B1", baseline), ("B1+events", integrated)):
                per_page[method].update(measure(gold, events))
            if gold is not None:
                for metric, counts in (("pitch", diagnostics["events_pitch_only"]),
                                       ("duration", diagnostics["events_duration_only"])):
                    counts.update(measure(gold, [dict(old, **{metric: new[metric]})
                                                 for old, new in zip(baseline, integrated, strict=True)]))
        for method, counts in per_page.items():
            dataset_totals[method].update(counts)
        dataset_totals["pages"] += 1
        dataset_totals["inputs"] += len(page["items"])
        for diagnostic, counts in diagnostics.items():
            if counts:
                dataset_totals.setdefault("diagnostics", {}).setdefault(diagnostic, Counter()).update(counts)
        row = dict(dataset=dataset, page=name, unit=page["unit"], inputs=len(page["items"]),
                   **{method: summarize(counts) for method, counts in per_page.items()})
        results.append(row)
        print(dataset, name, len(page["items"]),
              *(round(row[m]["joint_f1"], 2) if "joint_f1" in row[m] else row[m]["predicted"]
                for m in per_page), flush=True)
    for data in totals.values():
        for method in ("B1", "B1+events"):
            data[method] = summarize(data[method])
        if "diagnostics" in data:
            data["diagnostics"] = {name: summarize(counts)
                                   for name, counts in data["diagnostics"].items()}
    save(DEST / "report.json",
         dict(manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
              event_checkpoint_sha256=hashlib.sha256(EVENT_CHECKPOINT.read_bytes()).hexdigest(),
              manuscript_reference_sha256=hashlib.sha256(audit.read_bytes()).hexdigest(),
              metric="Written semitone and exact rational duration matched within each image",
              original_replay=dict(replay),
              datasets=totals, pages=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true", help="Score saved predictions")
    main(cached=parser.parse_args().cached)
