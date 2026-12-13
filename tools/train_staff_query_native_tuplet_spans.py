"""Learn triplet spans from original GrandStaff images and aligned MusicXML members."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from staff_query_b1 import B1Reader
from staff_query_b1_refiner import B1TupletDecoder
from staff_query_data import save
from staff_query_repaired import RepairedReader
from staff_query_tuplets import TRIPLET_RATIOS, TupletMarkHead, select_members, with_ratio_evidence
from staff_ten_per_dataset import MANIFEST
from train_staff_query_group_ratio import DEST, MULTIWORK, native_staves
from train_staff_query_tuplet_marks import mark_loss, source as rendered_staves
from train_staff_query_tuplets import loss_for, tensor


@torch.inference_mode()
def validate(model, staves, baseline, *, allow_parallel=False, evidence_weights=(0.,)):
    thresholds = (.35, .5, .65, .8, .9, .95, .975, .99, 1.01)
    counts = {weight: {threshold: Counter() for threshold in thresholds} for weight in evidence_weights}
    for staff, original in zip(staves, baseline, strict=True):
        data = tensor(staff)
        output, _ = model(data)
        eligible = (original[:, 2] == 0) & (original[:, 3] == 0)
        positive = np.isin(staff["ratio"], TRIPLET_RATIOS)
        known = (staff["ratio"] == 0) | positive
        for weight, trials in counts.items():
            scored = with_ratio_evidence(output, data["event_logits"], weight) if weight else output
            for threshold, stats in trials.items():
                selected = eligible & select_members(scored, data["xy"], threshold, True, allow_parallel=allow_parallel)
                stats.update(fixes=int((selected & positive).sum()),
                             errors=int((selected & known & ~positive).sum()),
                             unknown=int((selected & ~known).sum()),
                             possible=int((eligible & positive).sum()))
    return counts if len(evidence_weights) > 1 else counts[evidence_weights[0]]


def load_native_spans(expert, source, *, with_durations=False):
    expert_hash = hashlib.sha256(expert.read_bytes()).hexdigest()
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = json.loads(source.read_bytes())
    if manifest["manifest_sha256"] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest():
        raise ValueError("Native alignments belong to a different fixed panel")
    cache_dir = DEST / "native_spans_source"
    suffix = "_durations" if with_durations else ""
    cache = cache_dir / f"{expert_hash}_{source_hash}{suffix}.npz"
    staves = {"train": [], "validation": []}
    if cache.is_file():
        with np.load(cache) as archive:
            grouped = {}
            for key in archive.files:
                stage, index, field = key.split(":")
                grouped.setdefault((stage, index), {})[field] = archive[key]
        for (stage, _), staff in grouped.items():
            staves[stage].append(staff)
    else:
        reader = B1Reader(reader=RepairedReader(print_checkpoint=expert))
        fields = {"xy", "hidden", "confidence", "original", "hand", "duration_original",
                  "event_logits", "rhythm_pixels", "staff_pixels", "ratio", "membership"}
        if with_durations:
            fields.add("duration_target")
        for stage, _, staff, _ in native_staves(manifest, reader, annotated_spans=True):
            staves[stage].append({name: staff[name] for name in fields})
        arrays = {f"{stage}:{index}:{name}": value
                  for stage, rows in staves.items() for index, staff in enumerate(rows)
                  for name, value in staff.items()}
        cache_dir.mkdir(exist_ok=True)
        temporary = cache.with_suffix(".tmp.npz")
        np.savez(temporary, **arrays)
        temporary.replace(cache)
        del reader
    return staves


def train(expert, steps, *, source=None, destination=DEST, rendered_only=False,
          calibrate_parallel=False, calibrate_evidence=False):
    paths = {name: DEST / f"{name}.pt" for name in ("marks", "ratio", "group_ratio")}
    paths["expert"] = expert
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    source = source or MULTIWORK / "source.json"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    parent = B1TupletDecoder(paths["marks"], paths["ratio"], paths["group_ratio"])
    staves = load_native_spans(expert, source)
    rendered = {stage: rendered_staves(stage) for stage in staves}
    baseline = {"native": [parent.corrected_durations(tensor(staff)).cpu().numpy()
                           for staff in staves["validation"]],
                "rendered": []}
    # The positioned render cache predates event-logit capture.
    render_parent = B1TupletDecoder(paths["marks"], paths["ratio"])
    baseline["rendered"] = [render_parent.corrected_durations(tensor(staff)).cpu().numpy()
                             for staff in rendered["validation"]]
    if calibrate_parallel or calibrate_evidence:
        checkpoint = destination / "native_spans.pt"
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["parent_sha256"] != hashes or state["source_sha256"] != source_hash:
            raise ValueError("Parallel spans require the original training and validation sources")
        model = TupletMarkHead().cuda().eval()
        model.load_state_dict(state["weights"])
        if calibrate_evidence:
            # The historic rendered validation cache lacks logits from this expert.
            # Use native validation for every weight, including the zero-weight control.
            weights = (0., .25, .5, 1., 2.)
            scores = validate(model, staves["validation"], baseline["native"], evidence_weights=weights)
            trials = [dict(weight=weight, threshold=threshold, **stats)
                      for weight, by_threshold in scores.items() for threshold, stats in by_threshold.items()]
            best = max(trials, key=lambda row: (row["fixes"] - row["errors"] - row["unknown"],
                                               -row["weight"], row["threshold"]))
            save(destination / "span_ratio_evidence_calibration.json", dict(selected=best, trials=trials))
            result = dict(threshold=best["threshold"], ratio_evidence_weight=best["weight"],
                          native={k: best[k] for k in ("fixes", "errors", "unknown", "possible")})
            temporary = destination / "ratio_evidence_spans.tmp"
            torch.save(dict(state, **result), temporary)
            temporary.replace(destination / "ratio_evidence_spans.pt")
            print(result, flush=True)
            return
        native = validate(model, staves["validation"], baseline["native"], allow_parallel=True)
        render = validate(model, rendered["validation"], baseline["rendered"], allow_parallel=True)
        threshold = select_threshold(native, render, staves["validation"], rendered["validation"])
        result = dict(threshold=threshold, native=dict(native[threshold]), rendered=dict(render[threshold]),
                      allow_parallel=True)
        save(destination / "parallel_span_calibration.json", result)
        tmp = destination / "parallel_spans.tmp"
        torch.save(dict(state, **result), tmp)
        tmp.replace(destination / "parallel_spans.pt")
        print(result, flush=True)
        return
    pools = [staves["train"], [staff for staff in staves["train"] if len(staff["membership"])],
             [staff for staff in rendered["train"] if len(staff["membership"])]]
    if rendered_only:
        pools = [rendered["train"], pools[2], pools[2]]
    if any(not pool for pool in pools):
        raise ValueError("Missing native or rendered triplet supervision")
    print("Native staves and annotated spans", {
        stage: (len(rows), sum(len(staff["membership"]) for staff in rows))
        for stage, rows in staves.items()}, flush=True)
    torch.manual_seed(77141)
    rng = np.random.default_rng(77141)
    model = TupletMarkHead().cuda()
    model.load_state_dict(parent.model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00004)
    history = []
    best = float("-inf")
    name = "rendered_span_control" if rendered_only else "native_spans"
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for pool in pools:
            staff = tensor(pool[rng.integers(len(pool))])
            output, marks = model(staff)
            objective = loss_for(staff, output)
            if "marks" in staff:
                objective += mark_loss(marks, staff["marks"])
            (objective / len(pools)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        schedule.step()
        if step % 200 and step != steps:
            continue
        model.eval()
        native = validate(model, staves["validation"], baseline["native"])
        render = validate(model, rendered["validation"], baseline["rendered"])

        threshold = select_threshold(native, render, staves["validation"], rendered["validation"])
        score = span_gain(native[threshold], len(staves["validation"])) + span_gain(render[threshold], len(rendered["validation"]))
        result = dict(step=step, score=score, threshold=threshold, native=dict(native[threshold]),
                      rendered=dict(render[threshold]))
        history.append(result)
        log_name = "rendered_span_control_training.json" if rendered_only else "native_span_training.json"
        save(destination / log_name, history)
        print(result, flush=True)
        if score > best:
            best = score
            temporary = destination / f"{name}.tmp"
            torch.save(dict(weights=model.state_dict(), parent_sha256=hashes,
                            source_sha256=source_hash, rendered_only=rendered_only, **result), temporary)
            temporary.replace(destination / f"{name}.pt")


def span_gain(stats, count):
    return (stats["fixes"] - stats["errors"] - stats["unknown"]) / count


def select_threshold(native, render, native_staves, rendered_staves):
    return max(native, key=lambda threshold: (span_gain(native[threshold], len(native_staves))
                                               + span_gain(render[threshold], len(rendered_staves)), threshold))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Replay the requested native alignment manifest")
    parser.add_argument("--destination", type=Path, default=DEST,
                        help="Write span checkpoints and logs to this directory")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--rendered-only", action="store_true",
                        help="Use rendered staves for all training batches while retaining the same validation")
    parser.add_argument("--calibrate-parallel", action="store_true",
                        help="Calibrate member-disjoint span selection on the existing native checkpoint")
    parser.add_argument("--calibrate-evidence", action="store_true",
                        help="Calibrate an event-posterior prior for triplet spans on native validation")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train(args.expert, args.steps, source=args.source, destination=args.destination, rendered_only=args.rendered_only,
          calibrate_parallel=args.calibrate_parallel, calibrate_evidence=args.calibrate_evidence)
