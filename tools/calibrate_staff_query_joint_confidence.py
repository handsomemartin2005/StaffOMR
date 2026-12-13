"""Calibrate confidence-adaptive acceptance thresholds on source validation data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from staff_query_b1 import H1_BASES
from staff_query_b1_refiner import B1EventRefiner, DURATIONS, NATURAL, PITCHES
from train_staff_query_b1_refiner import batch, load_source
from staff_query_data import MID, OUT, SPACE, save


ROOT = OUT / "b1_refiner"
SOURCE = ROOT / "joint_event_v5" / "best.pt"
CACHE = ROOT / "joint_event_v4"
DESTINATION = ROOT / "joint_event_v8"
CUTOFFS = (-4., -2., -1., -.5, -.25, 0., .25, .5, 1., 2., 4., 6., 1e6)
SLOPES = (-8., -4., -2., 0., 2., 4., 8.)
SUPPORT_SLOPES = (0., 1., 3., 6.)


@torch.inference_mode()
def collect(model, staves):
    records = []
    for start in range(0, len(staves), 4):
        selected = staves[start:start + 4]
        data, groups = batch(selected)
        joint_log_probs = model(data, groups, len(selected), return_rhythm=True)[4]
        visible = (data["target"] >= 0) & (data["duration_target"] >= 0).all(1)
        duration_count = len(DURATIONS)
        joint_probability = joint_log_probs.exp().reshape(-1, PITCHES, duration_count)
        pitch_probability = joint_probability.sum(2)
        duration_probability = joint_probability.sum(1)
        joint_score, joint_prediction = joint_log_probs.max(1)
        pitch_score, pitch_prediction = pitch_probability.max(1)
        duration_score, duration_prediction = duration_probability.max(1)
        original_pitch = data["original"]
        original_duration = model.duration_index(data["duration_original"])
        old_pair = original_pitch.clamp_min(0) * duration_count + original_duration
        old_joint_score = joint_log_probs.gather(1, old_pair[:, None])[:, 0]
        old_pitch_score = pitch_probability.gather(
            1, original_pitch.clamp(0, PITCHES - 1)[:, None])[:, 0]
        old_duration_score = duration_probability.gather(1, original_duration[:, None])[:, 0]
        joint_margin = joint_score - old_joint_score
        pitch_margin = (pitch_score.clamp_min(1e-8).log() -
                        old_pitch_score.clamp_min(1e-8).log())
        duration_margin = (duration_score.clamp_min(1e-8).log() -
                           old_duration_score.clamp_min(1e-8).log())
        evidence = data["event_pitch"].float()
        steps = (MID + 2 * SPACE) // 4 - data["xy"][:, 1]
        diatonic = steps[:, None] + data["xy"].new_tensor(H1_BASES[:evidence.shape[1]])
        natural = (diatonic // 7 + 1) * 12 + data["xy"].new_tensor(NATURAL)[diatonic % 7]
        spellings = natural[:, :, None] + data["xy"].new_tensor((-2, -1, 0, 1, 2))
        native_pitch = evidence.new_zeros((len(evidence), PITCHES))
        native_pitch.scatter_add_(1, spellings.flatten(1).clamp(0, PITCHES - 1),
                                  evidence.flatten(1))
        native_pitch = native_pitch / native_pitch.sum(1, keepdim=True).clamp_min(1e-8)
        native_confidence, native_prediction = native_pitch.max(1)
        joint_agreement = (native_prediction == (joint_prediction // duration_count)).float()
        pitch_agreement = (native_prediction == pitch_prediction).float()
        truth_duration = model.duration_index(data["duration_target"].clamp_min(0))
        truth = data["target"] * duration_count + truth_duration
        values = torch.stack((joint_margin, joint_prediction, pitch_margin, pitch_prediction,
                              duration_margin, duration_prediction, truth, old_pair,
                              data["confidence"].float(), original_pitch, native_confidence,
                              joint_agreement, pitch_agreement), 1)
        records.append(values[visible].cpu().numpy())
    return np.concatenate(records)


def select_thresholds(values, slopes=SLOPES, support_slopes=SUPPORT_SLOPES):
    (joint_margin, joint_candidate, pitch_margin, pitch_candidate,
     duration_margin, duration_candidate, truth, old, confidence,
     original_pitch, native_confidence, joint_agreement, pitch_agreement) = values.T
    old_correct = old == truth
    best = None
    for slope in slopes:
        adjustment = slope * (.5 - confidence)
        adjusted_duration = duration_margin - adjustment
        for support_slope in support_slopes:
            adjusted_joint = (joint_margin - adjustment -
                              support_slope * native_confidence * (1 - 2 * joint_agreement))
            adjusted_pitch = (pitch_margin - adjustment -
                              support_slope * native_confidence * (1 - 2 * pitch_agreement))
            for joint_cutoff in CUTOFFS:
                joint_update = (adjusted_joint >= joint_cutoff) & (original_pitch >= 0)
                partial = np.where(joint_update, joint_candidate, old)
                for pitch_cutoff in CUTOFFS:
                    pitch_update = ((adjusted_pitch >= pitch_cutoff) & (original_pitch >= 0)
                                    & ~joint_update)
                    with_pitch = np.where(pitch_update,
                                          pitch_candidate * len(DURATIONS) + old % len(DURATIONS),
                                          partial)
                    for duration_cutoff in CUTOFFS:
                        duration_update = (adjusted_duration >= duration_cutoff) & ~joint_update
                        corrected = np.where(
                            duration_update,
                            (with_pitch // len(DURATIONS)) * len(DURATIONS) + duration_candidate,
                            with_pitch)
                        correct = int((corrected == truth).sum())
                        changes = int((corrected != old).sum())
                        rank = (correct, -changes, -abs(slope), -abs(support_slope))
                        if best is None or rank > best[0]:
                            best = (rank, slope, support_slope, joint_cutoff,
                                    pitch_cutoff, duration_cutoff)
    _, slope, support_slope, joint, pitch, duration = best
    return dict(joint=joint, pitch=pitch, duration=duration,
                confidence_slope=slope,
                native_support_slope=support_slope,
                count=len(truth), baseline=int(old_correct.sum()), correct=best[0][0],
                changes=int(best[0][1] * -1))


def calibrate(source=SOURCE, cache=CACHE, destination=DESTINATION, slopes=SLOPES,
              support_slopes=SUPPORT_SLOPES):
    state = torch.load(source, map_location="cpu", weights_only=True)
    model = B1EventRefiner(**state["options"]).cuda().eval()
    model.load_state_dict(state["model"])
    validation = {}
    for domain in ("print", "hand"):
        staves = load_source(domain, "validation", cache / "source_rhythm")
        validation[domain] = select_thresholds(collect(model, staves), slopes, support_slopes)
    destination.mkdir(parents=True, exist_ok=True)
    result = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  cache_source=json.loads((cache / "proposal_source.json").read_bytes()),
                  domains=validation)
    save(destination / "calibration.json", result)
    calibrated = dict(state)
    calibrated["threshold"] = {"joint": {
        domain: {key: values[key] for key in ("joint", "pitch", "duration", "confidence_slope",
                                               "native_support_slope")}
        for domain, values in validation.items()
    }}
    calibrated["calibration_sha256"] = hashlib.sha256(
        (destination / "calibration.json").read_bytes()).hexdigest()
    temporary = destination / "best.tmp"
    torch.save(calibrated, temporary)
    temporary.replace(destination / "best.pt")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--slopes", nargs="+", type=float, default=list(SLOPES))
    parser.add_argument("--support-slopes", nargs="+", type=float,
                        default=list(SUPPORT_SLOPES))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    calibrate(args.source.resolve(), args.cache.resolve(), args.destination.resolve(),
              args.slopes, args.support_slopes)
