"""Train an event selector between the original B1 event and its joint correction."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from staff_query_b1_refiner import (B1EventRefiner, DURATIONS, PITCHES,
                                    joint_candidates, joint_event_gate_features,
                                    native_event_pitch_posterior)
from train_staff_query_b1_refiner import batch
from train_staff_query_b1_refiner import load_source
from staff_query_data import OUT, save


ROOT = OUT / "b1_refiner"
SOURCE = ROOT / "joint_event_v6" / "best.pt"
CACHE = ROOT / "joint_event_v4"
DESTINATION = ROOT / "joint_event_v10_selector"


def load_source_pages(directory):
    pages = []
    for path in sorted(Path(directory).glob("*.npz")):
        with np.load(path) as archive:
            groups = {}
            for key in archive.files:
                index, name = key.split(":")
                groups.setdefault(index, {})[name] = archive[key]
            pages.extend((path.stem, staff) for staff in groups.values())
    if not pages:
        raise ValueError(f"No cached source files in {directory}")
    return pages


@torch.inference_mode()
def collect(model, pages, thresholds, domain):
    records = []
    for start in range(0, len(pages), 4):
        selected = pages[start:start + 4]
        page_ids = [name for name, _ in selected]
        staves = [staff for _, staff in selected]
        data, groups = batch(staves)
        outputs = model(data, groups, len(selected), return_rhythm=True)
        joint_log_probs = outputs[4]
        duration_count = len(DURATIONS)
        joint_probability = joint_log_probs.exp().reshape(-1, PITCHES, duration_count)
        pitch_probability = joint_probability.sum(2)
        duration_probability = joint_probability.sum(1)
        joint_score, joint_prediction = joint_log_probs.max(1)
        pitch_score, pitch_prediction = pitch_probability.max(1)
        duration_score, duration_prediction = duration_probability.max(1)
        original_pitch = data["original"]
        old_duration = model.duration_index(data["duration_original"])
        old_pair = original_pitch.clamp_min(0) * duration_count + old_duration
        old_joint_score = joint_log_probs.gather(1, old_pair[:, None])[:, 0]
        old_pitch_score = pitch_probability.gather(
            1, original_pitch.clamp(0, PITCHES - 1)[:, None])[:, 0]
        old_duration_score = duration_probability.gather(1, old_duration[:, None])[:, 0]
        joint_margin = joint_score - old_joint_score
        pitch_margin = (pitch_score.clamp_min(1e-8).log() -
                        old_pitch_score.clamp_min(1e-8).log())
        duration_margin = (duration_score.clamp_min(1e-8).log() -
                           old_duration_score.clamp_min(1e-8).log())
        joint_pitch = joint_prediction // duration_count
        joint_duration = joint_prediction % duration_count
        native_posterior = native_event_pitch_posterior(data)
        features = joint_event_gate_features(
            data, joint_margin, pitch_margin, duration_margin,
            joint_pitch, joint_duration, pitch_prediction, duration_prediction,
            old_duration, native_posterior)
        corrected_pitch, corrected_rows = joint_candidates(
            model, joint_log_probs, outputs[3], data, thresholds)
        corrected_pitch = torch.as_tensor(corrected_pitch, device=data["original"].device)
        corrected_rows = torch.as_tensor(corrected_rows, device=data["original"].device)
        corrected_duration = model.duration_index(corrected_rows)
        corrected_pair = corrected_pitch.clamp_min(0) * duration_count + corrected_duration
        target_duration = model.duration_index(data["duration_target"].clamp_min(0))
        truth = data["target"] * duration_count + target_duration
        visible = (data["target"] >= 0) & (data["duration_target"] >= 0).all(1)
        event_pages = np.concatenate([
            np.full(len(staff["xy"]), page_id, dtype=object)
            for page_id, staff in selected
        ])
        records.append(dict(
            features=features[visible].cpu().numpy(),
            original=old_pair[visible].cpu().numpy(),
            corrected=corrected_pair[visible].cpu().numpy(),
            truth=truth[visible].cpu().numpy(),
            page=event_pages[visible.cpu().numpy()],
        ))
    return {key: np.concatenate([row[key] for row in records])
            for key in records[0]}


def selector_targets(rows):
    changed = rows["corrected"] != rows["original"]
    original_correct = rows["original"] == rows["truth"]
    corrected_correct = rows["corrected"] == rows["truth"]
    informative = changed & (original_correct != corrected_correct)
    return informative, corrected_correct[informative].astype(np.int64)


def report_selection(rows, selector):
    probability = selector.predict_proba(rows["features"])[:, 1]
    changed = rows["corrected"] != rows["original"]
    accept = (probability >= .5) & changed
    prediction = np.where(accept, rows["corrected"], rows["original"])
    return dict(total=len(prediction),
                original_correct=int((rows["original"] == rows["truth"]).sum()),
                corrected_correct=int((rows["corrected"] == rows["truth"]).sum()),
                selected_correct=int((prediction == rows["truth"]).sum()),
                accepted=int(accept.sum()),
                useful=int(((rows["corrected"] == rows["truth"]) &
                            (rows["original"] != rows["truth"]) & accept).sum()),
                harmful=int(((rows["corrected"] != rows["truth"]) &
                             (rows["original"] == rows["truth"]) & accept).sum()))


def fit_selector(train_rows):
    informative, targets = selector_targets(train_rows)
    features = train_rows["features"][informative]
    if len(np.unique(targets)) != 2 or len(targets) < 20:
        raise ValueError("Too few both helpful and harmful corrections to train a selector")
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(C=.1, class_weight="balanced", solver="liblinear",
                                    max_iter=500, random_state=77141)
    classifier.fit(scaler.transform(features), targets)
    return scaler, classifier, dict(examples=len(targets), helpful=int(targets.sum()),
                                    harmful=int(len(targets) - targets.sum()))


def train(source=SOURCE, cache=CACHE, destination=DESTINATION):
    state = torch.load(source, map_location="cpu", weights_only=True)
    model = B1EventRefiner(**state["options"]).cuda().eval()
    model.load_state_dict(state["model"])
    training = {}
    validation = {}
    selectors = {}
    result = {}
    for domain in ("print", "hand"):
        training[domain] = collect(
            model, load_source_pages(cache / "source_rhythm" / domain / "train"),
            state["threshold"], domain)
        validation[domain] = collect(
            model, load_source_pages(cache / "source_rhythm" / domain / "validation"),
            state["threshold"], domain)
        scaler, classifier, fit_info = fit_selector(training[domain])
        cutoff = .5
        selector = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                        weights=classifier.coef_[0].tolist(), bias=float(classifier.intercept_[0]),
                        cutoff=float(cutoff))
        selectors[domain] = selector
        probability = classifier.predict_proba(
            scaler.transform(validation[domain]["features"]))[:, 1]
        # Report the held-out source-validation behavior at its selected cutoff.
        changed = validation[domain]["corrected"] != validation[domain]["original"]
        accept = (probability >= cutoff) & changed
        prediction = np.where(accept, validation[domain]["corrected"],
                              validation[domain]["original"])
        result[domain] = dict(fit=fit_info, threshold=float(cutoff),
                              validation_total=len(prediction),
                              original_correct=int((validation[domain]["original"] ==
                                                    validation[domain]["truth"]).sum()),
                              corrected_correct=int((validation[domain]["corrected"] ==
                                                     validation[domain]["truth"]).sum()),
                              selected_correct=int((prediction == validation[domain]["truth"]).sum()),
                              accepted=int(accept.sum()))
    calibrated = dict(state)
    calibrated["threshold"] = dict(state["threshold"])
    calibrated["threshold"]["joint"] = {
        domain: dict(spec, selector=selectors[domain])
        for domain, spec in state["threshold"]["joint"].items()
    }
    destination.mkdir(parents=True, exist_ok=True)
    audit = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 cache_source=json.loads((cache / "proposal_source.json").read_bytes()),
                 selector_features=17, domains=result)
    save(destination / "selector_training.json", audit)
    calibrated["selector_sha256"] = hashlib.sha256(
        (destination / "selector_training.json").read_bytes()).hexdigest()
    temporary = destination / "best.tmp"
    torch.save(calibrated, temporary)
    temporary.replace(destination / "best.pt")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train(args.source.resolve(), args.cache.resolve(), args.destination.resolve())
