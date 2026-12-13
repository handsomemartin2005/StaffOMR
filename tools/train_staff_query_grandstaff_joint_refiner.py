"""Fine-tune the direction-three joint event decoder on held-out-work GrandStaff labels.

The cache is produced by ``train_staff_query_grandstaff_refiner.py``.  It contains
the B1 event context, exact rendered note targets, duration targets, and the
native event-pitch posterior from the sparse event decoder.  The fine-tuning
checkpoint is used as a GrandStaff print-domain expert and is evaluated against
the frozen ten-page panel by ``evaluate_staff_query_b1_refiner.py``.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from staff_query_b1_refiner import B1EventRefiner, DURATIONS, PITCHES
from train_staff_query_b1_refiner import batch, validate_joint_event, load_source
from train_staff_query_grandstaff_refiner import load_stage, DEST as CACHE_DIR, EXPERT
from staff_query_data import OUT, save


BASE = OUT / "b1_refiner" / "joint_event_jitter" / "joint_event_v2" / "best.pt"
DEST = OUT / "b1_refiner" / "grandstaff_refiner" / "joint_event_v3"
MIXED_DEST = OUT / "b1_refiner" / "joint_event_v4"


def model_options():
    # The residual event-pitch pathway is the direction-three native-resolution
    # cue. Onset pooling supplies event-level chord consistency.
    return dict(attention=True, grammar=True, rhythm=True, proposals=False,
                rhythm_context=None, joint_event=True, phase_film=False,
                pitch_seed=False, onset_consistency=True, event_pitch=True,
                event_pitch_residual=True, deep_attention=False, joint_rank=16)


def load_model(initial_path=BASE):
    initial = torch.load(initial_path, map_location="cpu", weights_only=True)
    model = B1EventRefiner(**model_options()).cuda()
    current = model.state_dict()
    compatible = {key: value for key, value in initial["model"].items()
                  if key in current and value.shape == current[key].shape}
    model.load_state_dict(compatible, strict=False)
    # The additional event-pitch projection is zero at initialization so the
    # mixed-domain joint decoder remains the starting function.
    old_project = initial["model"]["project.0.weight"]
    with torch.no_grad():
        model.project[0].weight[:, :old_project.shape[1]].copy_(old_project)
        model.project[0].weight[:, old_project.shape[1]:].zero_()
    return model, initial


def score(model, staves):
    value, thresholds, domains = validate_joint_event(model, {"grandstaff": staves})
    return dict(score=100 * value, threshold=thresholds["grandstaff"],
                domains=domains["grandstaff"])


def score_domains(model, development):
    value, thresholds, domains = validate_joint_event(model, development)
    return 100 * value, thresholds, domains


def train(steps, seed, destination=MIXED_DEST, initial_path=BASE, cache_dir=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cache = (cache_dir or destination) / "source_rhythm"
    training = {domain: load_source(domain, "train", cache) for domain in ("print", "hand")}
    development = {domain: load_source(domain, "validation", cache) for domain in ("print", "hand")}
    model, initial = load_model(initial_path)
    trainable_prefixes = ("event_pitch_projection.", "attention.", "pitch_embedding",
                          "duration_embedding", "joint_context.")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(trainable_prefixes))
    destination.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters()
                                   if parameter.requires_grad), lr=1e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=2e-5)
    best = -float("inf")
    history = []
    for step in range(1, steps + 1):
        selected = [training[domain][i] for domain in training
                    for i in rng.integers(len(training[domain]), size=5)]
        data, groups = batch(selected)
        model.train()
        outputs = model(data, groups, len(selected), return_rhythm=True)
        joint = outputs[4]
        duration_target = data["duration_target"]
        valid = (data["target"] >= 0) & (duration_target >= 0).all(1)
        if not valid.any():
            continue
        target_duration = model.duration_index(duration_target[valid])
        target = data["target"][valid] * len(DURATIONS) + target_duration
        old_duration = model.duration_index(data["duration_original"][valid])
        old = data["original"][valid].clamp_min(0) * len(DURATIONS) + old_duration
        row = torch.arange(len(target), device=target.device)
        weights = 1 + 1.5 * (old != target).float()
        loss = -(joint[valid][row, target].clamp_min(1e-8).log() * weights).sum() / weights.sum()
        # Preserve the marginal pitch and duration supervision while adapting
        # the low-rank joint compatibility table to the exact score domain.
        pitch_probability = joint[valid].exp().reshape(-1, PITCHES, len(DURATIONS)).sum(2)
        duration_probability = joint[valid].exp().reshape(-1, PITCHES, len(DURATIONS)).sum(1)
        loss -= 0.20 * pitch_probability[row, data["target"][valid]].clamp_min(1e-8).log().mean()
        loss -= 0.20 * duration_probability[row, target_duration].clamp_min(1e-8).log().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        schedule.step()
        if step % 100 and step != steps:
            continue
        model.eval()
        score_value, thresholds, domains = score_domains(model, development)
        result = dict(step=step, loss=float(loss.detach()), score=score_value,
                      thresholds=thresholds, domains=domains)
        history.append(result)
        print(result, flush=True)
        if score_value > best:
            best = score_value
            state = dict(model=model.state_dict(), options=model_options(),
                         threshold=dict(joint=thresholds), step=step,
                         seed=seed, score=best,
                         expert_sha256=hashlib.sha256(EXPERT.read_bytes()).hexdigest(),
                         initial_sha256=hashlib.sha256(initial_path.read_bytes()).hexdigest(),
                         cache_source=json.loads(((cache_dir or destination) /
                                                  "proposal_source.json").read_bytes()))
            temporary = destination / "best.tmp"
            torch.save(state, temporary)
            temporary.replace(destination / "best.pt")
        save(destination / "training.json", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--seed", type=int, default=77141)
    parser.add_argument("--destination", type=Path, default=MIXED_DEST)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--initial", type=Path, default=BASE)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train(args.steps, args.seed, args.destination.resolve(), args.initial.resolve(),
          None if args.cache_dir is None else args.cache_dir.resolve())
