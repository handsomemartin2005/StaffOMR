"""Staff-relative event attention and differentiable pitch correction for RIGOR-B1."""
import hashlib
from fractions import Fraction
from itertools import product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from staff_query_b1 import B1Reader, H1_BASES
from staff_query_data import LETTERS, MID, OUT, RATIOS, SPACE, TYPES
from staff_query_model import DIM, SparseEventInteraction
from staff_query_repaired import RepairedReader
from staff_query_tuplets import (TRIPLET, TupletGroupFusion, TupletHead, TupletMarkHead, TupletRatioFusion,
                                group_event_probability, group_ratio_features, ratio_changes, ratio_features,
                                select_members, with_ratio_evidence)


NATURAL = (0, 2, 4, 5, 7, 9, 11)
PITCHES = 128
EVENT_PITCH_BASES = 9
ROW_SHIFTS = (-2, -1, 0, 1, 2)
REFINER_DIR = OUT / "b1_refiner"
DURATION_SIZES = (len(TYPES), 4, len(RATIOS), 2)
DURATION_ROWS = tuple(product(*(range(size) for size in DURATION_SIZES)))


def event_duration(row):
    typ, dots, ratio, grace = map(int, row)
    actual, normal = RATIOS[ratio]
    return (Fraction(0) if grace else
            Fraction(2)**(typ-4) * (2-Fraction(1, 2**dots)) * Fraction(normal, actual))


DURATIONS = tuple(sorted({event_duration(row) for row in DURATION_ROWS}))
DURATION_IDS = {duration: index for index, duration in enumerate(DURATIONS)}


def midi(spelling):
    if spelling == "R":
        return -1
    note, octave = spelling.split("@")
    return 12 * (int(octave) + 1) + NATURAL[LETTERS.index(note[0])] + int(note[1:])


def staff_inputs(staff, hand, rhythm=False, proposals=False):
    events = staff["events"]
    xy = np.asarray([(e["x"] // 4, e["y"] // 4) for e in events], dtype=np.int64)
    inputs = {
        "xy": xy, "pixels": staff["pixels"], "hidden": staff["hidden"],
        "clef": np.broadcast_to(staff["clef"], (len(events), len(H1_BASES))).copy(),
        "key": np.full(len(events), staff["key"], dtype=np.int64),
        "hand": np.full(len(events), hand, dtype=np.float32),
        "confidence": np.asarray([e["confidence"] for e in events], dtype=np.float32),
        "original": np.asarray([midi(e["pitch"]) for e in events], dtype=np.int64),
    }
    if "event_pitch" in staff:
        evidence = np.asarray(staff["event_pitch"], dtype=np.float32)
        normalized = np.zeros((len(evidence), EVENT_PITCH_BASES, 5), dtype=np.float32)
        normalized[:, :min(EVENT_PITCH_BASES, evidence.shape[1])] = evidence[:, :EVENT_PITCH_BASES]
        inputs["event_pitch"] = normalized
    if rhythm:
        inputs["duration_original"] = np.asarray(
            [[event["attributes"][col] for col in (1, 2, 3, 6)] for event in events], dtype=np.int64)
    if proposals:
        inputs["kept"] = np.asarray([event["kept"] for event in events], dtype=np.bool_)
    return inputs


class B1EventRefiner(nn.Module):
    def __init__(self, attention=True, grammar=True, rhythm=False, proposals=False, rhythm_context=None,
                 joint_event=False, phase_film=False, pitch_seed=False, onset_consistency=False,
                 event_pitch=False, event_pitch_residual=False, deep_attention=False,
                 joint_rank=8):
        super().__init__()
        if proposals and not rhythm:
            raise ValueError("Weak proposals require a duration decoder")
        if joint_event and (not rhythm or proposals):
            raise ValueError("Joint pitch-duration decoding requires rhythmic labels without weak proposals")
        self.attention = (SparseEventInteraction(onset_consistency=onset_consistency,
                                                 depth=3 if deep_attention else 2)
                          if attention else None)
        self.grammar = grammar
        self.rhythm = rhythm
        self.proposals = proposals
        self.rhythm_context = rhythm_context
        self.joint_event = joint_event
        self.phase_film = phase_film
        self.pitch_seed = pitch_seed
        self.onset_consistency = onset_consistency
        self.event_pitch = event_pitch
        self.event_pitch_residual = event_pitch_residual
        self.deep_attention = deep_attention
        self.visual = nn.Sequential(nn.Conv2d(1, 16, 5, stride=4, padding=2), nn.SiLU(),
                                    nn.Conv2d(16, 16, 3, padding=1), nn.SiLU())
        self.pitch_seed_embedding = nn.Embedding(PITCHES + 1, 16) if pitch_seed else None
        self.event_pitch_projection = (nn.Sequential(nn.Linear(EVENT_PITCH_BASES * 5,
                                                               80 if event_pitch_residual else 32),
                                                     nn.LayerNorm(80 if event_pitch_residual else 32),
                                                     nn.SiLU())
                                       if event_pitch else None)
        if event_pitch_residual:
            nn.init.zeros_(self.event_pitch_projection[0].weight)
            nn.init.zeros_(self.event_pitch_projection[0].bias)
        project_input = (96 + 80 + len(H1_BASES) + 3 + (16 if pitch_seed else 0) +
                         (32 if event_pitch and not event_pitch_residual else 0))
        self.project = nn.Sequential(nn.Linear(project_input, 80),
                                     nn.LayerNorm(80), nn.SiLU())
        if phase_film:
            self.staff_phase_encoder = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 160))
            nn.init.zeros_(self.staff_phase_encoder[-1].weight)
            nn.init.zeros_(self.staff_phase_encoder[-1].bias)
        self.clef = nn.Linear(80, len(H1_BASES))
        self.position = nn.Linear(80, len(ROW_SHIFTS))
        self.local = nn.Linear(80, 5)
        self.gates = nn.Linear(80, 2)
        self.unconstrained = nn.Linear(80, PITCHES) if not grammar else None
        if proposals:
            self.proposal_head = nn.Linear(83, 3)
        if rhythm:
            self.duration_head = nn.Linear(80 + sum(DURATION_SIZES), sum(DURATION_SIZES))
            self.duration_gate = nn.Linear(80 + sum(DURATION_SIZES), 1)
            nn.init.constant_(self.duration_gate.bias, -2.)
            self.register_buffer("duration_rows", torch.tensor(DURATION_ROWS))
            self.register_buffer("duration_ids", torch.tensor(
                [DURATION_IDS[event_duration(row)] for row in DURATION_ROWS]))
        self.joint_rank = joint_rank
        if joint_event:
            rank = joint_rank
            self.pitch_embedding = nn.Parameter(torch.randn(PITCHES, rank) * .02)
            self.duration_embedding = nn.Parameter(torch.randn(len(DURATIONS), rank) * .02)
            self.joint_context = nn.Linear(80, rank)
            nn.init.zeros_(self.joint_context.weight)
            nn.init.zeros_(self.joint_context.bias)
        if rhythm_context:
            offsets = torch.tensor([(x, y) for y in (-28, -20, -12, 0, 12, 20, 28)
                                    for x in (-12, -4, 4, 12)])
            self.register_buffer("rhythm_xy", (offsets + torch.tensor([24, 36])) / 4)
            self.rhythm_visual = nn.Sequential(nn.Conv2d(1, 16, 7, stride=4, padding=3), nn.SiLU(),
                                               nn.Conv2d(16, 16, 3, padding=1), nn.SiLU())
            self.rhythm_fuse = nn.Sequential(nn.Linear(offsets.shape[0] * 16 + 80, 80),
                                              nn.LayerNorm(80), nn.SiLU())
            self.rhythm_attention = SparseEventInteraction()
            rows = torch.arange(73) - 36
            columns = torch.arange(49) - 24
            self.register_buffer("rhythm_local_mask", (rows.abs()[:, None] <= 12) &
                                 (columns.abs()[None, :] <= 16))
        nn.init.constant_(self.gates.bias, -2.0)
        nn.init.zeros_(self.clef.weight)
        nn.init.zeros_(self.clef.bias)
        self.register_buffer("bases", torch.tensor(H1_BASES))
        self.register_buffer("natural", torch.tensor(NATURAL))
        self.register_buffer("row_shifts", torch.tensor(ROW_SHIFTS))
        table = torch.zeros((15, 7), dtype=torch.long)
        for index, letter in enumerate("FCGDAEB", 1):
            table[7 + index:, LETTERS.index(letter)] = 1
        for index, letter in enumerate("BEADGCF", 1):
            table[:8 - index, LETTERS.index(letter)] = -1
        self.register_buffer("signature", F.one_hot(table + 2, 5).float())
        # Sample the likely accidental position and the glyph above/below the center.
        offsets = torch.tensor([[-12, 0], [-7, 0], [-3, 0], [0, 0], [0, -8], [0, 8]])
        self.register_buffer("sample_xy", (offsets * 2 + torch.tensor([32, 24])) / 4)

    def forward(self, data, group, groups, *, return_components=False, return_rhythm=False):
        pixels = data["pixels"][:, None].float() / 255
        visual = self.visual(pixels)
        scale = visual.new_tensor([visual.shape[-1] - 1, visual.shape[-2] - 1])
        grid = (2 * self.sample_xy / scale - 1)[None, :, None].expand(len(pixels), -1, -1, -1)
        local_visual = F.grid_sample(visual, grid, align_corners=True).flatten(1)
        x, y = data["xy"].unbind(dim=1)
        clef_prior = data["clef"].float().log_softmax(dim=-1)
        extras = torch.stack((data["confidence"], data["hand"], data["key"] / 7), dim=1)
        feature_parts = [local_visual, data["hidden"].float(), clef_prior.exp(), extras]
        if self.pitch_seed:
            pitch_index = data["original"].clamp(-1, PITCHES - 1) + 1
            feature_parts.append(self.pitch_seed_embedding(pitch_index))
        if self.event_pitch:
            evidence = data.get("event_pitch")
            if evidence is None:
                evidence = local_visual.new_zeros((len(local_visual), EVENT_PITCH_BASES, 5))
            event_features = self.event_pitch_projection(evidence.flatten(1))
            if self.event_pitch_residual:
                features = self.project(torch.cat(feature_parts, dim=1)) + event_features
                feature_parts = None
            else:
                feature_parts.append(event_features)
        if feature_parts is not None:
            features = self.project(torch.cat(feature_parts, dim=1))
        if self.phase_film:
            staff_y = (y.float() * 4 - MID) / SPACE
            phase = torch.stack((staff_y, torch.sin(2 * torch.pi * staff_y),
                                 torch.cos(2 * torch.pi * staff_y), torch.sin(torch.pi * staff_y),
                                 torch.cos(torch.pi * staff_y)), dim=1)
            gamma, beta = self.staff_phase_encoder(phase).chunk(2, dim=1)
            features = features * (1 + gamma) + beta
        if self.attention is not None:
            features = self.attention(features, torch.stack((group, y, x), dim=1), groups)
        local_gate, change_gate = self.gates(features).sigmoid().unbind(dim=1)
        if self.grammar:
            note_steps = (MID + 2 * SPACE) // 4 - y
            diatonic = self.bases[None, :, None] + note_steps[:, None, None] + self.row_shifts
            letter = diatonic % 7
            natural = (diatonic // 7 + 1) * 12 + self.natural[letter]
            spellings = natural[..., None] + torch.arange(-2, 3, device=y.device)
            clef_probs = (clef_prior + self.clef(features)).softmax(dim=-1)
            position = self.position(features).softmax(dim=-1)
            key_prob = self.signature[data["key"][:, None, None] + 7, letter]
            local = self.local(features).softmax(dim=-1)
            alter = (local_gate[:, None, None, None] * local[:, None, None, :]
                     + (1 - local_gate[:, None, None, None]) * key_prob)
            joint = clef_probs[:, :, None, None] * position[:, None, :, None] * alter
            corrected = joint.new_zeros((len(y), PITCHES))
            corrected.scatter_add_(1, spellings.flatten(1).clamp(0, PITCHES - 1), joint.flatten(1))
        else:
            corrected = self.unconstrained(features).softmax(dim=-1)
        original = F.one_hot(data["original"].clamp(0, PITCHES - 1), PITCHES).to(corrected.dtype)
        probability = (1 - change_gate[:, None]) * original + change_gate[:, None] * corrected
        if self.proposals:
            probability = torch.where(data["kept"][:, None], probability, corrected)
            kind = self.proposal_head(torch.cat((features, extras), 1))
            return probability, corrected, change_gate, self.rhythm_distribution(features, data), kind
        if return_rhythm:
            if self.rhythm_context:
                features = self.read_rhythm(data, features, group, groups)
            rhythm = self.rhythm_distribution(features, data)
            if self.joint_event:
                return (probability, corrected, change_gate, rhythm,
                        self.joint_event_log_probs(features, probability, rhythm[0]))
            return probability, corrected, change_gate, rhythm
        return (probability, corrected, change_gate) if return_components else probability

    def joint_event_log_probs(self, features, pitch_probability, duration_probability):
        context = self.joint_context(features)
        compatibility = torch.einsum("pr,dr,nr->npd", self.pitch_embedding,
                                      self.duration_embedding, context)
        logits = (pitch_probability.clamp_min(1e-8).log()[:, :, None]
                  + duration_probability.clamp_min(1e-8).log()[:, None, :]
                  + compatibility)
        return logits.flatten(1).log_softmax(1)

    def read_rhythm(self, data, features, group, groups):
        pixels = data["rhythm_pixels"][:, None].float() / 255
        if self.rhythm_context == "local":
            pixels = pixels * self.rhythm_local_mask
        visual = self.rhythm_visual(pixels)
        scale = visual.new_tensor([visual.shape[-1] - 1, visual.shape[-2] - 1])
        samples = (2 * self.rhythm_xy / scale - 1)[None, :, None].expand(len(visual), -1, -1, -1)
        context = F.grid_sample(visual, samples, align_corners=True).flatten(1)
        context = self.rhythm_fuse(torch.cat((features, context), 1))
        x, y = data["xy"].unbind(1)
        return self.rhythm_attention(context, torch.stack((group, y, x), 1), groups)

    def duration_index(self, rows):
        typ, dots, ratio, grace = rows.unbind(1)
        return self.duration_ids[((typ * 4 + dots) * len(RATIOS) + ratio) * 2 + grace]

    def rhythm_distribution(self, features, data):
        original = data["duration_original"]
        attributes = [F.one_hot(column, size).to(features.dtype)
                      for column, size in zip(original.unbind(1), DURATION_SIZES, strict=True)]
        context = torch.cat((features, *attributes), dim=1)
        logits = self.duration_head(context).split(DURATION_SIZES, 1)
        proposal, row_prob = compose_duration(logits, self.duration_rows, self.duration_ids)
        gate = self.duration_gate(context).sigmoid()
        old = F.one_hot(self.duration_index(original), len(DURATIONS)).to(proposal.dtype)
        probability = (1 - gate) * old + gate * proposal
        return probability, proposal, row_prob, gate[:, 0], logits


def compose_duration(logits, rows, ids):
    row_prob = logits[0].new_ones((len(logits[0]), len(rows)))
    for column, values in enumerate(logits):
        row_prob = row_prob * values.softmax(1)[:, rows[:, column]]
    proposal = row_prob.new_zeros((len(row_prob), len(DURATIONS)))
    proposal.scatter_add_(1, ids.expand_as(row_prob), row_prob)
    return proposal, row_prob


def choose_pitch(probability, original, threshold):
    confidence, pitch = probability.max(dim=1)
    valid = (original >= 0) & (original < PITCHES) & (confidence >= threshold)
    return torch.where(valid, pitch, original)


def duration_candidate(rhythm, old, strategy):
    mixture, proposal, _, gate, _ = rhythm
    if strategy == "proposal":
        confidence, duration = proposal.max(1)
        confidence = confidence * gate * (1 - proposal.gather(1, old[:, None])[:, 0])
        return confidence, duration
    return mixture.max(1)


def native_event_pitch_posterior(data):
    evidence = data.get("event_pitch")
    if evidence is None:
        return data["confidence"].new_zeros((len(data["confidence"]), PITCHES))
    evidence = evidence.float()
    y = data["xy"][:, 1]
    steps = (MID + 2 * SPACE) // 4 - y
    diatonic = steps[:, None] + y.new_tensor(H1_BASES[:evidence.shape[1]])
    natural = (diatonic // 7 + 1) * 12 + y.new_tensor(NATURAL)[diatonic % 7]
    spellings = natural[:, :, None] + y.new_tensor((-2, -1, 0, 1, 2))
    posterior = evidence.new_zeros((len(evidence), PITCHES))
    posterior.scatter_add_(1, spellings.flatten(1).clamp(0, PITCHES - 1), evidence.flatten(1))
    return posterior / posterior.sum(1, keepdim=True).clamp_min(1e-8)


def joint_event_gate_features(data, joint_margin, pitch_margin, duration_margin,
                              joint_pitch, joint_duration, pitch_candidate, duration_candidate,
                              old_duration, native_posterior):
    native_confidence, native_prediction = native_posterior.max(1)
    joint_agreement = (native_prediction == joint_pitch).float()
    pitch_agreement = (native_prediction == pitch_candidate).float()
    clef_confidence = data["clef"].float().softmax(1).amax(1)
    pitch_changed_joint = (joint_pitch != data["original"]).float()
    duration_changed_joint = (joint_duration != old_duration).float()
    duration_changed_pitch = torch.zeros_like(pitch_changed_joint)
    features = torch.stack((
        data["confidence"].float(), joint_margin, pitch_margin, duration_margin,
        native_confidence, joint_agreement, pitch_agreement, clef_confidence,
        data["key"].float() / 7, data["xy"][:, 1].float() / 16 - 1,
        data["hand"].float(), (data["original"] >= 0).float(),
        pitch_changed_joint, duration_changed_joint, duration_changed_pitch,
        (pitch_candidate != data["original"]).float(),
        (duration_candidate != old_duration).float(),
    ), dim=1)
    return features


def joint_candidates(model, joint_log_probs, rhythm, data, threshold):
    """Decode pitch and duration marginals from the joint event posterior."""
    candidate_score, prediction = joint_log_probs.max(1)
    duration_count = len(DURATIONS)
    joint_pitch = prediction // duration_count
    joint_duration = prediction % duration_count
    old_pitch = data["original"]
    old_duration = model.duration_index(data["duration_original"])
    old_index = old_pitch.clamp_min(0) * duration_count + old_duration
    old_score = joint_log_probs.gather(1, old_index[:, None])[:, 0]
    joint_margin = candidate_score - old_score
    joint_probability = joint_log_probs.exp().reshape(len(old_pitch), PITCHES, duration_count)
    pitch_probability = joint_probability.sum(2)
    duration_probability = joint_probability.sum(1)
    pitch_confidence, pitch_candidate = pitch_probability.max(1)
    duration_confidence, duration_candidate = duration_probability.max(1)
    old_pitch_probability = pitch_probability.gather(1, old_pitch.clamp(0, PITCHES - 1)[:, None])[:, 0]
    old_duration_probability = duration_probability.gather(1, old_duration[:, None])[:, 0]
    pitch_margin = pitch_confidence.clamp_min(1e-8).log() - old_pitch_probability.clamp_min(1e-8).log()
    duration_margin = (duration_confidence.clamp_min(1e-8).log()
                       - old_duration_probability.clamp_min(1e-8).log())
    domain = "hand" if data["hand"].float().mean() >= .5 else "print"
    joint_cutoff = threshold["joint"][domain]
    pitch_cutoff = threshold.get("pitch", {}).get(domain, 1e6)
    duration_cutoff = threshold.get("duration", {}).get(domain, 1e6)
    confidence_slope = 0.
    native_support_slope = 0.
    selector = None
    if isinstance(joint_cutoff, dict):
        pitch_cutoff = joint_cutoff.get("pitch", pitch_cutoff)
        duration_cutoff = joint_cutoff.get("duration", duration_cutoff)
        confidence_slope = joint_cutoff.get("confidence_slope", 0.)
        native_support_slope = joint_cutoff.get("native_support_slope", 0.)
        selector = joint_cutoff.get("selector")
        joint_cutoff = joint_cutoff.get("joint", 1e6)
    confidence_adjustment = confidence_slope * (.5 - data["confidence"].float())
    joint_support_adjustment = torch.zeros_like(joint_margin)
    pitch_support_adjustment = torch.zeros_like(pitch_margin)
    if native_support_slope and "event_pitch" in data:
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
        joint_agreement = (native_prediction == joint_pitch).float()
        pitch_agreement = (native_prediction == pitch_candidate).float()
        joint_support_adjustment = native_support_slope * native_confidence * (1 - 2 * joint_agreement)
        pitch_support_adjustment = native_support_slope * native_confidence * (1 - 2 * pitch_agreement)
    joint_update = (joint_margin >= joint_cutoff + confidence_adjustment +
                    joint_support_adjustment) & (old_pitch >= 0)
    pitch_update = ((pitch_margin >= pitch_cutoff + confidence_adjustment +
                     pitch_support_adjustment) & (old_pitch >= 0)
                    & ~joint_update)
    duration_update = ((duration_margin >= duration_cutoff + confidence_adjustment) & ~joint_update)
    if selector is not None:
        native_posterior = native_event_pitch_posterior(data)
        features = joint_event_gate_features(
            data, joint_margin, pitch_margin, duration_margin, joint_pitch, joint_duration,
            pitch_candidate, duration_candidate, old_duration, native_posterior)
        mean = features.new_tensor(selector["mean"])
        scale = features.new_tensor(selector["scale"]).clamp_min(1e-6)
        weights = features.new_tensor(selector["weights"])
        logits = ((features - mean) / scale @ weights) + float(selector["bias"])
        accept = logits.sigmoid() >= float(selector["cutoff"])
        joint_update &= accept
        pitch_update &= accept
        duration_update &= accept
    pitch = torch.where(joint_update, joint_pitch,
                        torch.where(pitch_update, pitch_candidate, old_pitch))
    duration = torch.where(joint_update, joint_duration,
                           torch.where(duration_update, duration_candidate, old_duration))
    eligible = model.duration_ids[None] == duration[:, None]
    rows = model.duration_rows[rhythm[2].masked_fill(~eligible, -1).argmax(1)]
    duration_rows = torch.where((joint_update | duration_update)[:, None], rows,
                                data["duration_original"])
    return pitch.cpu().numpy(), duration_rows.cpu().numpy()


def predict_corrections(model, data, threshold, hand=False):
    group = data["original"].new_zeros(len(data["original"]))
    if model.rhythm:
        output = model(data, group, 1, return_rhythm=True)
        probability, _, _, rhythm = output[:4]
        if model.joint_event:
            return joint_candidates(model, output[4], rhythm, data, threshold)
    else:
        probability = model(data, group, 1)
    pitch_threshold = threshold["pitch"] if model.rhythm_context else threshold
    pitch = choose_pitch(probability, data["original"], pitch_threshold).cpu().numpy()
    if not model.rhythm:
        return pitch, None
    old = model.duration_index(data["duration_original"])
    strategy = threshold.get("strategy", "mixture") if model.rhythm_context else "mixture"
    confidence, duration = duration_candidate(rhythm, old, strategy)
    duration_threshold = threshold["duration"]["hand" if hand else "print"] if model.rhythm_context else threshold
    use = (confidence >= duration_threshold) & (duration != old)
    eligible = model.duration_ids[None] == duration[:, None]
    row = model.duration_rows[rhythm[2].masked_fill(~eligible, -1).argmax(1)]
    return pitch, torch.where(use[:, None], row, data["duration_original"]).cpu().numpy()


def proposal_outputs(model, data, groups, count, pitch_threshold):
    probability, _, _, rhythm, kind = model(data, groups, count)
    pitch_confidence, pitch = probability.max(1)
    kept = data["kept"]
    old = data["original"]
    pitch = torch.where(kept & ((old < 0) | (old >= PITCHES) | (pitch_confidence < pitch_threshold)), old, pitch)
    kind_confidence, kind = kind.softmax(1)[:, 1:].max(1)
    rest = ~kept & (kind == 1)
    pitch = pitch.masked_fill(rest, -1)
    _, proposal, row_probability, _, _ = rhythm
    duration_confidence, duration = proposal.max(1)
    eligible = model.duration_ids[None] == duration[:, None]
    row = model.duration_rows[row_probability.masked_fill(~eligible, -1).argmax(1)]
    row = torch.where(kept[:, None], data["duration_original"], row)
    score = kind_confidence * duration_confidence * torch.where(rest, 1., pitch_confidence)
    return pitch, row, score


def admit_proposals(xy, kept, scores, threshold):
    """Greedily suppress alternate peaks at the same staff position."""
    admitted = kept.copy()
    for index in np.argsort(-scores, kind="stable"):
        if not kept[index] and scores[index] >= threshold:
            dx, dy = np.abs(xy[admitted] - xy[index]).T
            if not ((dx <= 1) & (dy == 0)).any():
                admitted[index] = True
    return admitted


def apply_pitch(event, pitch):
    pitch = int(pitch)
    if pitch < 0 or midi(event["pitch"]) == pitch:
        return
    old_note = event["pitch"][0]
    step, alter = min(((index, pitch % 12 - value) for index, value in enumerate(NATURAL)),
                      key=lambda entry: (abs(entry[1]), LETTERS[entry[0]] != old_note))
    event["pitch"] = f"{LETTERS[step]}{alter}@{pitch // 12 - 1}"
    event["attributes"][4] = alter + 2


def apply_duration(event, duration):
    if duration is None:
        return
    for column, value in zip((1, 2, 3, 6), duration, strict=True):
        event["attributes"][column] = int(value)
    event["duration"] = str(event_duration(duration))


def refine_staff(model, staff, hand, threshold, tuplet_decoder=None, pitch_fusion=None, duration_fusion=None,
                 clef_decoder=None, accidental_decoder=None, stem_decoder=None, native_pitch=None,
                 key_correction=None, *, triplet_correction=None, record_pitch_support=False):
    events = staff["events"]
    inputs = staff_inputs(staff, hand, model.rhythm, model.proposals)
    if model.rhythm_context:
        inputs["rhythm_pixels"] = staff["rhythm_pixels"]
    data = {key: torch.as_tensor(value, device="cuda") for key, value in inputs.items()}
    if model.proposals:
        group = data["original"].new_zeros(len(events))
        pitch, duration, score = (value.cpu().numpy() for value in
                                  proposal_outputs(model, data, group, 1, threshold["pitch"]))
        weak_threshold = threshold["weak"]
        if isinstance(weak_threshold, dict):
            weak_threshold = weak_threshold["hand" if hand else "print"]
        admitted = admit_proposals(inputs["xy"], inputs["kept"], score, weak_threshold)
    else:
        if pitch_fusion is not None and "event_pitch" in staff and not model.joint_event:
            pitch, duration = pitch_fusion.predict(model, staff, data, threshold, clef_decoder), None
        else:
            pitch, duration = predict_corrections(model, data, threshold, hand)
        admitted = np.ones(len(events), dtype=bool)
    selected_indices = np.flatnonzero(admitted)
    refined = []
    for index in selected_indices:
        original = events[index]
        event = dict(original, attributes=original["attributes"].copy())
        if model.proposals and not inputs["kept"][index]:
            event["attributes"][0] = int(pitch[index] < 0)
            event["kept"] = True
            if pitch[index] < 0:
                event["pitch"] = "R"
        apply_pitch(event, pitch[index])
        apply_duration(event, None if duration is None else duration[index])
        refined.append(event)
    if not refined:
        return refined
    downstream_staff = staff
    if model.proposals:
        # Downstream decoders build per-event tensors from the staff context and
        # write their predictions back to `refined` by index. Keep both arrays
        # aligned after weak candidates have been admitted or suppressed.
        downstream_staff = dict(staff)
        downstream_staff["events"] = [events[index] for index in selected_indices]
        for name in ("hidden", "pixels", "event_logits", "event_pitch", "rhythm_pixels"):
            value = staff.get(name)
            if value is not None:
                downstream_staff[name] = value[selected_indices]
    duration_before_tuplets = (duration_fusion is not None and
                               getattr(duration_fusion, "apply_before_tuplets", False))
    if duration_before_tuplets and "event_logits" in staff:
        duration_fusion.apply(downstream_staff, refined)
    if tuplet_decoder is not None and not hand:
        tuplet_decoder.apply(downstream_staff, refined)
    if triplet_correction is not None and not hand:
        triplet_correction.apply(downstream_staff, refined)
    if (duration_fusion is not None and "event_logits" in staff and
            not duration_before_tuplets):
        duration_fusion.apply(downstream_staff, refined)
    if accidental_decoder is not None and not hand:
        accidental_decoder.apply(downstream_staff, refined, clef_decoder)
    if native_pitch is not None and not hand:
        if record_pitch_support:
            for event in refined:
                event["pitch_base"] = midi(event["pitch"])
        native_pitch.apply(downstream_staff, refined, clef_decoder, record_support=record_pitch_support)
    if key_correction is not None and not hand:
        key_correction.apply(downstream_staff, refined, clef_decoder)
    if stem_decoder is not None and not hand:
        stem_decoder.apply(downstream_staff, refined)
    return refined


class B1TupletDecoder:
    def __init__(self, checkpoint, ratio_checkpoint=None, group_checkpoint=None, *, expert_checkpoint=None,
                 native_span_checkpoint=None):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.mark_model = "use_marks" in state
        self.model = (TupletMarkHead(state["use_marks"]) if self.mark_model else TupletHead()).cuda().eval()
        self.model.load_state_dict(state["weights"])
        self.structured = self.mark_model or state["structured"]
        self.threshold = state["threshold"] if self.mark_model else state["validation"]["threshold"]
        self.step = state["step"]
        self.ratio = None
        self.group_ratio = None
        self.native_spans = None
        if ratio_checkpoint is not None:
            saved = torch.load(ratio_checkpoint, map_location="cpu", weights_only=True)
            if not state.get("use_marks") or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != saved["marks_sha256"]:
                raise ValueError("Triplet ratio fusion requires its original numeral checkpoint")
            self.ratio = TupletRatioFusion().cuda().eval()
            self.ratio.load_state_dict(saved["weights"])
            self.ratio_thresholds = saved["thresholds"]
            self.ratio_step = saved["step"]
        if group_checkpoint is not None:
            group = torch.load(group_checkpoint, map_location="cpu", weights_only=True)
            if (ratio_checkpoint is None or hashlib.sha256(ratio_checkpoint.read_bytes()).hexdigest() != group["ratio_sha256"]
                    or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != group["marks_sha256"]):
                raise ValueError("Triplet span calibration requires its source ratio and numeral checkpoints")
            if group.get("expert_sha256") is not None and (expert_checkpoint is None or
                    hashlib.sha256(expert_checkpoint.read_bytes()).hexdigest() != group["expert_sha256"]):
                raise ValueError("Triplet span calibration requires the event expert used during training")
            self.group_ratio = TupletGroupFusion().cuda().eval()
            self.group_ratio.load_state_dict(group["weights"])
            self.group_thresholds = group["thresholds"]
            self.group_step = group["step"]
        if native_span_checkpoint is not None:
            native = torch.load(native_span_checkpoint, map_location="cpu", weights_only=True)
            paths = dict(marks=checkpoint, ratio=ratio_checkpoint, group_ratio=group_checkpoint,
                         expert=expert_checkpoint)
            if any(path is None or hashlib.sha256(path.read_bytes()).hexdigest() != native["parent_sha256"][name]
                   for name, path in paths.items()):
                raise ValueError("Native triplet spans require the checkpoints used during training")
            self.native_spans = TupletMarkHead().cuda().eval()
            self.native_spans.load_state_dict(native["weights"])
            self.native_threshold = native["threshold"]
            self.native_step = native["step"]
            self.allow_parallel_spans = native.get("allow_parallel", False)
            self.span_evidence_weight = native.get("ratio_evidence_weight", 0.)

    def apply(self, staff, events):
        inputs = staff_inputs(staff, hand=False, rhythm=True)
        inputs["rhythm_pixels"] = staff["rhythm_pixels"]
        if self.mark_model:
            inputs["staff_pixels"] = staff["staff_pixels"]
        if self.group_ratio is not None:
            inputs["event_logits"] = staff["event_logits"]
        data = {key: torch.as_tensor(value, device="cuda") for key, value in inputs.items()}
        corrected = self.corrected_durations(data)
        changed = (corrected != data["duration_original"]).any(1)
        for index, row in zip(torch.where(changed)[0].tolist(), corrected[changed].cpu().numpy(), strict=True):
            row = row.copy()
            row[0] = events[index]["attributes"][1]
            row[1] = events[index]["attributes"][2]
            row[3] = events[index]["attributes"][6]
            apply_duration(events[index], row)

    @torch.inference_mode()
    def corrected_durations(self, data):
        output = self.model(data)
        if self.mark_model:
            output, marks = output
        selected = select_members(output, data["xy"], self.threshold, self.structured)
        corrected = data["duration_original"].clone()
        additions = torch.as_tensor(selected, device=corrected.device) & (corrected[:, 2] == 0) & (corrected[:, 3] == 0)
        corrected[additions, 2] = TRIPLET
        if self.ratio is not None:
            features, current, eligible = ratio_features(output, marks, data, selected)
            add, remove = ratio_changes(self.ratio(features).sigmoid(), current, eligible, self.ratio_thresholds)
            corrected[add, 2] = TRIPLET
            corrected[remove, 2] = 0
        if self.group_ratio is not None:
            features, masks, current, eligible = group_ratio_features(output, marks, data, corrected)
            probability = group_event_probability(self.group_ratio(features), masks)
            add, remove = ratio_changes(probability, current, eligible & masks.any(0), self.group_thresholds)
            corrected[add, 2] = TRIPLET
            corrected[remove, 2] = 0
        if self.native_spans is not None:
            output, _ = self.native_spans(data)
            if self.span_evidence_weight:
                output = with_ratio_evidence(output, data["event_logits"], self.span_evidence_weight)
            members = select_members(output, data["xy"], self.native_threshold, True,
                                     allow_parallel=self.allow_parallel_spans)
            additions = torch.as_tensor(members, device=corrected.device) & (corrected[:, 2:] == 0).all(1)
            corrected[additions, 2] = TRIPLET
        return corrected


def pitch_posteriors(model, staff, data):
    x, y = data["xy"].unbind(1)
    refined = model(data, torch.zeros_like(x), 1)
    steps = (MID + 2 * SPACE) // 4 - y
    diatonic = steps[:, None] + y.new_tensor(H1_BASES[:staff["event_pitch"].shape[1]])
    natural = (diatonic // 7 + 1) * 12 + y.new_tensor(NATURAL)[diatonic % 7]
    spellings = natural[:, :, None] + y.new_tensor((-2, -1, 0, 1, 2))
    expert = refined.new_zeros(refined.shape)
    values = torch.as_tensor(staff["event_pitch"], device=refined.device).flatten(1)
    expert.scatter_add_(1, spellings.flatten(1).clamp(0, PITCHES - 1), values)
    return refined, expert


class PitchFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(11, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, features, refined, expert):
        weight = self.gate(features).sigmoid()
        return refined * (1 - weight) + expert * weight


def fusion_features(data, refined, expert):
    first = refined.topk(2, dim=1)
    second = expert.topk(2, dim=1)
    original = data["original"].clamp(0, PITCHES - 1)[:, None]
    return torch.cat((first.values, second.values,
                      (first.indices[:, :1] == second.indices[:, :1]).float(),
                      refined.gather(1, original), expert.gather(1, original),
                      data["confidence"][:, None], (data["xy"][:, 1:2] - MID // 4) / 8,
                      data["clef"].float().softmax(1).amax(1, keepdim=True),
                      data["key"][:, None] / 7), 1)


class B1PitchFusion:
    def __init__(self, checkpoint=None):
        self.head = None
        self.threshold = .0
        if checkpoint is not None:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.head = PitchFusion().cuda().eval()
            self.head.load_state_dict(state["weights"])
            self.threshold = state["threshold"]

    def predict(self, model, staff, data, fallback_threshold, clef_decoder=None):
        refined, expert = pitch_posteriors(model, staff, data)
        if self.head is not None:
            expert = self.head(fusion_features(data, refined, expert), refined, expert)
        if clef_decoder is not None:
            from staff_query_clef_glyphs import clef_pitch_posterior
            clefs = clef_decoder.active_clefs(staff)
            change = (clefs != int(staff["clef"].argmax())) & (clefs < staff["event_pitch"].shape[1])
            if change.any():
                corrected = clef_pitch_posterior(clefs, staff, data)
                mask = torch.as_tensor(change, device=expert.device)
                expert = torch.where(mask[:, None], corrected, expert)
        confidence, pitch = expert.max(1)
        fallback = choose_pitch(refined, data["original"], fallback_threshold)
        selected = (data["original"] >= 0) & (confidence >= self.threshold)
        return torch.where(selected, pitch, fallback).cpu().numpy()


class DurationFusion(nn.Module):
    def __init__(self, wide=True):
        super().__init__()
        self.wide = wide
        self.visual = nn.Sequential(nn.Conv2d(1, 16, 7, stride=4, padding=3), nn.SiLU(),
                                    nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(),
                                    nn.AdaptiveAvgPool2d((6, 3)), nn.Flatten())
        self.project = nn.Sequential(nn.Linear(16 * 18 + 80 + sum(DURATION_SIZES) + 3, 80),
                                     nn.LayerNorm(80), nn.SiLU())
        self.attention = SparseEventInteraction()
        self.residual = nn.Linear(80, sum(DURATION_SIZES))
        self.gate = nn.Linear(80, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.register_buffer("rows", torch.tensor(DURATION_ROWS))
        self.register_buffer("ids", torch.tensor([DURATION_IDS[event_duration(row)] for row in DURATION_ROWS]))
        rows, columns = torch.arange(73)-36, torch.arange(49)-24
        self.register_buffer("local_mask", (rows[:, None].abs() <= 12) & (columns[None, :].abs() <= 16))

    def indices(self, rows):
        typ, dots, ratio, grace = rows.unbind(1)
        return self.ids[((typ * 4 + dots) * len(RATIOS) + ratio) * 2 + grace]

    def forward(self, data, groups, count, *, keep_ratio=False):
        heads = dict(zip(DIM, data["event_logits"].float().split(tuple(DIM.values()), 1), strict=True))
        prior = [heads[head].log_softmax(1) for head in ("typ", "dots", "ratio", "grace")]
        pixels = data["rhythm_pixels"][:, None].float() / 255
        if not self.wide:
            pixels = pixels * self.local_mask
        x, y = data["xy"].unbind(1)
        extras = torch.stack((data["confidence"], y / 16 - 1, (data["original"] < 0).float()), 1)
        hidden = self.project(torch.cat((self.visual(pixels), data["hidden"].float(), *prior, extras), 1))
        hidden = self.attention(hidden, torch.stack((groups, y, x), 1), count)
        delta = self.residual(hidden).split(DURATION_SIZES, 1)
        logits = [original + change for original, change in zip(prior, delta, strict=True)]
        if keep_ratio:
            for column in (2, 3):
                known = F.one_hot(data["duration_original"][:, column], DURATION_SIZES[column]).bool()
                logits[column] = logits[column].masked_fill(~known, -torch.inf)
        proposal, rows = compose_duration(logits, self.rows, self.ids)
        gate = self.gate(hidden).sigmoid()
        old = F.one_hot(self.indices(data["duration_original"]), len(DURATIONS)).float()
        mixture = (1 - gate)*old + gate*proposal
        return mixture, proposal, rows, gate[:, 0], logits


class B1DurationFusion:
    def __init__(self, checkpoint, *, use_refined=False, expert_checkpoint=None, span_checkpoint=None):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (expert_checkpoint is not None and state.get("expert_sha256") is not None and
                hashlib.sha256(expert_checkpoint.read_bytes()).hexdigest() != state["expert_sha256"]):
            raise ValueError("Duration correction requires the event expert used during training")
        if "spans_sha256" in state:
            paths = {"expert_sha256": expert_checkpoint, "spans_sha256": span_checkpoint}
            if not use_refined or any(
                    path is None or hashlib.sha256(path.read_bytes()).hexdigest() != state[name]
                    for name, path in paths.items()):
                raise ValueError("Replayed duration correction requires its event expert and triplet decoder")
        self.model = DurationFusion(wide=state["wide"]).cuda().eval()
        self.model.load_state_dict(state["weights"])
        self.threshold = state["threshold"]
        self.keep_ratio = state.get("keep_ratio", False)
        self.use_refined = use_refined

    def apply(self, staff, events):
        source = dict(staff, events=events) if self.use_refined else staff
        inputs = staff_inputs(source, hand=False, rhythm=True)
        inputs.update(event_logits=staff["event_logits"], rhythm_pixels=staff["rhythm_pixels"])
        data = {key: torch.as_tensor(value, device="cuda") for key, value in inputs.items()}
        old = self.model.indices(data["duration_original"])
        rhythm = self.model(data, torch.zeros_like(old), 1, keep_ratio=self.keep_ratio)
        confidence, duration = duration_candidate(rhythm, old, "proposal")
        use = (confidence >= self.threshold) & (duration != old)
        valid = self.model.ids[None] == duration[use, None]
        output = self.model.rows[rhythm[2][use].masked_fill(~valid, -1).argmax(1)].cpu().numpy()
        for index, row in zip(np.flatnonzero(use.cpu().numpy()), output, strict=True):
            apply_duration(events[index], row)


class B1RefinedReader:
    def __init__(self, checkpoint=None, tuplet_checkpoint=None, print_checkpoint=None, pitch_fusion=None,
                 duration_fusion=None, clef_decoder=None, accidental_decoder=None, stem_decoder=None,
                 *, ratio_checkpoint=None, group_checkpoint=None, native_pitch=None, key_correction=None,
                 native_span_checkpoint=None, triplet_correction=None):
        reader = RepairedReader(print_checkpoint=print_checkpoint) if print_checkpoint is not None else None
        self.base = B1Reader(reader=reader)
        self.path = checkpoint or REFINER_DIR / "aligned_full/best.pt"
        saved = torch.load(self.path, map_location="cpu", weights_only=True)
        self.model = B1EventRefiner(**saved["options"]).cuda().eval()
        self.model.load_state_dict(saved["model"])
        self.threshold = saved["threshold"]
        self.tuplets = (None if tuplet_checkpoint is None else
                        B1TupletDecoder(tuplet_checkpoint, ratio_checkpoint, group_checkpoint,
                                        expert_checkpoint=print_checkpoint,
                                        native_span_checkpoint=native_span_checkpoint))
        self.pitch_fusion = pitch_fusion
        self.duration_fusion = duration_fusion
        self.clef_decoder = clef_decoder
        self.accidental_decoder = accidental_decoder
        self.stem_decoder = stem_decoder
        self.native_pitch = native_pitch
        self.key_correction = key_correction
        self.triplet_correction = triplet_correction

    @torch.inference_mode()
    def predict(self, path, *, record_pitch_support=False):
        _, context, hand = self.base.predict(path, return_context=True, include_weak=self.model.proposals,
                                             rhythm_context=bool(self.model.rhythm_context or self.tuplets or
                                                                 self.duration_fusion or self.clef_decoder or
                                                                 self.stem_decoder or self.triplet_correction),
                                             capture_event_pitch=bool(self.model.event_pitch or self.pitch_fusion or self.duration_fusion or
                                                                      self.stem_decoder or self.triplet_correction or
                                                                      (self.tuplets and self.tuplets.group_ratio)))
        return [event for staff in context
                for event in refine_staff(self.model, staff, hand, self.threshold, self.tuplets, self.pitch_fusion,
                                          self.duration_fusion, self.clef_decoder, self.accidental_decoder,
                                          self.stem_decoder, self.native_pitch, self.key_correction,
                                          triplet_correction=self.triplet_correction,
                                          record_pitch_support=record_pitch_support)]
