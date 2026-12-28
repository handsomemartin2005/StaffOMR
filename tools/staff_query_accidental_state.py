"""Use visually read accidentals as updates to a measure-local pitch state."""
import hashlib

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from staff_query_b1 import H1_BASES
from staff_query_data import LETTERS, MID, SPACE
from staff_query_model import SparseEventInteraction


def barlines(strip):
    ink = cv2.dilate(strip, np.ones((1, 3), np.uint8))
    stroke = (ink[MID-2*SPACE:MID+2*SPACE+1] > 65).mean(0)
    peaks = np.flatnonzero(stroke >= .94)
    if not len(peaks):
        return peaks
    runs = np.split(peaks, np.flatnonzero(np.diff(peaks) > 2)+1)
    return np.asarray([int(np.median(run)) for run in runs])


class AccidentalStateHead(nn.Module):
    def __init__(self, event_attention=False, attention_residual=False, global_event_attention=False):
        super().__init__()
        self.event_attention = event_attention
        self.attention_residual = attention_residual
        self.global_event_attention = global_event_attention
        if global_event_attention and not event_attention:
            raise ValueError("Global event context requires event attention")
        self.visual = nn.Sequential(nn.Conv2d(1, 20, 5, stride=2, padding=2), nn.SiLU(),
                                    nn.Conv2d(20, 24, 3, stride=2, padding=1), nn.SiLU(),
                                    nn.Conv2d(24, 32, 3, padding=1), nn.SiLU(),
                                    nn.AdaptiveAvgPool2d((5, 5)), nn.Flatten())
        self.local = nn.Sequential(nn.Linear(800 + 80, 64), nn.SiLU(), nn.Dropout(.1), nn.Linear(64, 6))
        if event_attention:
            self.event_projection = nn.Sequential(nn.Linear(800 + 80, 80), nn.LayerNorm(80), nn.SiLU())
            self.event_interaction = SparseEventInteraction()
            if attention_residual:
                self.event_residual = nn.Linear(80, 6)
                nn.init.zeros_(self.event_residual.weight)
                nn.init.zeros_(self.event_residual.bias)
            else:
                self.event_local = nn.Sequential(nn.Linear(80, 64), nn.SiLU(),
                                                 nn.Dropout(.1), nn.Linear(64, 6))
        self.register_buffer("bases", torch.tensor(H1_BASES))
        self.register_buffer("natural", torch.tensor((0, 2, 4, 5, 7, 9, 11)))
        keys = torch.zeros((15, 7), dtype=torch.long)
        for i, letter in enumerate("FCGDAEB", 1):
            keys[7+i:, LETTERS.index(letter)] = 1
        for i, letter in enumerate("BEADGCF", 1):
            keys[:8-i, LETTERS.index(letter)] = -1
        self.register_buffer("key_alter", keys)

    def logits(self, data):
        # Read the region at and to the left of the notehead. Inputs use two pixels per staff unit.
        image = data["pixels"][:, None, :, :36].float()/255
        encoding = torch.cat((self.visual(image), data["hidden"].float()), 1)
        if not self.event_attention:
            return self.local(encoding)
        if not len(encoding):
            return encoding.new_empty((0, 6))
        features = self.event_projection(encoding)
        if self.global_event_attention:
            group = torch.zeros_like(data["xy"][:, 0])
        else:
            measure_group = data["measure"] * (data["segment"].max() + 1) + data["segment"]
            _, group = torch.unique(measure_group, sorted=True, return_inverse=True)
        indices = torch.stack((group, data["xy"][:, 1], data["xy"][:, 0]), dim=1)
        features = self.event_interaction(features, indices, int(group.max()) + 1)
        if self.attention_residual:
            return self.local(encoding) + self.event_residual(features)
        return self.event_local(features)

    def natural_pitch(self, data):
        degree = self.bases[data["active_clef"]] + (MID+2*SPACE)//4 - data["xy"][:, 1]
        return degree, (degree//7 + 1)*12 + self.natural[degree % 7]

    def propagate(self, logits, data, memory=True):
        probability = logits.softmax(1)
        x = data["xy"][:, 0]
        degree, natural = self.natural_pitch(data)
        key = self.key_alter[data["key"]+7, degree % 7]
        signature = F.one_hot(key+2, 5).float()
        base = probability[:, :1]*signature + probability[:, 1:]
        written_support = probability[:, 1:].sum(1)
        if not memory:
            return base, natural, written_support
        is_note = (data["baseline"] >= 0)
        same = ((degree[:, None] == degree[None]) & (data["measure"][:, None] == data["measure"][None])
                & (data["segment"][:, None] == data["segment"][None]))
        previous = (x[:, None] > x[None]) & same & is_note[None]
        none = probability[:, 0].clamp_min(1e-8)
        log_survival = previous.float() @ none.log()
        survive_to = log_survival[None] + none.log()[None]
        weights = (log_survival[:, None] - survive_to).clamp_max(0).exp() * previous
        carried = weights @ probability[:, 1:]
        after_previous = log_survival.exp()[:, None]*signature + carried
        inherited_support = carried.sum(1).clamp(0, 1)
        support = (written_support + none*inherited_support).clamp(0, 1)
        return probability[:, :1]*after_previous + probability[:, 1:], natural, support


def measure_index(x, bars):
    return np.searchsorted(np.sort(bars), x*4-2).astype(np.int64)


def clef_segments(x, active):
    order = np.argsort(x, kind="stable")
    segments = np.empty(len(x), dtype=np.int64)
    changes = np.r_[False, active[order][1:] != active[order][:-1]]
    segments[order] = changes.cumsum()
    return segments


def propose_pitch(model, data, memory):
    logits = model.logits(data)
    distribution, natural, evidence = model.propagate(logits, data, memory)
    confidence, alteration = distribution.max(1)
    pitch = natural + alteration-2
    old = data["baseline"]
    eligible = (old >= 0) & ((old-natural).abs() <= 2)
    score = (confidence*evidence).masked_fill(~eligible | (pitch == old), 0)
    return score, pitch


class B1AccidentalState:
    def __init__(self, checkpoint, residual_checkpoint=None, *, expert_sha256=None):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        saved_expert = state.get("expert_sha256")
        if expert_sha256 is not None and saved_expert is not None and saved_expert != expert_sha256:
            raise ValueError("Accidental-state checkpoint was trained with a different event expert")
        self.model = AccidentalStateHead(**state.get("options", {})).cuda().eval()
        self.model.load_state_dict(state["weights"])
        self.threshold = state["threshold"]
        self.memory = state["memory"]
        self.parent_sha256 = state.get("parent_sha256")
        self.expert_sha256 = saved_expert
        self.residual = (None if residual_checkpoint is None else
                         B1AccidentalState(residual_checkpoint, expert_sha256=expert_sha256))
        if self.residual is not None and self.residual.parent_sha256 != self.checkpoint_sha256:
            raise ValueError("Native accidental checkpoint was calibrated against a different parent model")

    def apply(self, staff, events, clef_decoder):
        from staff_query_b1_refiner import midi, staff_inputs

        inputs = staff_inputs(staff, hand=False)
        active = clef_decoder.active_clefs(staff)
        inputs.update(active_clef=active, baseline=np.asarray([midi(event["pitch"]) for event in events]),
                      measure=measure_index(inputs["xy"][:, 0], barlines(staff["staff_pixels"])),
                      segment=clef_segments(inputs["xy"][:, 0], active))
        data = {k: torch.as_tensor(v, device="cuda") for k, v in inputs.items()}
        score, pitch = propose_pitch(self.model, data, self.memory)
        degree, natural = self.model.natural_pitch(data)
        selected = torch.where(score >= self.threshold)[0].cpu().numpy()
        alterations = (pitch-natural).cpu().numpy()
        degree = degree.cpu().numpy()
        for index in selected:
            event = events[index]
            value = int(degree[index])
            alter = int(alterations[index])
            event["pitch"] = f"{LETTERS[value % 7]}{alter}@{value // 7}"
            event["attributes"][4] = alter+2
        if self.residual is not None:
            self.residual.apply(staff, events, clef_decoder)
