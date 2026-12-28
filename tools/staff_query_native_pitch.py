"""Correct pitch using the native glyph and the staff-relative pitch grammar."""
import numpy as np
import torch
from torch.nn import functional as F

from staff_query_b1_refiner import B1EventRefiner, apply_pitch, staff_inputs


def pitch_change_band(original, candidate):
    distance = (candidate - original).abs()
    return (distance >= 3).long() + (distance >= 12).long()


def pitch_inputs(staff, events, clef_decoder):
    arrays = staff_inputs(dict(staff, events=events), hand=False)
    data = {name: torch.as_tensor(value, device="cuda") for name, value in arrays.items()}
    active = torch.as_tensor(clef_decoder.active_clefs(staff), device="cuda")
    prior = data["clef"].softmax(1)
    glyph = F.one_hot(active, prior.shape[1]).to(prior.dtype)
    data["clef"] = (.25*prior + .75*glyph).clamp_min(1e-8).log()
    return data


class B1NativePitch:
    def __init__(self, checkpoint, *, expert_sha256=None):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("expert_sha256") is not None and state["expert_sha256"] != expert_sha256:
            raise ValueError("Native pitch correction requires the event expert used during training")
        self.model = B1EventRefiner(**state["options"]).cuda().eval()
        self.model.load_state_dict(state["weights"])
        self.threshold = state["threshold"]
        self.step = state["step"]
        cutoffs = state.get("change_thresholds")
        self.change_thresholds = None if cutoffs is None else torch.tensor(cutoffs, device="cuda")

    def predict_detailed(self, data):
        probability = self.model(data, torch.zeros_like(data["original"]), 1)
        confidence, candidates = probability.max(1)
        original = data["original"]
        threshold = self.threshold
        if self.change_thresholds is not None:
            threshold = self.change_thresholds[pitch_change_band(original, candidates)]
        selected = (confidence >= threshold) & (original >= 0)
        pitch = torch.where(selected, candidates, original)
        support = probability.gather(1, pitch.clamp(0, probability.shape[1] - 1)[:, None])[:, 0]
        return pitch, support, selected, confidence, candidates

    def predict(self, data):
        return self.predict_detailed(data)[:3]

    def apply(self, staff, events, clef_decoder, *, record_support=False):
        data = pitch_inputs(staff, events, clef_decoder)
        pitch, support, selected, confidence, candidate = self.predict_detailed(data)
        selected = selected.cpu().numpy()
        for index, value in zip(np.flatnonzero(selected), pitch.cpu().numpy()[selected], strict=True):
            apply_pitch(events[index], value)
        if record_support:
            values = zip(events, pitch.cpu().tolist(), support.cpu().tolist(), selected.tolist(),
                         confidence.cpu().tolist(), candidate.cpu().tolist(), strict=True)
            for event, value, probability, changed, raw_confidence, raw_candidate in values:
                event.update(pitch_support=probability, pitch_selected=bool(changed),
                             native_pitch_confidence=raw_confidence,
                             native_pitch_candidate=int(raw_candidate))
