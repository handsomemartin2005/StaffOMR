"""Localized clef evidence for the staff-coordinate pitch grammar."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from staff_query_b1 import H1_BASES


class ClefGlyphHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(1, 24, 7, stride=2, padding=3), nn.SiLU(),
                                     nn.Conv2d(24, 32, 5, stride=2, padding=2), nn.SiLU(),
                                     nn.Conv2d(32, 48, 3, dilation=2, padding=2), nn.SiLU(),
                                     nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(48, len(H1_BASES), 1))
        nn.init.constant_(self.layers[-1].bias, -3.)

    def forward(self, pixels):
        return self.layers(pixels)


def header_peak(logits, first_event_x):
    # A header clef precedes every event. Permit quantization at the upper boundary.
    width = min(logits.shape[-1], (max(0, int(first_event_x)) + 3)//4 + 1)
    window = logits[:, :, :width]
    scores = window.flatten(1).amax(1)
    confidence, clef = scores.max(0)
    return int(clef), float(confidence.sigmoid())


def clef_peaks(logits, threshold):
    confidence, classes = logits.flatten(0, 1).max(0)
    maxima = F.max_pool1d(confidence[None, None], 7, 1, 3)[0, 0]
    indices = torch.where((confidence == maxima) & (confidence.sigmoid() >= threshold))[0]
    return [(int(x)*4, int(classes[x]) // logits.shape[1]) for x in indices]


class B1ClefGlyphDecoder:
    def __init__(self, checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = ClefGlyphHead().cuda().eval()
        self.model.load_state_dict(state["weights"])
        self.threshold = state["threshold"]
        self.step = state["step"]
        self.inline = state.get("inline", False)

    def detect(self, staff):
        pixels = torch.as_tensor(staff["staff_pixels"], device="cuda")[None, None].float()/255
        logits = self.model(pixels)[0]
        first_x = min(event["x"] for event in staff["events"])
        clef, confidence = header_peak(logits, first_x)
        return clef if confidence >= self.threshold else None

    def active_clefs(self, staff):
        original = int(staff["clef"].argmax())
        if not self.inline:
            glyph = self.detect(staff)
            return np.full(len(staff["events"]), original if glyph is None else glyph)
        pixels = torch.as_tensor(staff["staff_pixels"], device="cuda")[None, None].float()/255
        peaks = clef_peaks(self.model(pixels)[0], self.threshold)
        ordered = sorted(range(len(staff["events"])), key=lambda i: staff["events"][i]["x"])
        values = np.full(len(ordered), original)
        active = original
        index = 0
        for event in ordered:
            while index < len(peaks) and peaks[index][0] < staff["events"][event]["x"]:
                active = peaks[index][1]
                index += 1
            values[event] = active
        return values


def clef_pitch_posterior(clef, staff, data):
    from staff_query_b1_refiner import NATURAL, PITCHES
    from staff_query_data import MID, SPACE

    y = data["xy"][:, 1]
    clef = torch.as_tensor(clef, device=y.device)
    diatonic = y.new_tensor(H1_BASES)[clef] + (MID + 2*SPACE)//4-y
    natural = (diatonic // 7 + 1) * 12 + y.new_tensor(NATURAL)[diatonic % 7]
    values = torch.as_tensor(staff["event_pitch"], device=y.device)
    probabilities = values[torch.arange(len(y), device=y.device), clef.clamp_max(values.shape[1]-1)]
    probabilities = probabilities / probabilities.sum(1, keepdim=True).clamp_min(1e-8)
    spellings = natural[:, None] + y.new_tensor((-2, -1, 0, 1, 2))
    result = probabilities.new_zeros((len(y), PITCHES))
    result.scatter_add_(1, spellings.clamp(0, PITCHES-1), probabilities)
    return result
