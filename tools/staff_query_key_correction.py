"""Read the opening key signature and propagate its pitch prior."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from staff_query_data import LETTERS
from staff_query_accidental_state import barlines, clef_segments, measure_index


HEADER_WIDTH = 160


def key_crop(strip, first_x):
    crop = np.zeros((64, HEADER_WIDTH), dtype=np.uint8)
    width = min(HEADER_WIDTH, strip.shape[1], max(20, first_x-5))
    crop[:, :width] = strip[32:96, :width]
    return crop


class KeySignatureHead(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (1, 24, 32, 48, 64)
        layers = []
        for source, target in zip(channels[:-1], channels[1:], strict=True):
            layers.extend((nn.Conv2d(source, target, 3, stride=2, padding=1),
                           nn.GroupNorm(4, target), nn.SiLU()))
        self.encode = nn.Sequential(*layers)
        self.read = nn.Sequential(nn.Flatten(), nn.Linear(64*4*10, 128), nn.SiLU(),
                                  nn.Dropout(.1), nn.Linear(128, 15))

    def forward(self, crops):
        return self.read(self.encode(crops[:, None].float()/255))


def key_candidates(model, data, baseline, proposed_key, logits=None):
    logits = model.logits(data) if logits is None else logits
    new, natural, support = model.propagate(logits, dict(data, key=proposed_key.expand_as(data["key"])))
    degree, _ = model.natural_pitch(data)
    old_default = model.key_alter[data["key"]+7, degree % 7]
    new_default = model.key_alter[proposed_key+7, degree % 7]
    eligible = (baseline >= 0) & (baseline == natural + old_default) & (old_default != new_default)
    confidence, alteration = new.max(1)
    candidate = natural + alteration-2
    # Written or inherited accidentals can override the opening signature.
    change = eligible & (candidate == natural+new_default) & (candidate != baseline)
    return candidate, (confidence*(1-support)).masked_fill(~change, 0), degree, alteration-2


class B1KeyCorrection:
    def __init__(self, checkpoint, accidental_decoder):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["accidental_sha256"] != accidental_decoder.checkpoint_sha256:
            raise ValueError("Key correction requires its calibrated accidental decoder")
        self.head = KeySignatureHead().cuda().eval()
        self.head.load_state_dict(state["weights"])
        self.thresholds = state["thresholds"]
        self.accidental = accidental_decoder

    def apply(self, staff, events, clef_decoder):
        from staff_query_b1_refiner import midi, staff_inputs

        crop = key_crop(staff["staff_pixels"], min(event["x"] for event in events))
        probability = self.head(torch.as_tensor(crop[None], device="cuda")).softmax(1)[0]
        confidence, key = probability.max(0)
        proposed = key-7
        if confidence < self.thresholds["key"] or proposed == staff["key"]:
            return
        inputs = staff_inputs(dict(staff, events=events), hand=False)
        active = clef_decoder.active_clefs(staff)
        x = inputs["xy"][:, 0]
        inputs.update(active_clef=active, measure=measure_index(x, barlines(staff["staff_pixels"])),
                      segment=clef_segments(x, active),
                      baseline=np.asarray([midi(event["pitch"]) for event in events]))
        data = {key: torch.as_tensor(value, device="cuda") for key, value in inputs.items()}
        _, score, degree, alteration = key_candidates(self.accidental.model, data, data["baseline"], proposed)
        selected = torch.where(score >= self.thresholds["note"])[0].tolist()
        for i in selected:
            value, alter = int(degree[i]), int(alteration[i])
            events[i]["pitch"] = f"{LETTERS[value % 7]}{alter}@{value//7}"
            events[i]["attributes"][4] = alter+2
