"""Work-disjoint arbitration between two native-resolution pitch readers."""

import hashlib

import numpy as np
import torch
from torch import nn

from staff_query_b1_refiner import midi


FEATURES = 15


def feature_row(primary, secondary):
    pitch_a = int(primary["pitch"]) if isinstance(primary["pitch"], (int, np.integer)) else midi(primary["pitch"])
    pitch_b = int(secondary["pitch"]) if isinstance(secondary["pitch"], (int, np.integer)) else midi(secondary["pitch"])
    candidate_a = int(primary.get("native_pitch_candidate", pitch_a))
    candidate_b = int(secondary.get("native_pitch_candidate", pitch_b))
    base_a = int(primary.get("pitch_base", pitch_a))
    base_b = int(secondary.get("pitch_base", pitch_b))
    interval = pitch_b - pitch_a
    return np.asarray((
        primary.get("pitch_support", 0.), secondary.get("pitch_support", 0.),
        primary.get("native_pitch_confidence", 0.), secondary.get("native_pitch_confidence", 0.),
        float(primary.get("pitch_selected", False)), float(secondary.get("pitch_selected", False)),
        abs(candidate_a-base_a)/24, abs(candidate_b-base_b)/24,
        abs(interval)/24, float(interval % 12 == 0), float(abs(interval) in (1, 2)),
        primary["confidence"], secondary["confidence"],
        (primary["y"]-64)/32,
        (int(primary["attributes"][5]) == int(secondary["attributes"][5]))), dtype=np.float32)


class PitchAgreementNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(FEATURES, 32), nn.SiLU(),
                                     nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, values):
        return self.network(values)[:, 0]


class PitchAgreement:
    def __init__(self, checkpoint, pitch_checkpoints):
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in pitch_checkpoints]
        if state["pitch_sha256"] != hashes:
            raise ValueError("Pitch selection head was trained with different expert checkpoints")
        self.model = PitchAgreementNet().eval()
        self.model.load_state_dict(state["weights"])
        self.mean = np.asarray(state["mean"], np.float32)
        self.scale = np.asarray(state["scale"], np.float32)
        self.threshold = state["threshold"]
        self.method = state.get("method", "learned")

    def merge(self, primary, secondary):
        def anchor(event):
            return event["staff"], event["x"], event["y"]

        alternatives = {anchor(event): event for event in secondary if "pitch_support" in event}
        rows, features, raw_features = [], [], []
        for event in primary:
            other = alternatives.get(anchor(event))
            if (other is None or event["pitch"] in ("R", "None") or other["pitch"] in ("R", "None")
                    or midi(event["pitch"]) == midi(other["pitch"])):
                rows.append((event, None))
                continue
            raw = feature_row(event, other)
            raw_features.append(raw)
            features.append((raw-self.mean)/self.scale)
            rows.append((event, other))
        if features and self.method == "support_margin":
            probability = np.asarray([self.threshold + 1. if row[1]-row[0] >= self.threshold else 0.
                                      for row in raw_features])
        elif features:
            with torch.inference_mode():
                probability = self.model(torch.from_numpy(np.stack(features))).sigmoid().numpy()
        else:
            probability = np.empty(0)
        result, index = [], 0
        for event, other in rows:
            chosen = other if other is not None and probability[index] >= self.threshold else event
            if other is not None:
                index += 1
            updated = {key: value for key, value in event.items()
                       if key not in {"pitch_support", "pitch_selected", "native_pitch_confidence",
                                      "native_pitch_candidate", "pitch_base"}}
            if chosen is other and other is not None:
                updated["pitch"] = other["pitch"]
                updated["attributes"] = event["attributes"].copy()
                updated["attributes"][4] = other["attributes"][4]
            result.append(updated)
        return result
