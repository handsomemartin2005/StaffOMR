"""Cross-staff same-onset probabilities from nearby staff-relative events."""

from fractions import Fraction

import numpy as np
import torch
from torch import nn

from staff_query_data import MID, SPACE


def pair_inputs(rows, spacing, *, max_distance=1.):
    """Each row contains image-space x, the staff, and a B1 event."""
    staff = np.asarray([row[1] for row in rows])
    x = np.asarray([row[0] for row in rows]) / spacing
    delta = x[None, :] - x[:, None]
    first, second = np.where((staff[:, None] == 1) & (staff[None, :] == 2)
                             & (np.abs(delta) <= max_distance))
    if not first.size:
        return first, second, np.empty((0, 13), dtype=np.float32)
    y = np.asarray([(row[2]["y"] - MID) / SPACE for row in rows])
    durations = np.asarray([float(Fraction(row[2]["duration"])) for row in rows])
    rest = np.asarray([row[2]["pitch"] == "R" for row in rows])
    same_staff = staff[:, None] == staff[None, :]
    left = np.where(same_staff & (delta < -0.25), -delta, 4).min(1).clip(0, 4)
    right = np.where(same_staff & (delta > 0.25), delta, 4).min(1).clip(0, 4)
    support = (same_staff & (np.abs(delta) <= 0.25)).sum(1)
    features = np.stack((delta[first, second], np.abs(delta[first, second]), y[first], y[second],
                         np.log2(durations[first] + .125), np.log2(durations[second] + .125),
                         rest[first], rest[second], left[first], left[second], right[first], right[second],
                         np.log1p(support[first] + support[second])), axis=1)
    return first, second, features.astype(np.float32)


def relation_head():
    return nn.Sequential(nn.Linear(13, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))


class OnsetRelations:
    def __init__(self, checkpoint):
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        self.model = relation_head().eval()
        self.model.load_state_dict(state["weights"])
        self.threshold = state["threshold"]

    @torch.inference_mode()
    def links(self, rows, spacing):
        first, second, features = pair_inputs(rows, spacing)
        accepted = (self.model(torch.from_numpy(features))[:, 0].sigmoid() >= self.threshold).numpy()
        return {frozenset((int(i), int(j))) for i, j in zip(first[accepted], second[accepted], strict=True)}
