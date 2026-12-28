"""Correct uncertain triplet ratios after B1's span decoder."""

import hashlib

import torch
from torch import nn

from staff_query_b1_refiner import apply_duration, staff_inputs
from staff_query_model import DIM, SparseEventInteraction
from staff_query_tuplets import TRIPLET, TRIPLET_RATIOS, TupletGroupFusion, group_ratio_features
from staff_query_accidental_state import barlines


class TripletCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.Conv2d(1, 16, 5, 2, 2), nn.SiLU(),
                                    nn.Conv2d(16, 24, 3, 2, 1), nn.SiLU(),
                                    nn.Conv2d(24, 24, 3, 2, 1), nn.SiLU(),
                                    nn.AdaptiveAvgPool2d((6, 3)), nn.Flatten())
        self.input = nn.Sequential(nn.Linear(24*18 + 80 + sum(DIM.values()) + 5, 80),
                                    nn.LayerNorm(80), nn.SiLU())
        self.context = SparseEventInteraction()
        self.logit = nn.Linear(80, 1)

    def forward(self, data, groups, count):
        x, y = data["xy"].unbind(1)
        typ, dots, ratio, _ = data["duration_original"].unbind(1)
        triplet = torch.isin(ratio, ratio.new_tensor(TRIPLET_RATIOS))
        extras = torch.stack((typ / 7, dots / 3, triplet.float(), data["confidence"],
                              (data["original"] < 0).float()), 1)
        visual = self.visual(data["rhythm_pixels"][:, None].float() / 255)
        hidden = self.input(torch.cat((visual, data["hidden"].float(), data["event_logits"].float(), extras), 1))
        return self.logit(self.context(hidden, torch.stack((groups, y, x), 1), count))[:, 0]


class B1TripletCorrection:
    def __init__(self, checkpoint, *, expert, span):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for field, path in (("expert_sha256", expert), ("span_sha256", span)):
            if path is None or hashlib.sha256(path.read_bytes()).hexdigest() != saved[field]:
                raise ValueError("Triplet correction requires its original expert and span decoder")
        self.groups = saved.get("groups", False)
        self.model = (TupletGroupFusion() if self.groups else TripletCorrection()).cuda().eval()
        self.model.load_state_dict(saved["weights"])
        self.thresholds = saved["thresholds"]
        self.step = saved["step"]
        if self.groups:
            from staff_query_tuplets import TupletMarkHead
            self.span_model = TupletMarkHead().cuda().eval()
            self.span_model.load_state_dict(torch.load(span, map_location="cpu", weights_only=True)["weights"])

    @torch.inference_mode()
    def apply(self, staff, events):
        arrays = staff_inputs(dict(staff, events=events), hand=False, rhythm=True)
        arrays.update({key: staff[key] for key in ("event_logits", "rhythm_pixels")})
        data = {name: torch.as_tensor(value, device="cuda") for name, value in arrays.items()}
        rows = data["duration_original"].clone()
        ratio, grace = rows[:, 2], rows[:, 3]
        if self.groups:
            data["staff_pixels"] = torch.as_tensor(staff["staff_pixels"], device="cuda")
            boundaries = torch.as_tensor(barlines(staff["staff_pixels"]), device="cuda")
            features, masks = group_inputs(self.span_model, data, rows, boundaries)
            add = group_additions(self.model(features).sigmoid(), masks, rows, self.thresholds["add"])
            remove = torch.zeros_like(add)
        else:
            probabilities = self.model(data, torch.zeros_like(ratio), 1).sigmoid()
            add = (ratio == 0) & (grace == 0) & (probabilities >= self.thresholds["add"])
            remove = torch.isin(ratio, ratio.new_tensor(TRIPLET_RATIOS)) & (grace == 0)
            remove &= 1 - probabilities >= self.thresholds["remove"]
        rows[add, 2] = TRIPLET
        rows[remove, 2] = 0
        indices = (add | remove).nonzero().flatten().tolist()
        for index, row in zip(indices, rows[indices].cpu().numpy(), strict=True):
            apply_duration(events[index], row)


def group_inputs(span_model, data, rows, boundaries):
    output, marks = span_model(data)
    features, masks, _, _ = group_ratio_features(output, marks, data, rows)
    x = data["xy"][:, 0] * 4
    measure = torch.searchsorted(boundaries, x)
    first = measure.masked_fill(~masks, len(boundaries) + 1).amin(1)
    last = measure.masked_fill(~masks, -1).amax(1)
    keep = (first == last) & (masks & (rows[:, 2] == 0)).any(1)
    return features[keep], masks[keep]


def group_additions(probability, masks, rows, threshold):
    """Apply the best disjoint candidate spans atomically."""
    chosen = torch.zeros(len(rows), device=rows.device, dtype=torch.bool)
    options = (probability >= threshold).nonzero().flatten()
    for index in options[probability[options].argsort(descending=True, stable=True)].tolist():
        members = masks[index]
        if not (members & chosen).any():
            chosen |= members
    return chosen & (rows[:, 2:] == 0).all(1)
