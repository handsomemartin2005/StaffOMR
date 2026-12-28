"""Read base duration from notehead and stem-end evidence."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from staff_query_model import DIM, SparseEventInteraction


class StemDurationHead(nn.Module):
    def __init__(self, endpoints=True):
        super().__init__()
        self.endpoints = endpoints
        self.visual = nn.Sequential(nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.SiLU(),
                                    nn.Conv2d(16, 24, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(24, 24, 3, padding=1), nn.SiLU())
        if endpoints:
            self.stem_heat = nn.Conv2d(24, 1, 1)
            self.stem_present = nn.Linear(24 * 15, 1)
        self.pool = nn.AdaptiveAvgPool2d((5, 3))
        size = 24 * (15 + (9 if endpoints else 0)) + 80 + DIM["typ"] + DIM["dots"]
        self.project = nn.Sequential(nn.Linear(size, 80), nn.LayerNorm(80), nn.SiLU())
        self.context = SparseEventInteraction()
        self.residual = nn.Linear(80, DIM["typ"] + DIM["dots"])
        self.gate = nn.Linear(80, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.register_buffer("offsets", torch.tensor([(x, y) for y in (-4, 0, 4) for x in (-8, 0, 8)]))

    def forward(self, data):
        pixels = data["rhythm_pixels"][:, None].float()/255
        visual = self.visual(pixels)
        pooled = self.pool(visual).flatten(1)
        seen = [pooled, data["hidden"].float()]
        heat = presence = None
        if self.endpoints:
            heat = self.stem_heat(visual)[:, 0]
            presence = self.stem_present(pooled)[:, 0]
            height, width = heat.shape[1:]
            weighting = heat.flatten(1).softmax(1)
            coordinates = torch.stack(torch.meshgrid(
                torch.arange(height, device=heat.device), torch.arange(width, device=heat.device),
                indexing="ij"), -1)[..., [1, 0]].reshape(-1, 2)
            center = weighting @ coordinates.to(weighting.dtype)
            scale = heat.new_tensor((width - 1, height - 1))
            grid = (center[:, None] + self.offsets[None]/2)/scale*2-1
            samples = F.grid_sample(visual, grid[:, :, None], align_corners=True).flatten(1)
            seen.append(samples * presence.sigmoid()[:, None])
        heads = dict(zip(DIM, data["event_logits"].float().split(tuple(DIM.values()), 1), strict=True))
        prior = [heads[k].log_softmax(1) for k in ("typ", "dots")]
        features = self.project(torch.cat((*seen, *prior), 1))
        x, y = data["xy"].unbind(1)
        features = self.context(features, torch.stack((torch.zeros_like(x), y, x), 1), 1)
        deltas = self.residual(features).split((DIM["typ"], DIM["dots"]), 1)
        base, dots = [old + correction for old, correction in zip(prior, deltas, strict=True)]
        return base, dots, self.gate(features)[:, 0], heat, presence


def propose_duration(model, data):
    base, dots, gate, _, _ = model(data)
    base_score, typ = base.softmax(1).max(1)
    dots_score, count = dots.softmax(1).max(1)
    current = data["duration_original"]
    changed = (typ != current[:, 0]) | (count != current[:, 1])
    score = (base_score * dots_score * gate.sigmoid()).masked_fill(~changed | current[:, 3].bool(), 0)
    candidate = current.clone()
    candidate[:, 0], candidate[:, 1] = typ, count
    return score, candidate


class B1StemDuration:
    def __init__(self, checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = StemDurationHead(state["endpoints"]).cuda().eval()
        self.model.load_state_dict(state["weights"])
        self.threshold = state["threshold"]

    def apply(self, staff, events):
        from staff_query_b1_refiner import apply_duration, staff_inputs

        inputs = staff_inputs(dict(staff, events=events), hand=False, rhythm=True)
        inputs.update(rhythm_pixels=staff["rhythm_pixels"], event_logits=staff["event_logits"])
        data = {key: torch.as_tensor(value, device="cuda") for key, value in inputs.items()}
        score, duration = propose_duration(self.model, data)
        selected = torch.where(score >= self.threshold)[0].cpu().numpy()
        for index, row in zip(selected, duration[selected].cpu().numpy(), strict=True):
            apply_duration(events[index], row)
