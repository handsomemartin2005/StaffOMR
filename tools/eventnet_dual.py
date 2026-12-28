"""Two visual routes for OLiMPiC EventNet, with a single candidate grid.

The shared 5x5 filter runs once. The ConvNeXt route supplies the heatmap,
rest and pitch outputs. Only the CNN route supplies the four duration fields.
All downstream weights are shared, but the two event sequences attend within
their own route. No states are cached on modules between forward calls.
"""
from typing import NamedTuple

import torch
from torch import nn

from eventnet_modern import ModernVisualStem
from staff_query_model import DIM, EventNet


DURATION = frozenset(("typ", "dots", "ratio", "grace"))


class DetailFeatures(NamedTuple):
    native: torch.Tensor | None
    rhythm: torch.Tensor


class DualVisual(nn.Module):
    """Keep each branch's original normalization after a common stride-2 filter."""

    def __init__(self, cnn):
        super().__init__()
        modern = ModernVisualStem()
        self.shared = modern.stem[0]
        modern.stem = modern.stem[1:]
        self.pitch = modern
        self.rhythm = nn.Sequential(cnn[0][1:], cnn[1], cnn[2])

    def forward(self, x):
        low = self.shared(x)
        # Shared Phase-FiLM, spatial context and header fusion in a single
        # batched call. BN statistics downstream are pooled across routes.
        return torch.cat((self.pitch(low), self.rhythm(low)), dim=0)


class DualEventNet(EventNet):
    """Single detection, two spatially aligned readouts under the existing loss."""

    def __init__(self):
        super().__init__(phase_film=True, sparse_events=True, pitch_grammar=True,
                         aligned_native=True)
        self.visual = DualVisual(self.visual)

    def forward(self, x, header_tokens, return_features=False, style=None,
                event_indices=None, native=None):
        # The native (MAHS) samples come from the original unstacked input.
        heat, dense, grid, detail = super().forward(
            x, torch.cat((header_tokens, header_tokens), dim=0),
            return_features=True, style=style, native=native)
        pitch, rhythm = grid.chunk(2)
        heat = heat[:len(x)]
        aux = DetailFeatures(detail, rhythm)
        if event_indices is not None:
            attrs, hidden = self.event_attributes(pitch, event_indices, aux)
            return heat, attrs, hidden
        attrs = {name: value.chunk(2)[int(name in DURATION)] for name, value in dense.items()}
        return (heat, attrs, pitch, aux) if return_features else (heat, attrs)

    def event_attributes(self, features, indices, native_features=None, **kwargs):
        if not isinstance(native_features, DetailFeatures):
            raise ValueError("Pass the fourth output of forward(return_features=True)")
        native, rhythm = native_features
        attrs, hidden = super().event_attributes(features, indices, native, **kwargs)
        # Read exactly the same events, in the same order, on both maps.
        # This branch has no second detector and performs no pitch decisions.
        detail = rhythm[indices[:, 0], :, indices[:, 1], indices[:, 2]]
        sampled = self.sample_native_features(native, indices, kwargs.get("native_scale", 1))
        if sampled is not None:
            detail = detail + sampled
        attention = kwargs.get("attention_indices")
        groups = len(rhythm) if attention is None else 1
        detail = self.event_interaction(
            detail, indices if attention is None else attention, groups,
            confidence=kwargs.get("confidence") if self.staff_context_confidence else None)
        logits = nn.functional.linear(detail, self.attrs.weight.flatten(1), self.attrs.bias)
        for name, value in zip(DIM, logits.split(list(DIM.values()), dim=-1)):
            if name in DURATION:
                attrs[name] = value
        return attrs, hidden
