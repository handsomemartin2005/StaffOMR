"""A non-specialized control with two tied event-attention calls.

Use the modern detector, run both MAHS + SEI paths, then average their
representations before any nonlinear pitch processing. Same trainable
tensors and initial states as DualEventNet and SwappedAttributes.
"""
import torch
import torch.nn.functional as F

from eventnet_dual import DualEventNet, DetailFeatures
from staff_query_model import EventNet, DIM


class LateMean(DualEventNet):
    def forward(self, x, header_tokens, return_features=False, style=None,
                event_indices=None, native=None):
        heat, dense, grid, raw = EventNet.forward(
            self, x, torch.cat((header_tokens, header_tokens)), return_features=True,
            style=style, native=native)
        front, back = grid.chunk(2)
        heat = heat[:len(x)]
        detail = DetailFeatures(raw, back)
        if event_indices is not None:
            attrs, hidden = self.event_attributes(front, event_indices, detail)
            return heat, attrs, hidden
        attrs = {key: (a+b)*.5 for key, value in dense.items() for a,b in [value.chunk(2)]}
        return (heat, attrs, front, detail) if return_features else (heat, attrs)

    def event_attributes(self, features, indices, native_features=None, *, signature=None,
                         native_scale=1, attention_indices=None, confidence=None,
                         original_features=None):
        if not isinstance(native_features, DetailFeatures):
            raise ValueError("Use the returned DetailFeatures")
        native, other = native_features
        positions = indices if attention_indices is None else attention_indices
        groups = len(features) if attention_indices is None else 1
        batch, row, col = indices.unbind(-1)

        def branch(grid):
            v = grid[batch, :, row, col]
            sampled = self.sample_native_features(native, indices, native_scale)
            if sampled is not None:
                v = v + sampled
            state = self.event_interaction(v, positions, groups, confidence=confidence)
            logits = F.linear(state, self.attrs.weight.flatten(1), self.attrs.bias)
            return state, logits

        h1, a = branch(features)
        h2, b = branch(other)
        hidden = (h1+h2)*.5
        values = (a+b)*.5
        attrs = dict(zip(DIM, values.split(list(DIM.values()), dim=-1)))
        if signature is not None:
            probs = self.signature_conditioned_alteration(hidden, attrs["alter"], row, *signature)
            attrs["alter"] = probs.clamp_min(1e-8).log()
        else:
            logits = self.key_head((features+other)*.5)[batch, :, row, col]
            gate = self.alter_gate(hidden).sigmoid()
            attrs["pitch"] = self.pitch_distribution(
                attrs["clef"], logits, attrs["alter"].softmax(-1), gate, row)
            attrs["key"] = logits
            attrs["alter"] = attrs["pitch"].logsumexp(1)
        return attrs, hidden
