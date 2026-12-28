"""Inference-only, checkpoint-compatible sparse readout for DualEventNet.

Both routes use the same candidate locations and MAHS weights. Sample that
residual once. The two attention streams occupy disjoint batch slots and
are independent even for overlapping coordinates. Keep training, dense
features and all other APIs on the archived reference implementation.
"""
import torch
from torch.nn import functional as F

from eventnet_dual import DURATION, DetailFeatures, DualEventNet
from staff_query_model import DIM


class PackedDualEventNet(DualEventNet):
    def event_attributes(self, features, indices, native_features=None, *, signature=None,
                         native_scale=1, attention_indices=None, confidence=None,
                         original_features=None):
        if (self.training or torch.is_grad_enabled() or not len(indices)
                or original_features is not None or not isinstance(native_features, DetailFeatures)):
            return super().event_attributes(
                features, indices, native_features, signature=signature, native_scale=native_scale,
                attention_indices=attention_indices, confidence=confidence, original_features=original_features)

        native, rhythm = native_features
        b, y, x = indices.unbind(1)
        pitch = features[b, :, y, x]
        duration = rhythm[b, :, y, x]
        local = self.sample_native_features(native, indices, native_scale)
        if local is not None:
            pitch, duration = pitch + local, duration + local

        groups = len(features) if attention_indices is None else 1
        coords = indices if attention_indices is None else attention_indices
        shifted = coords.clone()
        shifted[:, 0] += groups
        bias = None
        if confidence is not None and self.staff_context_confidence:
            bias = torch.cat((confidence, confidence))
        hidden = self.event_interaction(torch.cat((pitch, duration)), torch.cat((coords, shifted)),
                                        groups * 2, confidence=bias)
        logits = F.linear(hidden, self.attrs.weight.flatten(1), self.attrs.bias)
        attrs = {name: v.chunk(2)[int(name in DURATION)]
                 for name, v in zip(DIM, logits.split(list(DIM.values()), dim=-1), strict=True)}
        pitch_hidden = hidden[:len(indices)]
        if signature is not None:
            probs = self.signature_conditioned_alteration(pitch_hidden, attrs["alter"], y, *signature)
            attrs["alter"] = probs.clamp_min(1e-8).log()
        else:
            key = self.key_head(features)[b, :, y, x]
            gate = self.alter_gate(pitch_hidden).sigmoid()
            attrs["pitch"] = self.pitch_distribution(attrs["clef"], key, attrs["alter"].softmax(-1), gate, y)
            attrs["alter"] = attrs["pitch"].logsumexp(1)
            attrs["key"] = key
        return attrs, pitch_hidden
