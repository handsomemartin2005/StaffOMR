"""Regression checks for the parameter-matched post-attention mean."""
import unittest

import torch
import torch.nn.functional as F

from eventnet_attribute_swap import SwappedAttributes
from eventnet_dual import DualEventNet
from eventnet_late_mean import LateMean
from staff_query_model import DIM, EventNet


class ReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(77142)
        self.net = LateMean().eval()
        self.x = torch.rand(2, 1, 128, 256)
        self.h = torch.rand(2, 8, 384)
        self.ids = torch.tensor([[1, 15, 8], [0, 31, 63], [0, 0, 0], [1, 8, 10]])

    @torch.no_grad()
    def test_matching_cost_and_weights(self):
        assert sum(p.numel() for p in self.net.parameters()) == 393050
        heat = None
        for cls in (DualEventNet, SwappedAttributes, LateMean):
            torch.manual_seed(77142)
            model = cls().eval()
            torch.testing.assert_close(self.net.state_dict(), model.state_dict(), rtol=0, atol=0)
            calls = []
            hook = model.event_interaction.register_forward_hook(
                lambda m, args, out: calls.append(out.shape))
            loc, _, _ = model(self.x, self.h, native=self.x, event_indices=self.ids)
            hook.remove()
            assert calls == [(4,80), (4,80)]
            if heat is not None:
                torch.testing.assert_close(heat, loc, rtol=0, atol=0)
            heat = loc

    @torch.no_grad()
    def test_mean_is_after_attention_before_grammar(self):
        model = self.net
        torch.nn.init.normal_(model.native_projection[0].weight, std=.02)
        _, dense, g, extra = model(self.x, self.h, True, native=self.x)
        mean = (g+extra.rhythm)/2
        torch.testing.assert_close(torch.cat(list(dense.values()), 1), model.attrs(mean))
        a, left = EventNet.event_attributes(model, g, self.ids, extra.native)
        b, right = EventNet.event_attributes(model, extra.rhythm, self.ids, extra.native)
        _, early = EventNet.event_attributes(model, mean, self.ids, extra.native)
        expect = (left+right)/2
        assert not torch.allclose(early, expect)
        logits = F.linear(expect, model.attrs.weight.flatten(1), model.attrs.bias)
        ref = dict(zip(DIM, logits.split(list(DIM.values()), -1)))
        ref["key"] = (a["key"]+b["key"])/2
        ref["pitch"] = model.pitch_distribution(ref["clef"], ref["key"], ref["alter"].softmax(-1),
                                                model.alter_gate(expect).sigmoid(), self.ids[:,1])
        ref["alter"] = ref["pitch"].logsumexp(1)
        actual, hidden = model.event_attributes(g, self.ids, extra)
        torch.testing.assert_close(ref, actual, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(hidden, expect)
        _, direct, state = model(self.x, self.h, native=self.x, event_indices=self.ids)
        torch.testing.assert_close(direct, actual)
        torch.testing.assert_close(state, hidden)
        empty = model(self.x, self.h, event_indices=self.ids[:0])
        assert empty[-1].shape == (0,80)

    def test_both_paths_receive_both_losses(self):
        _, attrs, _ = self.net(self.x, self.h, event_indices=self.ids, native=self.x)
        layers = (self.net.visual.pitch.downsample[0].weight, self.net.visual.rhythm[-1][0].weight)
        for name in ("typ","pitch","rest"):
            grads = torch.autograd.grad(attrs[name].square().mean(), layers, retain_graph=True)
            assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


if __name__ == "__main__":
    unittest.main()
