"""CPU equivalence checks. No model downloads, datasets or training runs."""
import unittest
from unittest.mock import patch

import torch

from eventnet_dual import DualEventNet, DetailFeatures
from eventnet_packed import PackedDualEventNet


class PackedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(77142)
        cls.reference = DualEventNet().eval()
        torch.nn.init.normal_(cls.reference.native_projection[0].weight, std=.01)
        cls.fast = PackedDualEventNet().eval()
        cls.fast.load_state_dict(cls.reference.state_dict(), strict=True)
        cls.x = torch.randn(3, 1, 128, 256)
        cls.header = torch.randn(3, 8, 384)
        # Unsorted events, a boundary, an empty tile and repeated positions.
        cls.ids = torch.tensor([[2, 31, 63], [0, 0, 0], [0, 8, 5], [2, 8, 5], [0, 8, 5]])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old)

    def compare(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=3e-6)
        for key in actual[0]:
            self.assertTrue(torch.equal(actual[0][key].argmax(-1), expected[0][key].argmax(-1)))

    @torch.inference_mode()
    def test_joint_and_external_signatures(self):
        for native in (None, self.x, self.x.repeat_interleave(2, -2).repeat_interleave(2, -1)):
            heat, dense, grid, detail = self.reference(self.x, self.header, True, native=native)
            torch.testing.assert_close((heat, dense, grid, detail),
                                       self.fast(self.x, self.header, True, native=native))
            for ids in (self.ids, self.ids[:1], self.ids[:0]):
                att = ids.clone()
                att[:, 0] = 0
                for kwargs in ({}, {"signature": (torch.zeros(len(ids), dtype=torch.long),
                                                  torch.full((len(ids),), 7, dtype=torch.long))},
                               {"confidence": torch.linspace(.1, 1., len(ids)), "attention_indices": att}):
                    scale = 2 if native is not None and native.shape[-1] == 512 else 1
                    args = (grid, ids, detail)
                    ref = self.reference.event_attributes(*args, **kwargs, native_scale=scale)
                    out = self.fast.event_attributes(*args, **kwargs, native_scale=scale)
                    self.compare(out, ref)

    @torch.inference_mode()
    def test_single_sampling_and_branch_isolation(self):
        _, _, grid, detail = self.reference(self.x, self.header, True, native=self.x)
        sampler = self.fast.sample_native_features
        attention = self.fast.event_interaction.forward
        with patch.object(self.fast, "sample_native_features", wraps=sampler) as read, \
             patch.object(self.fast.event_interaction, "forward", wraps=attention) as attend:
            out = self.fast.event_attributes(grid, self.ids, detail)
            self.assertEqual(read.call_count, 1)
            self.assertEqual(attend.call_count, 1)
        change = DetailFeatures(detail.native, detail.rhythm + 20)
        alt = self.fast.event_attributes(grid, self.ids, change)
        self.assertTrue(torch.equal(alt[1], out[1]))
        self.assertTrue(torch.equal(alt[0]["pitch"], out[0]["pitch"]))
        self.assertFalse(torch.equal(alt[0]["typ"], out[0]["typ"]))

    def test_gradient_path_uses_reference_code(self):
        self.fast.train()
        try:
            with patch.object(self.fast, "sample_native_features",
                              wraps=self.fast.sample_native_features) as read:
                _, attrs, _ = self.fast(self.x, self.header, native=self.x, event_indices=self.ids)
                self.assertEqual(read.call_count, 2)
                loss = attrs["typ"].square().mean() + attrs["pitch"].square().mean()
                loss.backward()
                for visual in (self.fast.visual.pitch.downsample[0], self.fast.visual.rhythm[-1][0]):
                    self.assertGreater(visual.weight.grad.abs().sum().item(), 0)
        finally:
            self.fast.load_state_dict(self.reference.state_dict())
            self.fast.eval()


if __name__ == "__main__":
    unittest.main()
