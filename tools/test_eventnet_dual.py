"""CPU regression tests for the two EventNet routes. No training data required.

Run with python tools/test_eventnet_dual.py -v from the repository root.
"""
import unittest

import torch

from eventnet_dual import DURATION, DualEventNet
from eventnet_dual_control import SharedReadout
from staff_query_model import DIM, EventNet, loss_for


class DualRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(77142)
        self.net = DualEventNet().eval()
        self.x = torch.rand(2, 1, 128, 256)
        self.h = torch.rand(2, 8, 384)
        # Deliberately unsorted, with edge and interior positions.
        self.ids = torch.tensor([[1, 31, 63], [0, 0, 0], [1, 8, 15], [0, 23, 36]])

    @torch.no_grad()
    def test_equal_initialization_and_mean(self):
        torch.manual_seed(77142)
        control = SharedReadout().eval()
        self.assertEqual(sum(p.numel() for p in control.parameters()), 393050)
        torch.testing.assert_close(self.net.state_dict(), control.state_dict(), atol=0, rtol=0)
        heat, _, a, side = self.net(self.x, self.h, True, native=self.x)
        heat2, _, grid, native = control(self.x, self.h, True, native=self.x)
        torch.testing.assert_close(heat, heat2)
        torch.testing.assert_close(grid, (a + side.rhythm) / 2)
        torch.testing.assert_close(native, side.native)
        heads, hidden = EventNet.event_attributes(control, grid, self.ids, native)
        _, direct, state = control(self.x, self.h, event_indices=self.ids, native=self.x)
        torch.testing.assert_close(heads, direct)
        torch.testing.assert_close(hidden, state)

    @torch.no_grad()
    def test_dense_sparse_and_native(self):
        # The projection starts at zero. Activate it so this checks MAHS itself.
        torch.nn.init.normal_(self.net.native_projection[0].weight, std=.01)
        heat, dense, a, side = self.net(self.x, self.h, True, native=self.x)
        self.assertEqual(heat.shape, (2, 32, 64))
        self.assertEqual(a.shape, (2, 80, 32, 64))
        self.assertEqual(a.shape, side.rhythm.shape)
        self.assertEqual(side.native.shape, (2, 16, 64, 128))
        native = self.net.sample_native_features(side.native, self.ids)
        self.assertTrue(torch.isfinite(native).all() and native.abs().sum() > 0)
        da, db = [dict(zip(DIM, self.net.attrs(t).split(list(DIM.values()), 1)))
                  for t in (a, side.rhythm)]
        pa, h = EventNet.event_attributes(self.net, a, self.ids, side.native)
        pb, _ = EventNet.event_attributes(self.net, side.rhythm, self.ids, side.native)
        for name, v in dense.items():
            torch.testing.assert_close(v, (db if name in DURATION else da)[name])
        heat2, heads, hidden = self.net(self.x, self.h, event_indices=self.ids, native=self.x)
        torch.testing.assert_close(heat2, heat)
        torch.testing.assert_close(hidden, h)
        for name, v in heads.items():
            torch.testing.assert_close(v, (pb if name in DURATION else pa)[name])
        cached, state = self.net.event_attributes(a, self.ids, side)
        torch.testing.assert_close(cached, heads)
        torch.testing.assert_close(state, h)

    @torch.no_grad()
    def test_empty_candidates_and_missing_native(self):
        empty = self.ids[:0]
        for native in (None, self.x):
            _, values, hidden = self.net(self.x, self.h, native=native, event_indices=empty)
            self.assertEqual(hidden.shape, (0, 80))
            self.assertEqual(values["pitch"].shape, (0, DIM["clef"], DIM["alter"]))
            for k, n in DIM.items():
                self.assertEqual(values[k].shape, (0, n))
        _, _, features, side = self.net(self.x, self.h, True)
        with self.assertRaises(ValueError):
            self.net.event_attributes(features, self.ids, side.native)

    @torch.no_grad()
    def test_batch_isolation_at_inference(self):
        heat, heads, state = self.net(self.x, self.h, native=self.x, event_indices=self.ids)
        # Perturb one batch item and check the predictions of the other item.
        x, mem = self.x.clone(), self.h.clone()
        x[1].zero_()
        mem[1].fill_(-1)
        new_heat, changed, new_state = self.net(x, mem, native=x, event_indices=self.ids)
        select = self.ids[:, 0] == 0
        torch.testing.assert_close(heat[0], new_heat[0])
        torch.testing.assert_close(state[select], new_state[select])
        for k, v in heads.items():
            torch.testing.assert_close(v[select], changed[k][select])

    def test_direct_gradient_routes_with_fixed_candidates(self):
        # In training mode the two paths also share batch statistics.
        heat, heads, _ = self.net(self.x, self.h, native=self.x, event_indices=self.ids)
        params = (self.net.visual.pitch.downsample[0].weight, self.net.visual.rhythm[-1][0].weight)
        objectives = (heat.sum() + heads["pitch"].square().sum(),
                      sum(heads[k].square().sum() for k in DIM if k in DURATION))
        for i, obj in enumerate(objectives):
            grads = torch.autograd.grad(obj, params, retain_graph=i == 0)
            self.assertGreater(float(grads[i].abs().sum()), 0)
            self.assertEqual(float(grads[1 - i].abs().sum()), 0)

    def test_training_loss_backpropagates(self):
        labels = torch.tensor([[0, 2, 1, 0, 2, 0, 0, 7], [1, 3, 0, 0, 2, 1, 0, 6],
                               [0, 4, 0, 0, 3, 1, 0, 8], [0, 5, 0, 0, 1, 0, 0, 6]])
        for model in (self.net, SharedReadout()):
            model.train()
            loss = loss_for(model, (self.x, self.h, self.ids.T, labels))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for module in (model.visual.shared, model.visual.pitch, model.visual.rhythm,
                           model.native_projection, model.heat, model.attrs, model.key_head,
                           model.alter_gate, model.event_interaction):
                gradients = [p.grad for p in module.parameters() if p.grad is not None]
                self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0)


if __name__ == "__main__":
    unittest.main()
