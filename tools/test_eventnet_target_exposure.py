"""CPU checks for five-page training supervision and batch indexing."""
from copy import deepcopy
import unittest

import torch

from eventnet_target_exposure import loss, select_targets
from eventnet_dual import DualEventNet
from eventnet_dual_control import SharedReadout
from staff_query_model import EventNet, loss_for


class TargetExposureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prev = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.prev)

    def setUp(self):
        torch.manual_seed(77142)
        self.models = [EventNet(phase_film=True, sparse_events=True, pitch_grammar=True, aligned_native=True),
                       SharedReadout(), DualEventNet()]
        self.images = torch.rand(5,1,128,256)
        headers = torch.rand(5,8,384)
        positions = torch.tensor([[1,0,0],[2,14,7],[3,10,4],[1,0,0],[0,31,63]]).T
        labels = torch.tensor([[0,3,0,0,2,3,0,7],[1,4,1,0,-1,-1,0,-1],[0,3,0,0,1,4,0,7],
                               [0,4,0,0,2,3,0,7],[0,4,0,0,3,3,0,5]])
        self.batch = self.images,headers,positions,labels
        self.selected = torch.tensor([3,4,1])

    def test_select_with_empty_tile_and_repeated_cells(self):
        x,h,i,y = select_targets(self.batch,self.selected)
        self.assertEqual(i.tolist(),[[2,0,2],[0,10,0],[0,4,0]])
        torch.testing.assert_close(x,self.images[self.selected])
        torch.testing.assert_close(h,self.batch[1][self.selected])
        torch.testing.assert_close(y,self.batch[3][[0,2,3]])

    def test_identity_if_all_labeled(self):
        for network in self.models:
            for mode in ("target_six","unlabeled_replay"):
                torch.testing.assert_close(loss(deepcopy(network),self.batch,torch.arange(5),mode),
                                           loss_for(deepcopy(network),self.batch),rtol=0,atol=0)

    def test_ignore_source_labels_and_heatmap(self):
        poisoned = self.batch[-1].clone()
        poisoned[[1,4]] = 9999
        for network in self.models:
            for mode in ("target_six","unlabeled_replay"):
                original = loss(deepcopy(network),self.batch,self.selected,mode)
                changed = loss(deepcopy(network),(*self.batch[:3],poisoned),self.selected,mode)
                torch.testing.assert_close(original,changed,rtol=0,atol=0)
            # With frozen normalization the extra images must have no effect.
            network.eval()
            torch.testing.assert_close(loss(network,self.batch,self.selected,"target_six"),
                                       loss(network,self.batch,self.selected,"unlabeled_replay"),
                                       atol=2e-5,rtol=1e-5)

    def test_source_pixels_only_affect_the_mixed_normalization_run(self):
        for network in self.models:
            for mode in ("target_six","unlabeled_replay"):
                x = self.images.clone().requires_grad_()
                value = loss(deepcopy(network), (x,*self.batch[1:]),self.selected,mode)
                grad = torch.autograd.grad(value,x)[0]
                self.assertEqual(bool(grad[[0,2]].abs().sum()>0),mode=="unlabeled_replay")
                self.assertTrue(grad[self.selected].abs().sum()>0)


if __name__ == "__main__":
    unittest.main()
