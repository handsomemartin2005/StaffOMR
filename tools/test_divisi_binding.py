"""Small regression checks for spatial scoring and independent dual routes."""
import unittest
from collections import Counter
from score_divisi_binding import match, cases, count


class SpatialTest(unittest.TestCase):
    def test_same_pitch_swap(self):
        gold=[[0,20,64,"60","1","0/0",1],[0,60,64,"60","2","0/1",2]]
        pred=[[0,60,64,"C0@4","1"],[0,20,64,"C0@4","2"]]
        self.assertEqual(Counter(x[4] for x in pred),Counter(x[4] for x in gold))
        mapping=match([v[:3] for v in gold],[v[:3] for v in pred])
        self.assertEqual(mapping,{0:1,1:0})
        c=count(gold,pred,mapping,cases(gold,mapping))
        self.assertEqual((c["joint"],c["repeat_swaps"],c["pitch"]),(0,1,2))
        pred[0][4],pred[1][4]=pred[1][4],pred[0][4]
        self.assertEqual(count(gold,pred,mapping,cases(gold,mapping))["joint"],2)

    def test_staff_gate_and_cardinality(self):
        self.assertEqual(match([[0,20,64]],[[1,20,64],[0,29,64],[0,20,69]]),{})
        self.assertEqual(match([[0,20,64],[0,21,64]],[[0,20,64]]),{0:0})
        self.assertEqual(match([[0,20,64],[0,27,64]],[[0,20,64],[0,12,68]]),{0:1,1:0})
        self.assertEqual(match([[0,20,64]],[]),{})

    def test_onset_and_rest(self):
        g=[[0,20,64,"60","1","1/2",1],[1,20,64,"62","2","1/2",2]]
        p=[[0,20,64,"C0@4","2"],[1,20,64,"D0@4","1"]]
        m={0:0,1:1}
        result=count(g,p,m,cases(g,m))
        self.assertEqual((result["simul"],result["simul_swaps"],result["repeat"]),(2,1,0))
        p[0][3]="R"
        self.assertEqual(count(g,p,m,cases(g,m))["simul_swaps"],0)

    def test_two_independent_paths(self):
        import torch
        from divisi_same_encoder import ARMS, build
        for arm,n in zip(ARMS,[369698,416402],strict=True):
            net=build(arm).eval()
            self.assertEqual(sum(p.numel() for p in net.parameters()),n)
            self.assertIsNot(net.visual.pitch,net.visual.rhythm)
            calls=[]
            handle=net.event_interaction.register_forward_hook(lambda *args:calls.append(1))
            x=torch.rand(1,1,128,256,device="cuda")
            with torch.no_grad():
                net(x,torch.rand(1,8,384,device="cuda"),native=x,
                    event_indices=torch.tensor([[0,10,20],[0,11,20]],device="cuda"))
            handle.remove()
            self.assertEqual(len(calls),2)


if __name__=="__main__":
    unittest.main()
