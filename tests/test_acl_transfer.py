"""Unit checks for ACL transfer; no training or GPU required."""
from pathlib import Path
import sys,unittest
from collections import Counter
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from acl_cohorts import GS,OL,KO,MU,DE
from acl_transfer import Independent,EventNet,score,plan,token

class ACLTests(unittest.TestCase):
    def test_joint_pitch_control(self):
        torch.manual_seed(40)
        g=EventNet(phase_film=True,sparse_events=True,pitch_grammar=True,aligned_native=True)
        l=Independent(phase_film=True,sparse_events=True,pitch_grammar=True,aligned_native=True)
        l.load_state_dict(g.state_dict());row=torch.tensor([20]);clef=torch.zeros(1,9)
        key=torch.zeros(1,15);key[:,8]=100;local=torch.full((1,5),.2);gate=torch.zeros(1,1)
        normal=g.pitch_distribution(clef,key,local,gate,row).exp();flat=l.pitch_distribution(clef,key,local,gate,row).exp()
        self.assertTrue(torch.allclose(normal.sum(),torch.tensor(1.)));self.assertTrue(torch.allclose(flat.sum(),torch.tensor(1.)))
        self.assertTrue(torch.allclose(flat,l.pitch_distribution(clef,key.flip(1),local,gate,row).exp()))
        self.assertFalse(torch.allclose(normal,g.pitch_distribution(clef,key.flip(1),local,gate,row).exp()))
        self.assertTrue(torch.allclose(flat,g.pitch_distribution(clef,key,local,gate+1,row).exp()))
    def test_system_matching_before_aggregation(self):
        rows={i:dict(dataset=OL,test=True,page='p1',reference=i) for i in ['a','b']}
        ref={'a':Counter({token('C0@4','1'):1}),'b':Counter({token('D0@4','1'):1})}
        total,p=score(rows,{'a':[[.5,'D0@4','1']],'b':[[.6,'C0@4','1']]},ref.get,.5)
        self.assertEqual(len(p),1);self.assertEqual(total['matches'],0);self.assertEqual(total['predicted'],2)
        self.assertEqual(total['reference'],2);self.assertEqual(total['duration_f1'],100.)
    def test_one_reference_per_kozeluh_page(self):
        rows={i:dict(dataset=KO,test=True,page='p',reference='a') for i in ['a','b']}
        truth=Counter({token('C0@4','1/3'):2})
        c,_=score(rows,{'a':[[.6,'C0@4','1/3']],'b':[[.6,'C0@4','1/3']]},lambda i:truth,.6)
        self.assertEqual(c['reference'],2);self.assertEqual(c['event_f1'],100.)
    def test_empty_and_repetition(self):
        rows={'a':dict(dataset=GS,test=True,page='x',reference='r')};truth=Counter({token('C0@4','1'):1})
        for n in (0,3):
            c,_=score(rows,{'a':[[.6,'B1@3','1']]*n},lambda i:truth,.6)
            self.assertEqual(c['matches'],min(1,n));self.assertEqual(c['predicted'],n);self.assertEqual(c['reference'],1)
    def test_fixed_queue(self):
        jobs=list(plan());self.assertEqual(len(jobs),243);self.assertEqual(len(set(jobs)),len(jobs))
        self.assertEqual(sum(j[-1]=='source' for j in jobs),135)
        for s,n,d,a,stage in jobs:
            if stage!='source':
                self.assertLess(jobs.index((s,n,d,a,'source')),jobs.index((s,n,d,a,stage)))
                self.assertIn(d,(GS,OL,MU));self.assertEqual(n,480)
                self.assertIn((s,n,d,a,'continue'),jobs)
if __name__=='__main__':unittest.main()
