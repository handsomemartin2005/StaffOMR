"""Use the existing non-OLiMPiC replay sampler and the archived GS readout."""
from divisi_center_runner import execute,cs
import numpy as np
import argparse,torch
from pathlib import Path

class Draw:
    def __init__(self,rng,groups):
        self.rng=rng
        self.groups=groups
        assert len(groups)==4 and np.array_equal(groups[0],groups[1]) and np.array_equal(groups[0],groups[2])
    def integers(self,*args,**kw):
        if kw.get('size')==24:
            assert args==(len(self.groups[0])+len(self.groups[3]),)
            z=np.concatenate([self.rng.choice(b,size=6) for b in self.groups])
            self.rng.shuffle(z)
            assert np.isin(z,self.groups[3]).sum()==6
            draws.append(z.tolist())
            return z
        return self.rng.integers(*args,**kw)
    def __getattr__(self,key):return getattr(self.rng,key)

orig=cs.model_for
def checked_readout(ds,k,kind,det):
    if not k:return orig(ds,k,kind,det)
    reference=cs.load(folder/'result.json')
    assert reference['support']==sum(cs.PLAN[ds]['groups'][:5],[])
    if draws:
        assert len(draws)==120 and draws==reference['stream']
        cs.save(dest/'replay.json',dict(driver=cs.sha(Path(__file__)),stream=draws,reference=cs.sha(folder/'result.json')))
    else:
        assert cs.load(dest/'replay.json')['stream']==reference['stream']
    if ds!=cs.GS:return orig(ds,k,kind,det)
    ck=folder/'adapt.pt'
    m=cs.CenterSwap()
    m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
    m.detector=det
    m.kind=kind
    m.attachment_hash=cs.sha(ck)
    return m.cuda().eval()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=[cs.DO,cs.KO,cs.GS])
    ds=ap.parse_args().dataset
    folder=(cs.BUDGET if ds!=cs.GS else cs.O/'acl_cross_01a2b129/matched')/ds/'5/dual'
    dest=cs.OUT/'yolo'/ds
    draws=[]
    cs.BlockSampling=Draw
    cs.model_for=checked_readout
    execute('yolo',ds)
