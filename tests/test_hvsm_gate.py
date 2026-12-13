from pathlib import Path
import sys
import torch
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from hvsm_gate import gated_vote, fuse, share_keys


def test_gate_strength_and_abstention():
    strong = torch.tensor([0., 1., 0.])
    weak = torch.tensor([.25, .25, .25])
    assert torch.equal(gated_vote(weak, weak), torch.zeros_like(weak))
    assert torch.equal(gated_vote(strong, weak), strong)
    assert torch.equal(gated_vote(weak, strong), strong)
    assert torch.equal(gated_vote(strong, strong), 2*strong)
    assert torch.allclose(gated_vote(strong, strong.roll(1)), torch.tensor([0., .5, .5]))


def test_clef_and_key_have_independent_reliability():
    c, k = torch.eye(2)
    z = torch.zeros(2)
    out = fuse({('a',0):(c,z)}, {('a',0):(z,k)}, 'gate')
    assert torch.equal(out['a',0][0],c)
    assert torch.equal(out['a',0][1],k)


def test_fixed_controls_and_split():
    c, k = torch.eye(2)
    v = {('a',0):(c,k)}
    for arm, a, b in [('mean',1,1),('sum',2,2),('split',1,2)]:
        out = fuse(v,v,arm)['a',0]
        assert torch.equal(out[0],a*c) and torch.equal(out[1],b*k)
    with pytest.raises(ValueError):
        fuse(v,{},'gate')


def test_system_sharing_preserves_clefs_and_does_not_cross_systems():
    c, k = torch.eye(2)
    z = torch.zeros(2)
    v = {('a',0):(c,k), ('a',1):(k,z), ('b',0):(c,z)}
    out = fuse(v,v,'gate_system')
    assert torch.equal(out['a',1][0],2*k)
    assert torch.equal(out['a',1][1],2*k)
    assert torch.equal(out['b',0][1],z)
    assert torch.equal(v['a',1][1],z)


def test_confident_key_change_and_page_isolation():
    x, y = torch.eye(2)
    z = torch.zeros(2)
    v = {('a',0):(x,x), ('b',0):(y,y), ('c',0):(x,z)}
    out = fuse(v,v,'gate_page',{'a':1, 'b':1, 'c':2})
    for i in v:
        assert torch.equal(out[i][1], 2*v[i][1])


def test_uniform_neighbors_leave_local_vote_intact():
    x,y = torch.eye(2)
    u = torch.ones(2)/2
    votes = {0:(x,x), 1:(y,u), 2:(x,u)}
    assert torch.allclose(share_keys(votes,[0,0,0])[0][1],x)
