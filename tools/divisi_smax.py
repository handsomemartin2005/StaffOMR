"""Divisi header voting with direct maximum cosine similarity."""
import torch
import numpy as np
from torch.nn import functional as F
from acl_ol_memory import descriptor, embed, CLEF_BASES

def retrieve_smax(data,support,targets):
    entries,_=data.training(support)
    examples=[]
    for _,_,im,y in entries:
        valid=y[(y[:,2]==0)&(np.abs(y[:,8])<=7)]
        if not len(valid):continue
        base,key=map(int,valid[np.argmin(valid[:,0]),7:9])
        if base in CLEF_BASES:examples.append((descriptor(im),CLEF_BASES.index(base),key+7))
    assert examples
    ref=torch.tensor(np.stack([e[0] for e in examples]),device='cuda')
    staves=[((i,j),descriptor(im)) for i in targets for (_,j,im,_),_ in data.cache[i]]
    query=torch.tensor(np.stack([q for _,q in staves]),device='cuda')
    def nearest(l,r,col,n):
        a=embed(ref,l,r)
        sim=torch.stack([embed(query,l+s,r+s)@a.T for s in range(-3,4)]).amax(0)
        labels=torch.tensor([e[col] for e in examples],device='cuda')
        vals,ids=sim.topk(5,dim=1)
        probs=((vals*32).softmax(1)[:,:,None]*F.one_hot(labels[ids],n)).sum(1)
        strength=vals[:,:1]
        return probs*strength
    c=nearest(4,33,1,len(CLEF_BASES))
    k=nearest(32,99,2,15)
    return {ij:(c[idx],k[idx]) for idx,(ij,_) in enumerate(staves)}


def header_memory(data, support, targets, hybrid):
    from evaluate_eventnet_dual import HEAD, SEED, KeyNet, read_headers, training_set
    from acl_cohorts import load, sha
    votes = retrieve_smax(data, support, targets)
    if not hybrid:
        return votes
    # Reuse the frozen 500-step CNN+BiGRU reader for this exact support set.
    base = HEAD / str(SEED)
    training = load(base / "training.json")
    assert training["support"] == support
    assert training_set(data, support)[2] == training["used"]
    path = base / "bigru.pt"
    assert sha(path) == training["bigru"]["hash"]
    net = KeyNet().cuda()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    reader = read_headers(net.eval(), data, targets)
    assert reader.keys() == votes.keys()
    return {ij: tuple(.5 * a + .5 * b for a, b in zip(v, reader[ij])) for ij, v in votes.items()}
