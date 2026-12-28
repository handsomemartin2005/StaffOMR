"""Confidence-gated HVSM. Each entry is a (clef, key) pair of vote vectors.

Retrieval votes already include a similarity factor, so never normalize away
small total mass before estimating their reliability. All gates are fixed.
"""
from collections import defaultdict
import torch

ARMS = ('mean', 'sum', 'split', 'gate', 'sum_system', 'gate_system', 'gate_page')


def margin(x):
    best = x.topk(2, dim=-1).values
    return (best[..., :1] - best[..., 1:]).clamp(0, 1)


def gated_vote(memory, reader):
    """Weak or contradictory evidence should have less influence on EventNet."""
    a, b = margin(memory), margin(reader)
    agreement = (memory.argmax(-1, keepdim=True) == reader.argmax(-1, keepdim=True))
    # A decisive branch can act alone. If both are confident and agree, add
    # their evidence. Two uniform distributions yield no correction.
    total = (a + b).clamp_min(1e-8)
    scale = torch.where(agreement, a + b, torch.maximum(a, b))
    return (a * memory + b * reader) * (scale / total)


def share_keys(votes, groups):
    """Softly borrow key evidence from *other* staves. Never share clefs."""
    buckets = defaultdict(list)
    for staff in votes:
        buckets[groups[staff]].append(staff)
    result = dict(votes)
    for staves in buckets.values():
        if len(staves) < 2:
            continue
        keys = torch.stack([votes[s][1] for s in staves])
        # Leave one out. Discount peers with diffuse key evidence.
        w = margin(keys / 2)
        peers = ((w * keys).sum(0) - w * keys) / (w.sum(0) - w).clamp_min(1e-6)
        reliable = margin(peers / 2)
        # Protect a strong local key change. Confident disagreement from
        # both sides should not erase a local key signature.
        different = keys.argmax(-1, keepdim=True) != peers.argmax(-1, keepdim=True)
        alpha = reliable * torch.where(different, (1 - w).square(), 1 - 0.5*w)
        blended = keys.lerp(peers, alpha)
        for staff, key in zip(staves, blended):
            result[staff] = votes[staff][0], key
    return result


def fuse(memory, reader, arm, pages=None):
    if arm not in ARMS or memory.keys() != reader.keys():
        raise ValueError('Unknown arm or mismatched staff IDs')
    result = {}
    for staff, (c, k) in memory.items():
        r, q = reader[staff]
        if arm.startswith('gate'):
            result[staff] = gated_vote(c, r), gated_vote(k, q)
        else:
            result[staff] = ((c + r) / (2 if arm in ('mean', 'split') else 1),
                             (k + q) / (2 if arm == 'mean' else 1))
    if arm.endswith('_system'):
        return share_keys(result, {s: s[0] for s in memory})
    if arm.endswith('_page'):
        return share_keys(result, {s: pages[s[0]] for s in memory})
    return result
