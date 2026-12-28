"""Matched five-page exposure controls for EventNet, single-view VSM only.

Use the original replay sampler as a deterministic source of the six target
crops per step. In target_six, only those six reach the network. In
unlabeled_replay, all 24 images enter the network but only the six targets
contribute heatmap or event labels. This keeps cross-batch normalization
effects distinct from full supervision of the 18 source tiles. The ordinary
target-only and source-replay checkpoints are never retrained here.
"""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from acl_cohorts import OL, ROOT, load, save, sha, validate
from eventnet_replay_dev import (
    DEST, MIX, PANELS, SEED, COUNTS, freeze, model, stage, rp, sc, fresh, weight,
)
from summarize_eventnet_dual import EVENT, TEST, rows, numbers, index, total, metrics, write


OUT = DEST / "exposure"
ARMS = ("grammar", "shared", "dual")
MODES = ("target_six", "unlabeled_replay")
ALL = (*PANELS, *TEST)


def select_targets(batch, selected):
    """Map sparse, possibly repeated event positions back to a short batch."""
    x, headers, indices, labels = batch
    inverse = selected.new_full((len(x),), -1)
    inverse[selected] = torch.arange(len(selected), device=selected.device)
    mapped = inverse[indices[0]]
    valid = mapped >= 0
    local = indices[:, valid].clone()
    local[0] = mapped[valid]
    return x[selected], headers[selected], local, labels[valid]


class TargetReadout:
    """Loss adapter. No heat loss or attribute queries on source images."""

    staff_context = False
    sparse_events = True
    pitch_grammar = True
    native_stem = True

    def __init__(self, network, images, headers, selected):
        assert network.sparse_events and network.pitch_grammar and not network.staff_context
        self.network = network
        self.images = images
        self.headers = headers
        self.selected = selected

    def __call__(self, x, h, *, style, event_indices, native):
        assert style is None and native is x and len(h) == len(x) == len(self.selected)
        full = event_indices.clone()
        full[:, 0] = self.selected[event_indices[:, 0]]
        heat, pred, hidden = self.network(self.images, self.headers, native=self.images, event_indices=full)
        return heat[self.selected], pred, hidden


def loss(network, batch, selected, mode):
    assert mode in MODES
    target = select_targets(batch, selected)
    assert target[-1].numel(), "No targets in this draw"
    if mode == "target_six":
        return rp.loss_for(network, target)
    adapter = TargetReadout(network, batch[0], batch[1], selected)
    return rp.loss_for(adapter, target)


def lock(data):
    dev, support, development = freeze(data)
    samples = rp.members()
    groups = {**dev, **{p: [r for r in samples if r["panel"] == p] for p in TEST}}
    examples = [v for group in groups.values() for v in group]
    assert len({r["id"] for r in examples}) == len(examples) == 2931
    assert not {r["work"] for r in examples} & {data.rows[i]["work"] for i in support}
    base = data.man["folds"][OL]["train"]["480"]
    assert Counter(data.rows[i]["dataset"] for i in base) == {domain:160 for domain in rp.DOMAINS}
    parents = index(rows(MIX / "training.csv",20), "arm","shots")
    replay = {}
    for arm in ARMS:
        row = parents[arm,"5"]
        assert row["parent"] == sha(stage(arm,0)/"selected.pt")
        assert row["stream"] == parents["dual","5"]["stream"]
        assert row["checkpoint"] == sha(weight(arm,"mixed"))
        previous = load(weight(arm,"mixed").parent/"result.json")
        assert row["stream"] == previous["training"]["stream"]
        replay[arm] = dict(source=row["parent"], mixed=row["checkpoint"], stream=row["stream"],
                           loss_on_first_mixed_draw=previous["losses"][0])
    cfg = dict(driver=sha(Path(__file__)), seed=SEED, arms=list(ARMS), modes=list(MODES),
               parents=replay, dev_protocol=development, support=support, panels=list(ALL),
               replay_complete=sha(MIX/"complete.json"), threshold=.25, views=[0],
               steps=rp.STEPS, learning_rate=rp.LR, source_per_step=18, target_per_step=6,
               primary="Five-page replay vs six target tiles only, dual, Event-F1 on the fixed ten pages.",
               diagnostic="Unlabeled source images retain normalization effects. Same target-event loss only.",
               secondary="Separate 375 dev pages and 407 test pages. Include matched CNN and shared controls.",
               selection="Post-hoc. All arms once, last step only. No retuning, no checkpoint selection.",
               code={f:sha(ROOT/"tools"/(f+".py")) for f in (
                   "staff_query_model", "acl_transfer", "eventnet_dual", "eventnet_source_replay",
                   "eventnet_dual_control", "eventnet_replay_dev", "eventnet_replay_controls",
                   "score_eventnet_budgets", "evaluate_eventnet_dual")},
               torch=str(torch.__version__), cv2=cv2.__version__, gpu=torch.cuda.get_device_name(),
               precision=torch.get_float32_matmul_precision())
    assert rp.STEPS == 120 and rp.BATCH == 24 and rp.LR == .00035
    path = OUT/"protocol.json"
    if path.exists():
        assert cfg == load(path), "Protocol drift"
    else:
        save(path,cfg)
    return groups, support, base, replay, sha(path)


def fit(arm, mode, entries, headers, domains, support, parent, protocol):
    folder = OUT/mode/arm
    path = folder/"selected.pt"
    marker = folder/"result.json"
    if not marker.exists():
        folder.mkdir(parents=True,exist_ok=True)
        net = model(arm, SEED)
        ck = torch.load(stage(arm,0)/"selected.pt", weights_only=True, map_location="cpu")
        assert ck["threshold"] == .25
        net.load_state_dict(ck["model"])
        net.train()
        rng = np.random.default_rng(SEED+10000)
        torch.manual_seed(SEED+10000)
        opt = torch.optim.AdamW(net.parameters(), lr=rp.LR)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,rp.STEPS,eta_min=rp.LR/12)
        groups = [np.flatnonzero(domains==d) for d in (*rp.DOMAINS, OL)]
        stream, pixels = hashlib.sha256(), hashlib.sha256()
        seen, losses = set(), []
        for step in range(rp.STEPS):
            gen = rp.BlockSampling(rng,groups)
            batch = rp.training_batch(entries,headers,gen,n=rp.BATCH,key_targets=True)
            stream.update(gen.picked.tobytes())
            selected = np.flatnonzero(domains[gen.picked] == OL)
            assert len(selected) == 6
            seen.update(entries[i][0] for i in gen.picked[selected])
            selected = torch.as_tensor(selected, device=batch[0].device, dtype=torch.long)
            for part in select_targets(batch,selected):
                pixels.update(part.detach().cpu().numpy().tobytes())
            if step == 0:
                # Verify the first draw against the archived model and loss.
                # Restore all buffers including BN stats before doing any updates.
                with torch.no_grad():
                    anchor = float(rp.loss_for(net,batch))
                assert abs(anchor - parent["loss_on_first_mixed_draw"]) < 1e-5, (arm, anchor, parent)
                net.load_state_dict(ck["model"])
            result = loss(net,batch,selected,mode)
            opt.zero_grad(set_to_none=True)
            result.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            losses.append(float(result.detach()))
        assert stream.hexdigest() == parent["stream"] and seen == set(support)
        assert len(losses)==120 and np.isfinite(losses).all()
        torch.save(dict(model=net.state_dict(),threshold=.25,step=120),path)
        row = dict(arm=arm, mode=mode, shots=5, steps=120, seed=SEED, threshold=.25, lr=rp.LR,
                   support=len(seen), target_tiles=720, source_tiles=2160 if mode==MODES[1] else 0,
                   labeled_source_tiles=0, stream=stream.hexdigest(), target_digest=pixels.hexdigest(),
                   parent=parent["source"], checkpoint=sha(path), first_draw_loss=anchor,
                   parameters=sum(p.numel() for p in net.parameters()))
        save(marker,dict(protocol=protocol,training=row,losses=losses))
    info = load(marker)
    r = info["training"]
    assert info["protocol"] == protocol and sha(path)==r["checkpoint"]
    assert r["parent"]==parent["source"] and r["stream"]==parent["stream"]
    print("Verified fit",arm,mode,r["target_digest"][:12],flush=True)
    return r

@torch.inference_mode()
def evaluate(data, groups, support, training, protocol):
    scores, pages = [], []
    prepared = {}
    for panel in ALL:
        if panel == "main":
            prepared = rp.prepare(data)
        group = {r["id"]:r for r in groups[panel]}
        for i, r in group.items():
            validate(r)
            sc.R[i] = r
            assert sha((ROOT/r["reference"]).with_suffix(".lmx")) == r["lmx_sha256"]
        ids = prepared.get(panel) or rp.cache(data,groups[panel])
        assert set(ids)==group.keys()
        bank = rp.header_memory(data,support,ids,False)
        for row in training:
            arm,mode = row["arm"],row["mode"]
            head = dict(arm=arm,mode=mode,panel=panel)
            dest = OUT/mode/arm
            path = dest/(panel+".json")
            marker = dest/(panel+".counts.json")
            if not marker.exists():
                net = model(arm,SEED)
                ck = torch.load(dest/"selected.pt",map_location="cpu",weights_only=True)
                net.load_state_dict(ck["model"])
                assert ck["threshold"]==.25 and ck["step"]==120
                raw = rp.with_memory(net,data,ids,bank,False)[0]
                pred = {i:[e for e in notes if e[0]>=.25] for i,notes in raw.items()}
                del net
                assert pred.keys()==group.keys()
                systems,issues = fresh(pred,.25,group)
                assert not issues,issues[:3]
                counts = defaultdict(Counter)
                for i,v in systems.items():
                    counts[group[i]["page"]].update(v)
                counts = {i:numbers(v,COUNTS) for i,v in counts.items()}
                _,reference = rp.score(group,pred,data.gold,.25)
                assert counts.keys()==reference.keys()
                assert all(numbers(reference[i],EVENT)==numbers(c,EVENT) for i,c in counts.items())
                save(path,pred)
                save(marker,dict(protocol=protocol, checkpoint=row["checkpoint"],
                                 predictions=sha(path), counts=counts))
            record = load(marker)
            assert record["protocol"]==protocol and record["checkpoint"]==row["checkpoint"]
            assert record["predictions"]==sha(path)
            counts = record["counts"]
            assert counts.keys()=={r["page"] for r in group.values()}
            c = total(counts.values(),COUNTS)
            assert c["inputs"]==len(ids)
            pages.extend(dict(**head,page=i,**v,**metrics(v)) for i,v in counts.items())
            scores.append(dict(**head,pages=len(counts),checkpoint=row["checkpoint"],
                               predictions=record["predictions"],**c,**metrics(c)))
            write(OUT/"pages.csv",pages)
            write(OUT/"scores.csv",scores)
            print(len(scores),"/ 42",panel,mode,arm,round(metrics(c)["event_f1"],4),flush=True)
        for i in ids:
            data.cache.pop(i)
    assert len(scores)==42 and len(pages)==4692
    save(OUT/"complete.json",dict(protocol=protocol,**{f:sha(OUT/(f+".csv"))
                                 for f in ("training","scores","pages")}))


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    cv2.setNumThreads(1)
    rp.setup()
    data = rp.Data()
    groups,support,source,parents,protocol = lock(data)
    entries,headers = data.training(source+support)
    domains = np.array([data.rows[e[0]]["dataset"] for e in entries])
    training = [fit(a,m,entries,headers,domains,support,parents[a],protocol) for m in MODES for a in ARMS]
    assert len({r["target_digest"] for r in training}) == 1
    write(OUT/"training.csv",training)
    evaluate(data,groups,support,training,protocol)


if __name__=="__main__":
    main()
