"""Small support panels: compare fixed 24-tile all-target adaptation with replay.

Each domain contributes six staff tiles to a batch. A separate source-only
continuation has eight tiles per source. No new examples, no threshold search.
Full inference grid uses only missing cells and previously unseen weights.
"""
import hashlib
import platform
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from acl_cohorts import D, ROOT, OL, GS, DO, KO, load, save, sha
from acl_transfer import Data, score, training_batch, loss_for
from eventnet_dual_panels import SPEC, rows as members
from eventnet_dual_supplement import setup, cache
from run_eventnet_dual import SEED, DEST, stage, verify, build
from evaluate_eventnet_dual import prepare, with_memory, header_memory
from summarize_eventnet_dual import TEST, rows, index, write

OUT = DEST/"replay"
MODELS = ("grammar","dual")
STEPS, BATCH, LR = 120, 24, .00035
# A "bank" of 0 means the original 480 source inputs. Names identify weights.
CELLS = (("source",5), ("target5",0), ("continue",0), ("mixed1",0),
         ("mixed1",1), ("mixed5",0), ("mixed5",5))
DOMAINS = (GS,DO,KO)


def setup_study(data):
    m = data.man
    source = m["folds"][OL]["train"]["480"]
    ids = {0:source,1:m["supports"][OL][str(SEED)][0],5:sum(m["supports"][OL][str(SEED)][:5],[])}
    assert len(ids[1])==4 and len(ids[5])==14 and set(ids[1])<set(ids[5])
    assert Counter(data.rows[i]["dataset"] for i in source)=={d:160 for d in DOMAINS}
    assert all(not data.rows[i]["test"] for i in ids[0]+ids[5])
    for n in (1,5):
        assert len({data.rows[i]["page"] for i in ids[n]})==n
    prior = index(rows(DEST/"matched/training.csv",35),"arm","shots","steps")
    checks = {}
    for a in MODELS:
        for k in (0,1,5):
            r = verify(stage(a,k),a,ids[k],120 if k else 1200,stage(a,0) if k else None)
            assert r["checkpoint"]==prior[a,str(k),str(120 if k else 0)]["checkpoint"]
            assert r["threshold"]==.25 and r["batch"]==BATCH
            if k:
                assert r["lr"]==LR
            checks[a+"/"+str(k)] = r["checkpoint"]
    cfg = dict(driver=sha(Path(__file__)),models=list(MODELS),steps=STEPS,batch=BATCH,lr=LR,
               seed=SEED,implementation=sha(DEST/"supplement/eventnet/protocol.json"),panel=sha(SPEC),
               origin=checks,matched=sha(DEST/"matched/complete.json"),single=sha(DEST/"one_page/complete.json"),
               cells=[list(c) for c in CELLS],domains=list(DOMAINS),target=OL,
               schedule="6 per domain or 8 per source for source-only continuation, replacement sampling",
               primary="single-view VSM using matched support bank. Mixed vs target only at 1 and 5 pages.",
               secondary="source VSM held fixed, compared to no adaptation and equal-step continuation",
               status="exploratory follow-up to one-page loss. Final step only. No test selection.",
               python=platform.python_version(),torch=str(torch.__version__),precision=torch.get_float32_matmul_precision(),
               opencv=cv2.__version__,device=torch.cuda.get_device_name())
    path = OUT/"protocol.json"
    if path.exists():
        assert load(path)==cfg
    else:
        save(path,cfg)
    return ids,sha(path)


class BlockSampling:
    """Supply balanced staff indices only. Delegate every augmentation to the original RNG."""
    def __init__(self,rng,groups):
        self.rng=rng
        self.groups=groups
        self.picked=None

    def integers(self,*args,**kwargs):
        if kwargs.get("size")==BATCH:
            assert self.picked is None and args==(sum(len(v) for v in self.groups),)
            self.picked=np.concatenate([v[self.rng.integers(len(v),size=BATCH//len(self.groups))]
                                        for v in self.groups])
            self.rng.shuffle(self.picked)
            return self.picked
        return self.rng.integers(*args,**kwargs)

    def __getattr__(self,key):
        return getattr(self.rng,key)


class PooledSampling(BlockSampling):
    """Draw the original three source blocks and one target block."""

    def integers(self, *args, **kwargs):
        if kwargs.get("size") != BATCH:
            return self.rng.integers(*args, **kwargs)
        source, target = self.groups
        self.picked = np.concatenate([self.rng.choice(block, size=6)
                                      for block in (source, source, source, target)])
        self.rng.shuffle(self.picked)
        return self.picked


def fit(data, arm, k, ids, protocol, *, origin=None, folder=None, target=None, seed=SEED):
    target = target or OL
    name = "mixed"+str(k) if k else "continue"
    folder = folder or OUT / "models" / arm / name
    origin = origin or stage(arm, 0) / "selected.pt"
    marker = folder/"result.json"
    if not marker.exists():
        folder.mkdir(exist_ok=True,parents=True)
        inputs = ids[0]+(ids[k] if k else [])
        entries,memory = data.training(inputs)
        labels = [data.rows[e[0]]["dataset"] for e in entries]
        if target == OL:
            domains = (*DOMAINS, target) if k else DOMAINS
            groups = [np.flatnonzero(np.array(labels) == domain) for domain in domains]
            expected = {d: BATCH // len(domains) for d in domains}
        else:
            # The DoReMi and Kozeluh runs draw three blocks from the pooled source.
            is_target = np.array(labels) == target
            groups = [np.flatnonzero(~is_target), np.flatnonzero(is_target)]
            expected = {"source": 18, target: 6}
            labels = [target if flag else "source" for flag in is_target]
        assert all(len(g) for g in groups) and len(entries) == sum(map(len, groups))
        net = build(arm, seed)
        ck = torch.load(origin,map_location="cpu",weights_only=True)
        net.load_state_dict(ck["model"])
        threshold = ck["threshold"]
        if target == OL:
            assert threshold == .25
        net.train()
        torch.manual_seed(seed + 10000)
        rng = np.random.default_rng(seed + 10000)
        opt = torch.optim.AdamW(net.parameters(),lr=LR)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=LR/12)
        digest = hashlib.sha256()
        counts,seen,losses = Counter(),set(),[]
        start=time.monotonic()
        for _ in range(STEPS):
            gen = BlockSampling(rng, groups) if target == OL else PooledSampling(rng, groups)
            batch = training_batch(entries,memory,gen,n=BATCH,key_targets=True)
            assert batch[3].numel() and gen.picked is not None
            digest.update(gen.picked.tobytes())
            batch_counts = Counter(labels[j] for j in gen.picked)
            assert batch_counts == expected
            counts.update(batch_counts)
            seen.update(entries[j][0] for j in gen.picked)
            loss = loss_for(net,batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            losses.append(float(loss.detach()))
        assert not k or set(ids[k])<=seen
        assert np.isfinite(losses).all()
        torch.save(dict(model=net.state_dict(),threshold=threshold, step=STEPS),folder/"selected.pt")
        row = dict(arm=arm,mode=name,shots=k,source=len(ids[0]),support=len(inputs)-len(ids[0]),
                   seen_source=len(set(ids[0])&seen),seen_support=len(seen-set(ids[0])),
                   steps=STEPS,batch=BATCH,lr=LR,seed=seed, threshold=threshold,parameters=sum(p.numel() for p in net.parameters()),
                   source_tiles=STEPS*BATCH-counts[target],target_tiles=counts[target],stream=digest.hexdigest(),
                   checkpoint=sha(folder/"selected.pt"),parent=sha(origin),seconds=time.monotonic()-start)
        save(marker,dict(protocol=protocol,training=row,counts=dict(counts),losses=losses))
    meta = load(marker)
    result = meta["training"]
    assert meta["protocol"]==protocol and result["checkpoint"]==sha(folder/"selected.pt")
    assert result["parent"]==sha(origin) and result["seen_support"]==(len(ids[k]) if k else 0)
    print("Trained",arm,name,result["source_tiles"],result["target_tiles"],flush=True)
    return result


def checkpoint(arm,mode):
    if mode in ("source","target5"):
        return stage(arm,0 if mode=="source" else 5)/"selected.pt"
    return OUT/"models"/arm/mode/"selected.pt"


@torch.inference_mode()
def evaluate(data,ids,protocol):
    panels = prepare(data)
    raw = members()
    scores,pages = [],[]
    for part in TEST:
        group = [r for r in raw if r["panel"]==part]
        target = panels.get(part) or cache(data,group)
        normalized = {r["id"]:r for r in group}
        assert set(target)==normalized.keys() and not set(target)&set(ids[0]+ids[5])
        banks = {k:header_memory(data,ids[k],target,False) for k in ids}
        for arm in MODELS:
            for mode,bank in CELLS:
                folder = OUT/"predictions"/part/arm/mode
                dst = folder/(str(bank)+".json")
                done = folder/(str(bank)+"_hash.json")
                ck = checkpoint(arm,mode)
                if not done.exists():
                    net = build(arm,SEED)
                    params = torch.load(ck,map_location="cpu",weights_only=True)
                    net.load_state_dict(params["model"])
                    assert params["threshold"]==.25
                    with patch.object(net,"pitch_distribution",net.pitch_distribution):
                        pred = with_memory(net,data,target,banks[bank],False)[0]
                    save(dst,{i:[e for e in v if e[0]>=.25] for i,v in pred.items()})
                    save(done,dict(protocol=protocol,predictions=sha(dst),checkpoint=sha(ck)))
                    del net
                assert load(done)==dict(protocol=protocol,predictions=sha(dst),checkpoint=sha(ck))
                out = load(dst)
                assert out.keys()==normalized.keys()
                v,units = score(normalized,out,data.gold,.25)
                head = dict(panel=part,arm=arm,mode=mode,bank=bank)
                scores.append(dict(**head,inputs=len(target),pages=len(units),predictions=sha(dst),
                                   checkpoint=sha(ck),**v))
                pages.extend(dict(**head,page=page,**c) for page,c in units.items())
                write(OUT/"scores.csv",scores)
                write(OUT/"pages.csv",pages)
                print(part,arm,mode,bank,round(v["event_f1"],3),flush=True)
        for i in target:
            data.cache.pop(i)
    assert len(scores)==56 and len(pages)==407*14
    save(OUT/"complete.json",dict(protocol=protocol,**{k:sha(OUT/(k+".csv")) for k in ("training","scores","pages")}))
    print("Finished balanced source replay and equal-budget controls.",flush=True)


def run():
    cv2.setNumThreads(1)
    setup()
    data=Data()
    ids,lock=setup_study(data)
    train = [fit(data,arm,k,ids,lock) for k in (0,1,5) for arm in MODELS]
    for k in (0,1,5):
        assert len({r["stream"] for r in train if r["shots"]==k})==1
    write(OUT/"training.csv",train)
    evaluate(data,ids,lock)


if __name__=="__main__":
    run()
