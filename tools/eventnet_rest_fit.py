"""Match original EventNet training with extra rest labels on the same support.

Uses the unmodified ACL optimizer, loss, sampling, architectures and thresholds.
No labels are added to the source pretraining data or to the VSM lookup.
"""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from acl_cohorts import D, OL, ROOT, load, save, sha
from eventnet_replay_dev import DEST, MIX, SEED, model, rp, stage
from eventnet_rest_support import LABELS, OUT as INPUT, SIZES
from summarize_eventnet_dual import rows, index, write


OUT = DEST/"rest_repair"
ARMS = ["grammar", "grammar_modern", "shared", "dual", "swap"]
RECIPES = {"mixed5":(5,120,ARMS), "target5":(5,120,["grammar","shared","dual"]),
           "target50":(50,720,ARMS[:4])}
MIN_SHAPE = .80


def vector(im, x, y, typ):
    """Suppress staff lines and compare the central shape at fixed line spacing."""
    crop = cv2.getRectSubPix(im,(20,32),(float(x),float(y))).astype("f")/255
    lines = cv2.morphologyEx(crop,cv2.MORPH_OPEN,np.ones((1,13),np.uint8))
    glyph = np.maximum(crop-lines,0)
    h = {2:12,3:9,4:15,5:5}[typ]
    glyph = glyph[16-h:16+h,3:17]
    return glyph/max(1e-7,np.linalg.norm(glyph))


def support_labels(manifest, k):
    """Build each budget's templates from that support only, excluding the query."""
    support = sum(manifest["supports"][OL][str(SEED)][:k],[])
    protocol = load(INPUT/"protocol.json")
    assert [r["id"] for r in protocol["systems"] if r["order"]<=k]==support
    assert len(support)==SIZES[k] and len({manifest["rows"][i]["work"] for i in support})==k
    labels = load(LABELS)
    shapes, accepted, audit = defaultdict(list), {i:[] for i in support}, []
    for i in support:
        row = manifest["rows"][i]
        assert row["dataset"]==OL and row["split"]=="support" and not row["test"]
        path = ROOT/row["cache"]
        assert sha(path)==row["cache_sha256"]
        with np.load(path) as source:
            for n,label in enumerate(labels[i]):
                j,x,y,rest,typ,dots,ratio,alter,base,key,grace = label
                assert (rest,alter,base,key,grace)==(1,-1,-1,99,0)
                image = source["im"+str(j)]
                assert len(source["labels"+str(j)]) and 0<=x<image.shape[1] and 2<=y<125
                shapes[typ].append((i,n,label,vector(image,x,y,typ)))
    for typ,blocks in sorted(shapes.items()):
        total = np.stack([t[3] for t in blocks]).sum(axis=0)
        for i,n,label,patch in blocks:
            peers = total-patch
            similarity = float((peers*patch).sum()/max(1e-7,np.linalg.norm(peers)))
            keep = similarity>=MIN_SHAPE
            audit.append(dict(pages=k,id=i,position=n,typ=typ,similarity=similarity,keep=int(keep)))
            if keep:
                accepted[i].append(label)
    return support,accepted,audit


def prepare():
    meta = load(INPUT/"complete.json")
    assert meta["protocol"]==sha(INPUT/"protocol.json") and meta["labels"]==sha(LABELS)
    protocol = load(INPUT/"protocol.json")
    assert protocol["driver"]==sha(ROOT/"tools/eventnet_rest_support.py")
    assert protocol["align"]==sha(ROOT/"tools/align_source_rests.py")
    assert protocol["support_manifest"]==sha(D/"manifest.json")
    assert meta["counts"]==sha(INPUT/"counts.csv") and meta["audit"]==sha(INPUT/"audit.csv")
    manifest = load(D/"manifest.json")
    summary, records, configs = [], [], {}
    for row in rows(INPUT/"counts.csv",5):
        k = int(row["pages"])
        if k not in (5,50):
            continue
        support,accepted,audit = support_labels(manifest,k)
        n = sum(map(len,accepted.values()))
        assert len(audit)==int(row["aligned"]) and n==sum(r["keep"] for r in audit)
        summary.append({**row,"shape_rejected":len(audit)-n,"used":n,"still_unlocated":int(row["rests"])-n})
        records.extend(audit)
        path = OUT/("support"+str(k)+".json")
        if not path.exists():
            save(path,accepted)
        assert load(path)==accepted
        configs[str(k)] = dict(accepted=n, systems=len(support), hash=sha(path))
    assert len(summary)==2 and configs["5"]["accepted"]==46
    write(OUT/"support_counts.csv",summary)
    write(OUT/"shape_audit.csv",records)
    print("Rest support",summary,flush=True)
    return configs


def protocol():
    cfg = prepare()
    matched = index(rows(DEST/"matched/training.csv",35),"arm","shots","steps")
    mixed = index(rows(MIX/"training.csv",20),"arm","shots")
    anchors = {}
    for recipe, (k,steps,arms) in RECIPES.items():
        for a in arms:
            parent = matched[a,"0","0"]["checkpoint"]
            assert parent==sha(stage(a,0)/"selected.pt")
            old = mixed[a,"5"] if recipe=="mixed5" else matched[a,str(k),str(steps)]
            assert float(old["threshold"])==.25 and old["seed"]==str(SEED)
            anchors[recipe+"/"+a] = dict(parent=parent, baseline=old["checkpoint"],
                                           stream=old["stream"], parameters=int(old["parameters"]))
    cfg = dict(driver=sha(Path(__file__)), support=cfg, recovery=sha(INPUT/"complete.json"),
               seed=SEED, threshold=.25, shape_cut=MIN_SHAPE, lr=.00035, batch=24, anchors=anchors,
               matched=sha(DEST/"matched/complete.json"), replay=sha(MIX/"complete.json"),
               hardware=torch.cuda.get_device_name(), torch=str(torch.__version__), opencv=cv2.__version__,
               precision=torch.get_float32_matmul_precision(),
               design="Post-hoc support-label repair. No target distribution estimates at inference. "
                      "Last step only, no tuning or replacing any earlier endpoint.",
               primary="Mixed5 single VSM, dual with vs without recovered rests, fixed ten Event-F1. "
                       "Compare to identically repaired CNN, mean, modern and swapped.",
               diagnostic="Four views with same five pages. Target-only matched five/single and "
                          "50/HVSM4 with and without frozen RhythmContext. All dev and test separately.",
               code={f:sha(ROOT/"tools"/(f+".py")) for f in (
                   "eventnet_dual","eventnet_source_replay","eventnet_dual_control","eventnet_rest_support",
                   "eventnet_attribute_swap","staff_query_model","acl_transfer","eventnet_replay_controls")})
    path = OUT/"training_protocol.json"
    if not path.exists():
        save(path,cfg)
    assert load(path)==cfg, "Training protocol changed"
    return cfg,sha(path)


def labeled_entries(data, k, mixed):
    ids = sum(data.man["supports"][OL][str(SEED)][:k],[])
    base = data.man["folds"][OL]["train"]["480"] if mixed else []
    labels = load(OUT/("support"+str(k)+".json"))
    assert set(labels)==set(ids) and not set(labels)&set(base)
    plain, headers = data.training(base+ids)
    updated = []
    extra = 0
    for i,j,im,y in plain:
        add = [r[1:] for r in labels.get(i,[]) if r[0]==j]
        if add:
            assert i in ids and not np.any(y[:,2])
            extra += len(add)
            y = np.concatenate((y,np.asarray(add,dtype=y.dtype)),axis=0)
        updated.append((i,j,im,y))
    assert extra==sum(len(v) for v in labels.values()) and extra>0
    return updated, headers, ids, extra

class Draw:
    """Record the unchanged target-only choice of training strips."""
    def __init__(self,rng):
        self.rng = rng
        self.picked = None

    def integers(self,*args,**kwargs):
        out = self.rng.integers(*args,**kwargs)
        if kwargs.get("size")==24:
            assert self.picked is None
            self.picked = out
        return out

    def __getattr__(self,k):
        return getattr(self.rng,k)


def fit(arm,recipe,entries,headers,ids,extra,domains,lock,anchor):
    k,steps,_ = RECIPES[recipe]
    mixed = recipe=="mixed5"
    folder = OUT/"models"/recipe/arm
    path,marker = folder/"selected.pt",folder/"result.json"
    if not marker.exists():
        folder.mkdir(parents=True,exist_ok=True)
        net = model(arm,SEED)
        state = torch.load(stage(arm,0)/"selected.pt",weights_only=True,map_location="cpu")
        net.load_state_dict(state["model"])
        assert state["threshold"]==.25 and sum(p.numel() for p in net.parameters())==anchor["parameters"]
        net.train()
        torch.manual_seed(SEED+10000)
        rng = np.random.default_rng(SEED+10000)
        opt = torch.optim.AdamW(net.parameters(),lr=rp.LR)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=rp.LR/12)
        groups = [np.flatnonzero(domains==d) for d in (*rp.DOMAINS,OL)]
        stream = hashlib.sha256()
        label_stream = hashlib.sha256()
        losses,seen,hits = [], set(), 0
        for _ in range(steps):
            gen = rp.BlockSampling(rng,groups) if mixed else Draw(rng)
            batch = rp.training_batch(entries,headers,gen,n=24,key_targets=True)
            assert batch[3].numel()
            target = domains[gen.picked]==OL
            assert sum(target)==(6 if mixed else 24)
            seen.update(entries[i][0] for i in gen.picked[target])
            stream.update(gen.picked.tobytes())
            idx = batch[2].cpu().numpy()
            attrs = batch[3].cpu().numpy()
            selected = target[idx[0]] & (attrs[:,0]==1)
            assert np.all(attrs[selected][:,[4,5,7]]==-1)
            hits += int(selected.sum())
            label_stream.update(idx.tobytes())
            label_stream.update(attrs.tobytes())
            loss = rp.loss_for(net,batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            losses.append(float(loss.detach()))
        assert seen==set(ids) and np.isfinite(losses).all() and hits>0
        assert stream.hexdigest()==anchor["stream"], (recipe,arm,stream.hexdigest(),anchor)
        torch.save(dict(model=net.state_dict(),threshold=.25,step=steps),path)
        info = dict(arm=arm,recipe=recipe,shots=k,steps=steps,support=len(ids),threshold=.25,
                    recovered=extra,target_rest_draws=hits,stream=stream.hexdigest(),labels=label_stream.hexdigest(),
                    checkpoint=sha(path),parent=anchor["parent"],original=anchor["baseline"],
                    source_tiles=2160 if mixed else 0, target_tiles=steps*(6 if mixed else 24))
        save(marker,dict(protocol=lock,info=info,losses=losses))
    meta = load(marker)
    info = meta["info"]
    assert meta["protocol"]==lock and len(meta["losses"])==steps
    assert info["checkpoint"]==sha(path) and info["stream"]==anchor["stream"]
    assert info["parent"]==anchor["parent"] and info["original"]==anchor["baseline"]
    assert info["recovered"]==extra and info["labels"]
    print("Verified rest-label fit",recipe,arm,info["target_rest_draws"],info["labels"][:12],flush=True)
    return info


def train():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    cv2.setNumThreads(1)
    rp.setup()
    cfg,lock = protocol()
    data = rp.Data()
    results = []
    for recipe,(k,steps,arms) in RECIPES.items():
        entries,h,ids,n = labeled_entries(data,k,recipe=="mixed5")
        domains = np.array([data.rows[e[0]]["dataset"] for e in entries])
        block = [fit(a,recipe,entries,h,ids,n,domains,lock,cfg["anchors"][recipe+"/"+a]) for a in arms]
        assert len({r["labels"] for r in block})==1
        results.extend(block)
        write(OUT/"training.csv",results)
    assert len(results)==12
    save(OUT/"trained.json",dict(protocol=lock,training=sha(OUT/"training.csv"),
                                 support=sha(OUT/"support_counts.csv"),shapes=sha(OUT/"shape_audit.csv")))


if __name__=="__main__":
    train()
