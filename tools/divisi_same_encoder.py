"""Homogeneous dual readouts under the archived OLiMPiC joint-rest protocol."""
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import torch
import eventnet_routing_fit as ref
from eventnet_routing_fit import (transfer, src, support, rp, OL, SEED, THRESHOLD,
                                  JOINT, ROOT, load, save, sha, rows, index, write)
from eventnet_dual import DualEventNet

OUT = ref.DEST / "homogeneous"
ARMS = ("cnn_cnn", "modern_modern")


def build(arm, seed=SEED):
    # Preserve Divisi's shared tensors and the unchanged route exactly.
    # A fresh initialization of the other route gives it independent weights.
    assert arm in ARMS and seed == SEED
    torch.manual_seed(seed)
    net, donor = DualEventNet(), DualEventNet()
    if arm == "cnn_cnn":
        net.visual.pitch = donor.visual.rhythm
    else:
        net.visual.rhythm = donor.visual.pitch
    a, b = net.visual.pitch, net.visual.rhythm
    assert type(a) is type(b)
    assert not set(a.parameters()).intersection(b.parameters())
    assert any(not torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters(),strict=True))
    return net.cuda()


def folder(arm, k=0):
    assert k in (0,5) and arm in ARMS
    return OUT/"models/mixed5"/arm if k else OUT/OL/f"{SEED}_480"/arm/"source"


def init_path(arm, k):
    with patch.object(ref,"folder",folder), patch.object(ref,"OUT",OUT):
        return ref.replay_parent(arm,k)


def train():
    assert __debug__
    cv2.setNumThreads(1)
    from run_eventnet_dual import configure
    configure()
    data = transfer.Data()
    ids, val, extras, _, protocol = src.setup(data)
    assert protocol == load(src.BASE/"trained.json")["protocol"]
    cfg = load(ref.OUT/"protocol.json")
    assert cfg["seed"] == SEED and cfg["threshold"] == THRESHOLD
    assert cfg["precision"] == torch.get_float32_matmul_precision()
    for tag, base in [("source",src.BASE),("mixed5",JOINT)]:
        assert sha(base/"trained.json") == cfg["parents"][tag]
        assert sha(base/"training.csv") == load(base/"trained.json")["training"]
    for name,h in cfg["code"].items():
        assert sha(ROOT/"tools"/(name+".py")) == h, name
    assert sha(support.OUT/"support5.json") == load(support.OUT/"training_protocol.json")["support"]["5"]["hash"]
    anchor = index(rows(JOINT/"training.csv",4),"arm")["dual",]
    prior = index(rows(src.BASE/"training.csv",4),"arm")["dual",]
    assert anchor["parent"] == prior["checkpoint"]
    spec = dict(driver=sha(Path(__file__)), reference=sha(ref.OUT/"protocol.json"),
                reference_driver=sha(Path(ref.__file__)), arms=list(ARMS), seed=SEED,
                torch=str(torch.__version__),opencv=cv2.__version__,threshold=THRESHOLD,
                source_steps=1200,adapt_steps=120,source_stream=prior["stream"],
                mixed_stream=anchor["stream"],mixed_labels=anchor["labels"],
                primary="OLiMPiC fixed 10 pages, 5-page single view. Additional 407 pages and four-view zero shot.",
                selection="One fit per arm, final steps. Same threshold, positions and labels as reference during training.")
    path=OUT/"protocol.json"
    if not path.exists():
        save(path,spec)
    assert load(path)==spec
    lock=sha(path)
    original,memory=data.training(ids)
    entries=src.augment(original,extras)
    assert sum(len(t[3]) for t in entries)==int(prior["locations"])
    def amended(keys):
        assert keys==ids
        return entries,memory
    sources=[]
    for arm in ARMS:
        root=folder(arm)
        with patch.object(transfer,"build",build), patch.object(data,"training",amended):
            transfer.train(data,root,arm,SEED,ids,val,[],1200)
        r=load(root/"result.json")
        assert r["protocol_sha256"]==lock and r["sample_stream"]==prior["stream"]
        assert r["checkpoint"]==sha(root/"selected.pt") and r["train"]==ids and r["validation"]==val
        assert r["selected"]==r["updates"]==1200 and r["seen_inputs"]==480 and not r["targets"]
        sources.append(dict(arm=arm,parameters=r["parameters"],checkpoint=r["checkpoint"],
                            threshold=THRESHOLD,validation_cut=r["threshold"],stream=r["sample_stream"]))
        write(OUT/"sources.csv",sources)
    data.cache.clear()
    items,h,five,n=support.labeled_entries(data,5,True)
    assert n==46 and len(five)==14 and set(ids+val).isdisjoint(five)
    extras.update({i:[] for i in five})
    merged=src.augment(items,extras)
    domains=np.asarray([data.rows[e[0]]["dataset"] for e in merged])
    fits=[]
    for row in sources:
        init=dict(parameters=row["parameters"],baseline=anchor["checkpoint"],
                  stream=anchor["stream"],parent=row["checkpoint"])
        with patch.object(support,"OUT",OUT), patch.object(support,"stage",init_path), patch.object(support,"model",build):
            info=support.fit(row["arm"],"mixed5",merged,h,five,n,domains,lock,init)
        for key in ("labels","stream","steps","threshold","source_tiles","target_tiles","target_rest_draws"):
            assert str(info[key])==anchor[key],key
        fits.append(info)
        write(OUT/"training.csv",fits)
    save(OUT/"trained.json",dict(protocol=lock,sources=sha(OUT/"sources.csv"),training=sha(OUT/"training.csv")))


if __name__=="__main__":
    train()
