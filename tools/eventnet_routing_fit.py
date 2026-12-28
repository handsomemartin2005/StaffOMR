"""Two post-hoc controls for dual readout with joint rest recovery.

One source fit then one 5-page replay fit per arm. Reuse the original
reference and its label streams. No change to any prior experiment.
"""
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import acl_transfer as transfer
import eventnet_source_rest_fit as src
import eventnet_rest_fit as support
from acl_cohorts import ROOT, OL, load, save, sha
from eventnet_attribute_swap import SwappedAttributes
from eventnet_late_mean import LateMean
from eventnet_replay_dev import DEST, SEED, rp
from summarize_eventnet_dual import index, rows, write

OUT = DEST/"routing"
JOINT = DEST/"joint_rests"
ARMS = {"late_mean": LateMean, "swap": SwappedAttributes}
THRESHOLD = .25


def build(arm, seed):
    assert seed == SEED
    torch.manual_seed(seed)
    return ARMS[arm]().cuda()


def folder(arm, k=0):
    assert arm in ARMS and k in (0,5)
    if k == 5:
        return OUT/"models/mixed5"/arm
    return OUT/OL/f"{SEED}_480"/arm/"source"


def replay_parent(arm, k):
    """Keep the reference cut for replay even if the source-only optimum differs."""
    original = folder(arm,k)
    assert k == 0
    if load(original/"result.json")["threshold"] == THRESHOLD:
        return original
    path = OUT/"initialization"/arm/"selected.pt"
    state = torch.load(original/"selected.pt",map_location="cpu",weights_only=True)
    state["threshold"] = THRESHOLD
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        torch.save(state,path)
    torch.testing.assert_close(state,torch.load(path,map_location="cpu",weights_only=True),rtol=0,atol=0)
    return path.parent


def lock(data):
    ids, val, extras, _, source_protocol = src.setup(data)
    parents = {}
    for name, base in (("source",src.BASE), ("mixed5",JOINT)):
        marker = load(base/"trained.json")
        assert marker["training"] == sha(base/"training.csv")
        assert marker["protocol"] == (source_protocol if name == "source" else sha(base/"training_protocol.json"))
        parents[name] = sha(base/"trained.json")
    assert sha(support.OUT/"support5.json") == load(support.OUT/"training_protocol.json")["support"]["5"]["hash"]
    assert sha(support.OUT/"trained.json") == load(JOINT/"training_protocol.json")["target"]
    prior = index(rows(src.BASE/"training.csv",4),"arm")["dual",]
    anchor = index(rows(JOINT/"training.csv",4),"arm")["dual",]
    assert anchor["parent"] == prior["checkpoint"]
    assert int(prior["parameters"]) == 393050
    code = ("eventnet_dual","eventnet_late_mean","eventnet_attribute_swap","eventnet_source_rest_fit",
            "acl_transfer","staff_query_model","eventnet_rest_fit","eventnet_source_replay",
            "eventnet_joint_rests","eventnet_modern","staff_query_data","eventnet_dual_supplement")
    cfg = dict(driver=sha(Path(__file__)), arms=list(ARMS), seed=SEED, hardware=torch.cuda.get_device_name(),
               precision=torch.get_float32_matmul_precision(), torch=str(torch.__version__), opencv=cv2.__version__,
               code={k:sha(ROOT/"tools"/(k+".py")) for k in code}, parents=parents,
               inputs=dict(source=480,validation=19,target=14,pages=5), rest_add=[910,46],
               threshold=THRESHOLD, source_steps=1200, replay_steps=120, batch=24,
               source_stream=prior["stream"], mixed_stream=anchor["stream"], mixed_labels=anchor["labels"],
               primary="Compare the joint 5-page dual against post-SEI mean and swapped roles. "
                       "Single-view VSM on fixed 10 pages, Event F1. Same 393050 parameters, "
                       "two MAHS and two tied SEI paths and the same modern detector design.",
               additional="Full test and separate development panel. Source-only four views on main and full. "
                          "Also retain the alternative view count with the same checkpoints.",
               selection="One final model per setting. Use .25 of the reference for all comparisons. "
                         "Also retain the source validation optimum for audit. No variant selection.",
               scope="Post-hoc following joint label repair results. Unseen works are not claimed.")
    p = OUT/"protocol.json"
    if not p.exists():
        save(p,cfg)
    assert load(p) == cfg
    return ids, val, extras, prior, anchor, sha(p)


def run():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    cv2.setNumThreads(1)
    rp.setup()
    data = transfer.Data()
    ids, val, extras, prior, anchor, protocol = lock(data)
    original, memory = data.training(ids)
    entries = src.augment(original,extras)
    assert sum(len(t[3]) for t in entries) == int(prior["locations"])

    def amended(keys):
        assert keys == ids
        return entries, memory

    results = []
    for arm in ARMS:
        root = folder(arm)
        with patch.object(transfer,"build",build), patch.object(data,"training",amended):
            transfer.train(data,root,arm,SEED,ids,val,[],1200)
        r = load(root/"result.json")
        assert r["protocol_sha256"] == protocol and r["sample_stream"] == prior["stream"]
        assert r["train"] == ids and r["validation"] == val and r["targets"] == []
        assert r["checkpoint"] == sha(root/"selected.pt") and r["parameters"] == 393050
        assert r["updates"] == r["selected"] == 1200 and r["seen_inputs"] == 480
        pred = load(root/"selected_validation.json")
        assert set(pred) == set(val)
        f,t = max((transfer.score(data.rows,pred,data.gold,x)[0]["event_f1"],x) for x in transfer.CUTS)
        assert f == r["curve"][-1]["val_event_f1"] and t == r["threshold"]
        results.append(dict(arm=arm, checkpoint=r["checkpoint"], validation_cut=t,
                            source_validation=f, threshold=THRESHOLD, stream=r["sample_stream"],
                            parameters=r["parameters"], locations=r["locations"],
                            result=sha(root/"result.json")))
        write(OUT/"sources.csv",results)
        print("Source verified",arm,f,t,flush=True)
    # Use a new input cache, as in eventnet_joint_rests.py. Preserve the exact
    # original batch boundaries for the DINOv2 support embeddings.
    data.cache.clear()
    items, h, five, n = support.labeled_entries(data,5,True)
    assert n == 46 and len(five) == 14 and set(ids+val).isdisjoint(five)
    extras.update({i:[] for i in five})
    merged = src.augment(items,extras)
    domains = np.asarray([data.rows[e[0]]["dataset"] for e in merged])
    fits = []
    for row in results:
        arm = row["arm"]
        init = dict(parameters=393050,baseline=anchor["checkpoint"],stream=anchor["stream"],
                    parent=row["checkpoint"])
        with patch.object(support,"OUT",OUT), patch.object(support,"stage",replay_parent), patch.object(support,"model",build):
            info = support.fit(arm,"mixed5",merged,h,five,n,domains,protocol,init)
        for field in ("labels","stream","steps","threshold","source_tiles","target_tiles","target_rest_draws"):
            assert str(info[field]) == anchor[field], field
        fits.append(info)
        write(OUT/"training.csv",fits)
    save(OUT/"trained.json",dict(protocol=protocol,sources=sha(OUT/"sources.csv"),
                                  training=sha(OUT/"training.csv")))
    print("All routing training streams verified",flush=True)


if __name__ == "__main__":
    run()
