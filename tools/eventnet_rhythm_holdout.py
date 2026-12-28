"""Last 120 development pages of the 30 previously sampled works.

This is a page-level replication only. Work IDs are intentionally shared
with dev30. The other 70 development works are not evaluated here.
"""
from pathlib import Path

import cv2
import torch

from acl_cohorts import D, OL, ROOT, load, pixels, save, sha
from acl_transfer import Data
from check_works import signatures
from evaluate_eventnet_dual import header_memory, with_memory
from eventnet_dual_control import build
from eventnet_dual_dev import CORPUS, DEV, MODELS, OUT, SEED
from eventnet_dual_rhythm import LocalRhythm, MODEL, PROTOCOL, eligible, example, revise
from eventnet_dual_supplement import cache, setup
from run_eventnet_dual import stage, verify

SPEC = OUT/"dev120/manifest.json"


def prepare():
    dev = load(DEV)
    original = load(D/"manifest.json")
    train = original["folds"][OL]
    used = train["train"]["480"] + train["val"] + dev["support"]
    catalog, excerpts, images = set(),set(),set()
    for i in used:
        r = original["rows"][i]
        a,b = signatures(r)
        catalog.update(a)
        excerpts.update(b)
        images.add(r["pixels"])
    other = dev["dev30"] + dev["dev70"]
    known = {r["image"] for r in other}
    works = {r["work"] for r in dev["dev30"]}
    assert not {original["rows"][i]["work"] for i in dev["support"]} & works
    split = CORPUS/"samples.dev.txt"
    assert sha(split)==dev["split"]
    extra = []
    for stem in split.read_text().split():
        pic, xml = [CORPUS/(stem+ext) for ext in (".png", ".musicxml")]
        path = pic.relative_to(ROOT).as_posix()
        if path in known:
            continue
        r = dict(id=stem.replace("/","_"), image=path, reference=xml.relative_to(ROOT).as_posix(),
                 image_sha256=sha(pic),reference_sha256=sha(xml),lmx_sha256=sha(xml.with_suffix(".lmx")),
                 work=stem.split("/")[1], page=stem.rsplit("-s",1)[0],dataset=OL,panel="dev120",test=True)
        a,b = signatures(r)
        assert not a & catalog and not b & excerpts and pixels(pic) not in images
        extra.append(r)
    assert len(extra)==456 and {r["work"] for r in extra}==works
    assert len({r["page"] for r in extra})==120
    assert len({r["page"] for r in other + extra})==375
    assert len({r["id"] for r in other + extra})==1438
    meta = dict(driver=sha(Path(__file__)), dev=sha(DEV), rows=extra, rhythm=sha(PROTOCOL),
                checkpoint=sha(MODEL), decision=sha(ROOT/"tools/diagnose_eventnet_rhythm.py"))
    if SPEC.exists():
        assert load(SPEC)==meta
    else:
        save(SPEC,meta)
    return extra,dev["support"]


@torch.inference_mode()
def inspect(net, choices, data):
    crops, edits, ids = [],[],[]
    for i,group in choices.items():
        for (_,j,im,_),_ in data.cache[i]:
            events = [(e[4],e[5],e[-1]) for e in group if e[3]==j]
            for n,e in enumerate(group):
                if e[3]==j and eligible(e[-1]):
                    crops.append(example(im,events,(e[4],e[5],e[-1])))
                    ids.append((i,n))
    assert len(ids)==sum(eligible(e[-1]) for g in choices.values() for e in g)
    import numpy as np
    for n in range(0,len(crops),128):
        x,spacing,y = [torch.as_tensor(np.stack(v),device="cuda") for v in zip(*crops[n:n+128])]
        scores = net(x[:,None].float()/255,spacing,y)[0].sigmoid().tolist()
        for (i,k),score in zip(ids[n:n+128],scores,strict=True):
            e = choices[i][k]
            new = revise(e,score)
            if new!=e:
                edits.append([i,k,e[2],new[2],score])
    return edits,len(crops)


def run():
    cv2.setNumThreads(1)
    setup()
    assert load(OUT/"fit.json")["checkpoint"]==sha(MODEL)
    assert load(PROTOCOL)["driver"]==sha(ROOT/"tools/eventnet_dual_rhythm.py")
    group,support = prepare()
    data = Data()
    targets = cache(data,group)
    memory = header_memory(data,support,targets,True)
    net = LocalRhythm().cuda().eval()
    net.load_state_dict(torch.load(MODEL,weights_only=True,map_location="cpu"))
    for arm in MODELS:
        path = SPEC.parent/arm
        src = stage(arm,50,True)
        check = verify(src,arm,support,720,stage(arm,0))
        assert check["threshold"]==.25
        pred = path/"hvsm4.json"
        log = path/"edits.json"
        if not pred.exists():
            model = build(arm,SEED)
            model.load_state_dict(torch.load(src/"selected.pt",weights_only=True,map_location="cpu")["model"])
            _,multi = with_memory(model,data,targets,memory,True)
            save(pred,{i:[e for e in group if e[0]>=.25] for i,group in multi.items()})
        if not log.exists():
            v = load(pred)
            assert v.keys()==set(targets)
            edits,count = inspect(net,v,data)
            save(log,dict(checkpoint=check["checkpoint"],source=sha(pred),model=sha(MODEL),
                          candidates=count,edits=edits,manifest=sha(SPEC)))
        done = load(log)
        assert done["source"]==sha(pred) and done["manifest"]==sha(SPEC)
        assert done["model"]==sha(MODEL) and done["checkpoint"]==check["checkpoint"]
        print("dev120",arm,len(targets),"systems",done["candidates"],"candidates",flush=True)


if __name__=="__main__":
    run()
