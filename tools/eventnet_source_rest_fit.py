"""Single source-only comparison. No target inference in this training script."""
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import acl_transfer as transfer
from acl_cohorts import D, DO, GS, KO, OL, ROOT, load, save, sha
from eventnet_rest_fit import vector, MIN_SHAPE
from eventnet_replay_controls import rp, model, stage, SEED, DEST
from eventnet_source_rests import OUT as SOURCE
from summarize_eventnet_dual import rows, write, index

BASE = SOURCE/"training"
ARMS = ("grammar", "grammar_modern", "shared", "dual")


def folder(arm):
    return BASE/OL/f"{SEED}_480"/arm/"source"


def additions(data,ids):
    labels = load(SOURCE/"labels.json")
    assert list(labels)==ids
    accepted = {i:[] for i in ids}
    glyphs, audit = defaultdict(list), []
    for i, events in labels.items():
        domain = data.rows[i]["dataset"]
        assert domain in (GS,DO,KO)
        if domain==DO:
            accepted[i].extend(events)
            continue
        if not events:
            continue
        assert domain==GS
        with np.load(ROOT/data.rows[i]["cache"]) as z:
            for n,r in enumerate(events):
                j,x,y,_,typ = r[:5]
                v = vector(z["im"+str(j)],x,y,typ) if typ in (2,3,4,5) else None
                glyphs[typ].append((i,n,r,v))
    for typ,group in sorted(glyphs.items()):
        total = np.stack([v for *_,v in group]).sum(axis=0) if len(group)>1 else None
        for i,n,r,v in group:
            sim = -1.
            if total is not None:
                u = total-v
                sim = float((u*v).sum()/max(1e-7,np.linalg.norm(u)))
            keep = sim>=MIN_SHAPE
            if keep:
                accepted[i].append(r)
            audit.append(dict(id=i,position=n,typ=typ,similarity=sim,keep=int(keep)))
    summary = []
    for row in rows(SOURCE/"counts.csv",3):
        domain = row["dataset"]
        count = sum(len(events) for i,events in accepted.items() if data.rows[i]["dataset"]==domain)
        summary.append(dict(**row,accepted=count,used_rests=count+int(row["original_rests"])))
    assert {r["dataset"]:r["accepted"] for r in summary}=={GS:188,DO:722,KO:0}
    if not (BASE/"protocol.json").exists():
        save(BASE/"labels.json",accepted)
        write(BASE/"support.csv",summary)
        write(BASE/"shapes.csv",audit)
    assert accepted==load(BASE/"labels.json")
    assert rows(BASE/"support.csv")==[{k:str(v) for k,v in r.items()} for r in summary]
    return accepted


def setup(data):
    marker = load(SOURCE/"complete.json")
    cfg = load(SOURCE/"protocol.json")
    for k,f in [("protocol","protocol.json"),("labels","labels.json"),("counts","counts.csv"),("audit","audit.csv")]:
        assert marker[k]==sha(SOURCE/f)
    assert sha(ROOT/"tools/eventnet_source_rests.py")==cfg["driver"]
    assert cfg["manifest"]==sha(D/"manifest.json")
    for i,h in marker["pdfs"].items():
        assert h==sha(SOURCE/"render"/(i+".pdf"))
    ids = data.man["folds"][OL]["train"]["480"]
    val = data.man["folds"][OL]["val"]
    assert ids==cfg["ids"] and len(ids)==len(set(ids))==480 and len(val)==19
    assert not set(ids)&set(val)
    assert all(data.rows[i]["dataset"]!=OL and not data.rows[i]["test"] for i in ids+val)
    labels = additions(data,ids)
    prior = index(rows(DEST/"matched/training.csv",35),"arm","shots","steps")
    anchors = {a:prior[a,"0","0"] for a in ARMS}
    assert len({r["stream"] for r in anchors.values()})==1
    for arm,r in anchors.items():
        assert sha(stage(arm,0)/"selected.pt")==r["checkpoint"] and int(r["seed"])==SEED
    code = ("eventnet_rest_fit","eventnet_source_rests","staff_query_model","acl_transfer","eventnet_modern",
            "eventnet_dual","eventnet_replay_controls","eventnet_dual_control","staff_query_data")
    protocol = dict(driver=sha(Path(__file__)),manifest=cfg["manifest"],seed=SEED,arms=list(ARMS),
        labels=sha(BASE/"labels.json"),support=sha(BASE/"support.csv"),shapes=sha(BASE/"shapes.csv"),
        source=sha(SOURCE/"complete.json"),anchors=anchors,steps=1200,cuts=transfer.CUTS,
        missing_renders=sorted(p.name for p in (SOURCE/"render").glob("*.failed.json")),
        code={n:sha(ROOT/"tools"/(n+".py")) for n in code},precision=torch.get_float32_matmul_precision(),
        torch=str(torch.__version__),opencv=cv2.__version__,
        training="Source-only 480 + 19 validation, original entries, append confirmed rest centers only. "
                 "Final step, source validation threshold. No new staves. No target labels or header reader.",
        primary="Zero-shot dual VSM4 with vs without repaired sources, fixed 10 pages. "
                "Compare with equally repaired CNN, modern and mean. Single view and full test secondary.")
    path = BASE/"protocol.json"
    if not path.exists():
        save(path,protocol)
    assert load(path)==protocol
    return ids,val,labels,anchors,sha(path)


def augment(plain,labels):
    updated,counts = [], Counter()
    for i,j,im,y in plain:
        extra = [e[1:] for e in labels[i] if e[0]==j]
        if extra:
            assert len(y)
            add = np.asarray(extra,dtype=y.dtype)
            assert (add[:,[2,6,7,8,9]]==np.array([1,-1,-1,99,0])).all()
            assert (add[:,0]>=0).all() and (add[:,0]<im.shape[1]).all() and (add[:,1]<125).all()
            y = np.concatenate((y,add))
            counts[i]+=len(extra)
        updated.append((i,j,im,y))
    assert counts==Counter({i:len(v) for i,v in labels.items()})
    return updated


def run():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cv2.setNumThreads(1)
    rp.setup()
    data=transfer.Data()
    ids,val,labels,anchors,protocol=setup(data)
    plain,h = data.training(ids)
    entries = augment(plain,labels)
    def amended(keys):
        assert keys==ids
        return entries,h

    results=[]
    assert sum(len(e[3]) for e in entries)==sum(len(e[3]) for e in plain)+910
    for arm in ARMS:
        path=folder(arm)
        with patch.object(transfer,"build",model),patch.object(data,"training",amended):
            transfer.train(data,path,arm,SEED,ids,val,[],1200)
        info=load(path/"result.json")
        a=anchors[arm]
        assert info["protocol_sha256"]==protocol and info["sample_stream"]==a["stream"]
        assert info["train"]==ids and info["validation"]==val and info["targets"]==[]
        assert info["parameters"]==int(a["parameters"]) and info["checkpoint"]==sha(path/"selected.pt")
        assert info["selected"]==info["updates"]==1200 and info["seen_inputs"]==480 and info["batch"]==24
        pred=load(path/"selected_validation.json")
        assert pred.keys()==set(val)
        score,t=max((transfer.score(data.rows,pred,data.gold,x)[0]["event_f1"],x) for x in transfer.CUTS)
        assert t==info["threshold"] and score==info["curve"][-1]["val_event_f1"]
        results.append(dict(arm=arm,checkpoint=info["checkpoint"],original=a["checkpoint"],seed=SEED,
            source_validation=score,threshold=t,locations=info["locations"],stream=info["sample_stream"],
            parameters=info["parameters"],seconds=info["seconds"],result=sha(path/"result.json")))
        write(BASE/"training.csv",results)
    save(BASE/"trained.json",dict(protocol=protocol,training=sha(BASE/"training.csv")))
    print("Verified source-only fits",[(r["arm"],r["threshold"],r["source_validation"]) for r in results],flush=True)


if __name__=="__main__":
    run()
