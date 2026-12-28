"""One exploratory mixed5 comparison: repair both source and support labels.

Use the existing source-only fits without selection. No new images, schedules,
memory, thresholds or code paths for the loss or prediction. Reuse the
support-only experiment by redirecting only its parent weights and output.
"""
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import eventnet_rest_fit as target
import eventnet_source_rest_fit as source
import eventnet_rest_eval as evaluate
from acl_cohorts import OL, ROOT, load, save, sha, validate
from eventnet_replay_dev import rp, freeze, sc, DEST, SEED
from summarize_eventnet_dual import TEST, rows, write, index


BASE=DEST/"joint_rests"
ARMS=source.ARMS
RECIPE="mixed5"


def parent(arm,k):
    assert k==0 and arm in ARMS
    return source.folder(arm)


def train(data):
    original=load(target.OUT/"training_protocol.json")
    assert sha(target.OUT/"training_protocol.json")==load(target.OUT/"trained.json")["protocol"]
    assert sha(target.OUT/"training.csv")==load(target.OUT/"trained.json")["training"]
    assert original["support"]["5"]["hash"]==sha(target.OUT/"support5.json")
    support_only=index(rows(target.OUT/"training.csv",12),"recipe","arm")
    source_only=index(rows(source.BASE/"training.csv",4),"arm")
    completed=load(source.BASE/"trained.json")
    assert completed["training"]==sha(source.BASE/"training.csv")
    assert completed["protocol"]==sha(source.BASE/"protocol.json")
    assert load(source.BASE/"protocol.json")["labels"]==sha(source.BASE/"labels.json")
    ids=data.man["folds"][OL]["train"]["480"]
    assert len(ids)==480 and set(load(source.BASE/"labels.json"))==set(ids)
    anchors={}
    for arm in ARMS:
        row=source_only[arm,]
        prior=support_only[RECIPE,arm]
        a=original["anchors"][RECIPE+"/"+arm]
        assert row["original"]==prior["parent"]==a["parent"]
        assert row["checkpoint"]==sha(parent(arm,0)/"selected.pt") and float(row["threshold"])==.25
        assert prior["stream"]==a["stream"] and a["baseline"]==prior["original"]
        anchors[arm]={**a,"parent":row["checkpoint"],"target_only_recovery":prior["checkpoint"]}
    cfg=dict(driver=sha(Path(__file__)),source=sha(source.BASE/"trained.json"),target=sha(target.OUT/"trained.json"),
             seed=SEED,recipe=RECIPE,arms=list(ARMS),anchors=anchors,source_add=910,support_add=46,
             code={f:sha(ROOT/"tools"/(f+".py")) for f in ("eventnet_source_rest_fit","eventnet_rest_fit",
                 "eventnet_rest_eval","eventnet_replay_dev","staff_query_model","eventnet_source_replay")},
             primary="5-page mixed VSM single, fixed 10 pages. Compare joint vs support-only for dual, "
                     "and dual vs identically trained CNN and mean. Also report modern, 4 views, dev and test.",
             design="Post-hoc after support repair development results and source-only main results. "
                    "Same four weights as source-only repair. Within the 120-step mixed phase the 480 "
                    "source inputs also use the 910 added locations. Only five support pages, no scaling.",
             precision=torch.get_float32_matmul_precision(),torch=str(torch.__version__),opencv=cv2.__version__)
    path=BASE/"training_protocol.json"
    if not path.exists():
        save(path,cfg)
    assert load(path)==cfg
    entries,h,five,n=target.labeled_entries(data,5,True)
    assert n==46 and len(five)==14
    count=sum(len(e[3]) for e in entries)
    extras=load(source.BASE/"labels.json")
    assert set(ids).isdisjoint(five)
    extras.update({i:[] for i in five})
    joints=source.augment(entries,extras)
    assert sum(len(e[3]) for e in joints)==count+910
    domains=np.array([data.rows[e[0]]["dataset"] for e in joints])
    with patch.object(target,"OUT",BASE), patch.object(target,"stage",parent):
        fits=[target.fit(a,RECIPE,joints,h,five,n,domains,sha(path),anchors[a]) for a in ARMS]
    for r in fits:
        prior=support_only[RECIPE,r["arm"]]
        assert all(str(r[k])==prior[k] for k in ("steps","source_tiles","target_tiles","target_rest_draws","stream"))
        assert r["labels"]!=prior["labels"]
    assert len({r["labels"] for r in fits})==1
    write(BASE/"training.csv",fits)
    save(BASE/"trained.json",dict(protocol=sha(path),training=sha(BASE/"training.csv")))
    return {r["arm"]:r["checkpoint"] for r in fits}


@torch.inference_mode()
def score(data,trained):
    groups,five,dev_protocol=freeze(data)
    items=rp.members()
    groups.update({p:[r for r in items if r["panel"]==p] for p in TEST})
    assert list(groups)==list(evaluate.ALL)
    allrows=[r for group in groups.values() for r in group]
    assert len({r["id"] for r in allrows})==len(allrows)==2931
    assert not {data.rows[i]["work"] for i in five}&{r["work"] for r in allrows}
    cfg=dict(driver=sha(Path(__file__)),trained=sha(BASE/"trained.json"),dev=dev_protocol,
             reads=evaluate.READS[RECIPE],support=five,panels=list(groups),seed=SEED,threshold=.25,
             code={n:sha(ROOT/"tools"/(n+".py")) for n in ("eventnet_rest_eval","eventnet_replay_dev",
                "score_eventnet_budgets","evaluate_eventnet_dual","acl_ol_shift_consensus")})
    path=BASE/"protocol.json"
    if not path.exists():
        save(path,cfg)
    assert load(path)==cfg
    prepared,scores,pages={},[],[]
    for p,group in groups.items():
        if p=="main":
            prepared=rp.prepare(data)
        tab={r["id"]:r for r in group}
        for i,r in tab.items():
            validate(r)
            sc.R[i]=r
            assert sha((ROOT/r["reference"]).with_suffix(".lmx"))==r["lmx_sha256"]
        ids=prepared.get(p) or rp.cache(data,group)
        assert set(ids)==tab.keys()
        bank=rp.header_memory(data,five,ids,False)
        with patch.object(evaluate,"OUT",BASE):
            for a in ARMS:
                for r,b in evaluate.read(a,RECIPE,p,bank,data,tab,ids,None,None,trained[a],sha(path)):
                    scores.append(r)
                    pages.extend(b)
                    print(len(scores),"/ 56",p,a,r["setting"],round(r["event_f1"],4),
                          "rest",r["matches_rest"],r["predicted_rest"],r["reference_rest"],flush=True)
                write(BASE/"scores.csv",scores)
                write(BASE/"pages.csv",pages)
        for i in ids:
            data.cache.pop(i)
    assert len(scores)==56 and len(pages)==6256
    assert len(index(pages,"arm","setting","page"))==6256
    save(BASE/"complete.json",dict(protocol=sha(path),pages=sha(BASE/"pages.csv"),scores=sha(BASE/"scores.csv")))


def run():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    cv2.setNumThreads(1)
    rp.setup()
    data=rp.Data()
    trained=train(data)
    # Re-embed support in exactly the same batches as the support-only study.
    data.cache.clear()
    score(data,trained)


if __name__=="__main__":
    run()
