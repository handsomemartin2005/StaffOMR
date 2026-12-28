"""Diagnostic after the original endpoints. Fixed single-view VSM across budgets.

Reuse all available results from the original design. Fill in only missing
cells. Add a matched swapped-attribute control at the same three endpoints.
All raw scores are at the final source-validation operating point.
"""
from pathlib import Path
import cv2
import torch
from unittest.mock import patch

from acl_cohorts import ROOT, OL, sha, save, load
from acl_transfer import Data, score, CUTS
from run_eventnet_dual import DEST, SEED, stage, verify
from eventnet_dual_panels import ARMS, SPEC, CASES, rows as members
from eventnet_dual_supplement import setup, cache
from eventnet_dual_control import build as plain
from eventnet_attribute_swap import NAME, build as swap
from evaluate_eventnet_dual import prepare, header_memory, with_memory
from summarize_eventnet_dual import (TEST, EVENT, numbers, write, rows, index)

OUT = DEST/"matched"
MODELS = [*ARMS,NAME]
PLANS = [(0,0), (5,120), (50,720), (1,120), (10,120), (20,120), (50,120)]
END = {tuple(v):c for c,v in CASES.items()}


def extras(k,n):
    return {0:["raw","vsm4"], 5:["raw"], 50:["raw","hvsm4"]}.get(k,[]) if (k,n) in END else []


def plans():
    return [(arm,k,n,s) for arm in MODELS for k,n in PLANS for s in ["vsm",*extras(k,n)]]


def freeze(data):
    manifest = data.man
    base = manifest["folds"][OL]
    old = index(rows(DEST/"training.csv",28),"arm","shots","steps")
    configs = {}
    training = []
    for arm in MODELS:
        source = stage(arm,0)
        val = load(source/"selected_validation.json")
        assert set(val) == set(base["val"])
        best, t = max((score(data.rows, val, data.gold, c)[0]["event_f1"],c) for c in CUTS)
        for k,n in PLANS:
            ids = sum(manifest["supports"][OL][str(SEED)][:k],[]) if k else base["train"]["480"]
            folder = stage(arm,k,n==720)
            r = verify(folder, arm, ids, n or 1200, source if k else None)
            anchor = old["dual",str(k),str(n)]
            assert all(str(r[f]) == anchor[f] for f in ("sample_stream","batch","lr","staves","locations","updates"))
            assert t==r["threshold"]
            if not k:
                assert best == r["curve"][-1]["val_event_f1"] and base["val"] == r["validation"]
            if arm!=NAME:
                assert r["checkpoint"] == old[arm,str(k),str(n)]["checkpoint"]
            else:
                assert r["parameters"]==393050
                proto = load(folder.parents[3]/"protocol.json")
                assert all(sha(ROOT/"tools"/name)==digest for name,digest in proto["code"].items())
            configs[arm,k,n] = r
            training.append(dict(arm=arm,shots=k,steps=n,seed=SEED,threshold=t,source_validation=best,
                                 parameters=r["parameters"],checkpoint=r["checkpoint"],inputs=len(ids),
                                 stream=r["sample_stream"],seconds=r["seconds"]))
    lock = dict(driver=sha(Path(__file__)), panels=sha(SPEC), supplement=sha(DEST/"supplement/eventnet/protocol.json"),
                training=sha(DEST/"training.csv"), controls=sha(ROOT/"tools/eventnet_attribute_swap.py"),
                model="same ConvNeXt heatmap design, CNN decides pitch and rest, ConvNeXt decides duration",
                endpoints="post-hoc OLiMPiC Event-F1 diagnostic only, no model selection",
                grid=[list(x) for x in plans()], runs=training, seed=SEED,
                precision=torch.get_float32_matmul_precision(), opencv=cv2.__version__)
    path = OUT/"protocol.json"
    if path.exists():
        assert load(path) == lock
    else:
        save(path,lock)
    write(OUT/"training.csv", training)
    return configs,sha(path)


def prior_outputs():
    old = {}
    for sub in ["eval","control","supplement/eventnet"]:
        for r in rows(DEST/sub/"scores.csv"):
            if r["panel"] not in TEST:
                continue
            k,n = CASES[r["case"]] if "case" in r else (int(r["shots"]),int(r["steps"]))
            key = r["panel"],r["arm"],k,n,r["setting"]
            assert key not in old
            old[key] = r
    return old


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    manifest = setup()
    data = Data()
    configs, protocol = freeze(data)
    prior = prior_outputs()
    initial = prepare(data)
    records,details = [],[]
    for panel in TEST:
        group = [r for r in members() if r["panel"]==panel]
        target = initial.get(panel)
        if target is None:
            target = cache(data,group)
        assert set(target)=={r["id"] for r in group}
        normalized = {r["id"]:r for r in group}
        assert len(target)==manifest["sizes"][panel][2]
        print("Prepared",panel,len(target),flush=True)
        for k,n in PLANS:
            current = [item for item in plans() if item[1:3]==(k,n)]
            support = configs["dual",k,n]["train"]
            assert not set(support) & set(target)
            memories = {}
            for arm in (NAME,*ARMS):
                r = configs[arm,k,n]
                t = r["threshold"]
                path = OUT/panel/arm/f"{k}_{n}"
                settings = [s for a,_,_,s in current if a==arm]
                saved = path/"results.json"
                sources = {}
                for s in settings:
                    key = panel,arm,k,n,s
                    if key in prior:
                        ref = prior[key]
                        p = ROOT/ref["path"]
                        assert sha(p)==ref["sha256"] and t==float(ref["threshold"])
                        sources[s] = p
                    elif arm == NAME and panel=="main" and s=="raw":
                        sources[s] = stage(arm,k,n==720)/(OL+"_predictions.json")
                needed = set(settings)-sources.keys()
                paths = {s:sources.get(s,path/(s+".json")) for s in settings}
                if needed and not saved.exists():
                    net = (swap if arm==NAME else plain)(arm,SEED)
                    ck = torch.load(stage(arm,k,n==720)/"selected.pt",weights_only=True,map_location="cpu")
                    net.load_state_dict(ck["model"])
                    assert ck["threshold"]==t
                    net.eval()

                    def store(name, pred):
                        assert set(pred)==set(target)
                        save(paths[name],{i:[v for v in p if v[0]>=t] for i,p in pred.items()})

                    if "raw" in needed:
                        store("raw",data.predict(net,target))
                    for mem in ("vsm","hvsm"):
                        multi = mem+"4" in needed
                        if mem not in needed and not multi:
                            continue
                        if mem not in memories:
                            memories[mem] = header_memory(data,support,target,mem=="hvsm")
                        # Context installs a bound method on this instance. Restore
                        # it before switching from VSM to HVSM on the same model.
                        assert "pitch_distribution" not in vars(net)
                        with patch.object(net, "pitch_distribution", net.pitch_distribution):
                            views = with_memory(net,data,target,memories[mem],multi)
                        assert "pitch_distribution" not in vars(net)
                        if mem in needed:
                            store(mem,views[0])
                        if multi:
                            store(mem+"4",views[1])
                    del net
                meta = dict(protocol=protocol, checkpoint=r["checkpoint"],
                            outputs={s:sha(p) for s,p in paths.items()})
                if not saved.exists():
                    save(saved,meta)
                assert load(saved)==meta
                for s,p in paths.items():
                    output = load(p)
                    assert output.keys()==normalized.keys()
                    v,pg = score(normalized,output,data.gold,t)
                    ref = prior.get((panel,arm,k,n,s))
                    if ref:
                        assert numbers(ref,EVENT)==numbers(v,EVENT)
                    if arm==NAME and panel=="main" and s=="raw":
                        assert v==r["results"][OL]["total"]
                    info = dict(panel=panel,arm=arm,shots=k,steps=n,setting=s,threshold=t)
                    records.append(dict(**info,inputs=len(target),pages=len(pg),predictions=sha(p),
                                        reuse=int(s in sources), **v))
                    details.extend(dict(**info,page=page,**c) for page,c in pg.items())
                    print(panel,arm,k,n,s,round(v["event_f1"],3),"prior" if s in sources else "new",flush=True)
                write(OUT/"scores.csv",records)
                write(OUT/"pages.csv",details)
        for i in target:
            data.cache.pop(i)
    assert len(details)==407*len(plans()) and len(records)==4*len(plans())
    save(OUT/"complete.json",dict(protocol=protocol,**{f:sha(OUT/(f+".csv")) for f in ("training","scores","pages")}))
    print("Completed",len(plans()),"matched settings for each of 407 pages.",flush=True)


if __name__=="__main__":
    run()
