"""OLiMPiC 2x2 single-view ablation: tune a single page vs. use that page in VSM.

Only the two off-diagonal cells plus any missing raw outputs need inference.
All checkpoints and training subsets come from the original experiment.
"""
from pathlib import Path
from unittest.mock import patch
import cv2
import torch

from acl_cohorts import ROOT, OL, load, sha, save
from acl_transfer import Data, score
from eventnet_dual_control import build
from eventnet_dual_panels import SPEC, rows as members
from eventnet_dual_supplement import setup, cache
from evaluate_eventnet_dual import prepare, with_memory, header_memory
from run_eventnet_dual import DEST, SEED, stage, verify
from summarize_eventnet_dual import rows, index, numbers, TEST, EVENT, write

OUT = DEST/"one_page"
MODELS = ("grammar","shared","dual")
NEW = {0:("target",),1:("source","raw")}


def run():
    cv2.setNumThreads(1)
    setup()
    data = Data()
    ids = {0:data.man["folds"][OL]["train"]["480"],1:data.man["supports"][OL][str(SEED)][0]}
    assert len(ids[1])==4 and len({data.rows[i]["page"] for i in ids[1]})==1
    original = index(rows(DEST/"training.csv",28),"arm","shots","steps")
    budget = index(rows(DEST/"budgets.csv",128),"panel","arm","shots","steps","setting")
    source = {}
    for arm in MODELS:
        for k in ids:
            path = stage(arm,k)
            r = verify(path,arm,ids[k],120 if k else 1200,stage(arm,0) if k else None)
            assert r["checkpoint"]==original[arm,str(k),str(k*120)]["checkpoint"]
            assert r["threshold"]==.25
            source[arm,k] = r
    cfg = dict(driver=sha(Path(__file__)), panel=sha(SPEC), training=sha(DEST/"training.csv"),
               budget=sha(DEST/"budgets.csv"), matched=sha(DEST/"matched/protocol.json"),
               inputs=sha(DEST/"supplement/eventnet/protocol.json"),
               purpose="post-hoc diagnostic, same weights, VSM bank changed only",
               sizes=[480,4], seed=SEED, models=list(MODELS), panels=list(TEST),
               design="0/120 gradient steps crossed with no memory/source VSM/one-page VSM",
               precision=torch.get_float32_matmul_precision(), opencv=cv2.__version__)
    path = OUT/"protocol.json"
    if path.exists():
        assert cfg==load(path)
    else:
        save(path,cfg)
    lock = sha(path)
    panels = prepare(data)
    results, pages = [], []
    for part in TEST:
        group = [r for r in members() if r["panel"]==part]
        normalized = {r["id"]:r for r in group}
        target = panels.get(part) or cache(data,group)
        assert set(target)==normalized.keys() and not set(target)&set(ids[1]+ids[0])
        for k,modes in NEW.items():
            memory = None
            for arm in MODELS:
                r = source[arm,k]
                base = OUT/part/arm/str(k)
                network = None
                for mode in reversed(modes):
                    head = dict(panel=part,arm=arm,shots=k,bank=mode)
                    if mode=="raw" and part in ("main","extra"):
                        ref = budget[part,arm,"1","120","raw"]
                        assert r["checkpoint"]==ref["checkpoint"]
                        continue
                    dest = base/(mode+".json")
                    marker = base/(mode+"_hash.json")
                    if not marker.exists():
                        if network is None:
                            network = build(arm,SEED)
                            w = torch.load(stage(arm,k)/"selected.pt",weights_only=True,map_location="cpu")
                            network.load_state_dict(w["model"])
                            network.eval()
                        if mode=="raw":
                            prediction = data.predict(network,target)
                        else:
                            if memory is None:
                                memory = header_memory(data,ids[1-k],target,False)
                            with patch.object(network,"pitch_distribution",network.pitch_distribution):
                                prediction = with_memory(network,data,target,memory,False)[0]
                        save(dest,{i:[e for e in es if e[0]>=.25] for i,es in prediction.items()})
                        save(marker,dict(protocol=lock, checkpoint=r["checkpoint"],predictions=sha(dest)))
                    assert load(marker)==dict(protocol=lock,checkpoint=r["checkpoint"],predictions=sha(dest))
                    pred = load(dest)
                    assert pred.keys()==normalized.keys()
                    c, by_page = score(normalized,pred,data.gold,.25)
                    results.append(dict(**head,inputs=len(target),pages=len(by_page),predictions=sha(dest),**c))
                    pages.extend(dict(**head,page=p,**v) for p,v in by_page.items())
                    print(part,arm,k,mode,round(c["event_f1"],4),flush=True)
                    write(OUT/"scores.csv",results)
                    write(OUT/"pages.csv",pages)
                del network
        for i in target:
            data.cache.pop(i)
    assert len(results)==30 and len(pages)==407*9-60*3
    save(OUT/"complete.json",dict(protocol=lock,pages=sha(OUT/"pages.csv"),scores=sha(OUT/"scores.csv")))


if __name__=="__main__":
    with torch.inference_mode():
        run()
