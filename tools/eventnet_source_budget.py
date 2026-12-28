"""Post-hoc source-size diagnostic. No target labels or target tuning.

Use .venv/Scripts/python.exe. Match historical 120- and 240-input controls in
their own runtime. Take 480-input results from matched/ without re-training.
"""
from collections import Counter
from pathlib import Path
import platform
from unittest.mock import patch

import cv2
import numpy as np
import torch

import acl_transfer as tr
from acl_cohorts import D, O, ROOT, OL, GS, DO, KO, SEEDS, load, sha, save
from acl_ol_memory import Context, retrieve
from acl_ol_shift_consensus import SHIFT, combine
from eventnet_dual_control import build
from eventnet_dual_panels import ARMS, SPEC, rows as members
from eventnet_dual_supplement import cache
from evaluate_eventnet_dual import prepare, with_memory
from run_eventnet_dual import DEST, FILES
from summarize_eventnet_dual import TEST, write

OUT = DEST / "source_budget"
PRIOR = D / "runs"
LOW = D / "ol_adapt_v2/low"
COUNTS = (120, 240)
MODES = ("raw", "vsm", "vsm4")


def folder(n, seed, arm):
    return tr.path(PRIOR if arm == "grammar" else OUT, (seed, n, OL, arm, "source"))


def freeze(m):
    original = load(PRIOR / "protocol.json")
    assert original["manifest"] == sha(D / "manifest.json")
    assert m["frozen"] == sha(O / "ten_per_dataset/manifest.json")
    assert (original["device"], original["python"], original["torch"]) == (
        torch.cuda.get_device_name(), platform.python_version(), str(torch.__version__))
    assert cv2.__version__ == "4.13.0"
    for path, digest in original["code"].items():
        if Path(path).name != "acl_transfer.py":
            assert sha(ROOT / path) == digest
    hub = Path.home() / ".cache/huggingface/hub/models--facebook--dinov2-small/snapshots"
    assert sha(next(hub.iterdir()) / "model.safetensors") == original["encoder"]
    assert load(LOW / "protocol.json")["memory"] == sha(ROOT / "tools/acl_ol_memory.py")
    spec = load(SPEC)
    assert not spec["potential_overlap"] and spec["source"] == original["manifest"]
    fold = m["folds"][OL]
    assert len(fold["val"]) == 19 and fold["targets"] == [OL]
    assert set(fold["train"]["120"]) < set(fold["train"]["240"]) < set(fold["train"]["480"])
    selected = {}
    for n in COUNTS:
        ids = fold["train"][str(n)]
        assert Counter(m["rows"][i]["dataset"] for i in ids) == {d:n//3 for d in (GS,DO,KO)}
        assert all(m["rows"][i]["dataset"] != OL for i in fold["val"])
        assert set(ids).isdisjoint(fold["val"])
        validation = []
        for seed in SEEDS:
            root = folder(n, seed, "grammar")
            r = load(root / "result.json")
            assert r["protocol_sha256"] == sha(PRIOR / "protocol.json")
            assert r["train"] == ids and r["validation"] == fold["val"]
            assert r["seed"] == seed and r["selected"] == r["curve"][-1]["step"] == 1200
            assert r["checkpoint"] == sha(root / "selected.pt")
            validation.append((r["curve"][-1]["val_event_f1"], -seed))
        best, neg = max(validation)
        selected[str(n)] = dict(seed=-neg, source_validation=best,
                                result=sha(folder(n, -neg, "grammar") / "result.json"))
    keys = (*FILES, "eventnet_dual_control", "eventnet_dual_panels", "eventnet_dual_supplement",
            "evaluate_eventnet_dual", "acl_ol_adapt_v2", "acl_ol_memory", "acl_ol_shift_consensus")
    cfg = dict(selected=selected, manifest=original["manifest"], frozen=m["frozen"], panel=sha(SPEC),
               encoder=original["encoder"], inputs=[*COUNTS], support=0, primary="vsm4 Event-F1",
               modes=list(MODES), arms=ARMS, driver=sha(Path(__file__)), steps=1200, batch=24,
               seed_rule="best historical original CNN by final source-validation Event-F1 within each size",
               offsets=list(SHIFT), panels=list(TEST), validation=19, historical=sha(PRIOR / "protocol.json"),
               code={name:sha(ROOT / "tools" / (name+".py")) for name in keys},
               python=platform.python_version(), torch=str(torch.__version__), opencv=cv2.__version__,
               precision=torch.get_float32_matmul_precision())
    lock = OUT / "protocol.json"
    if lock.exists():
        assert cfg == load(lock), "source-size protocol changed"
    else:
        save(lock,cfg)
    print("Source controls", selected, flush=True)
    return selected, sha(lock)


def train(data, choices):
    records, trained = [], {}
    fold = data.man["folds"][OL]
    with patch.object(tr, "build", build):
        for n in COUNTS:
            seed = choices[str(n)]["seed"]
            ids = fold["train"][str(n)]
            ref = load(folder(n,seed,"grammar") / "result.json")
            for arm in ARMS:
                path = folder(n,seed,arm)
                if arm != "grammar":
                    tr.train(data,path,arm,seed,ids,fold["val"],[OL],1200)
                r = load(path / "result.json")
                assert r["arm"] == arm and r["train"] == ids and r["seen_inputs"] == n
                assert r["validation"] == fold["val"] and r["targets"] == [OL]
                assert r["selected"] == r["updates"] == 1200 and r["batch"] == 24
                assert r["protocol_sha256"] == sha(path.parents[3]/"protocol.json")
                assert r["checkpoint"] == sha(path / "selected.pt")
                assert all(r[k]==ref[k] for k in ("lr","staves","locations","sample_stream","seed"))
                val = load(path / "selected_validation.json")
                assert set(val) == set(fold["val"])
                best,t = max((tr.score(data.rows,val,data.gold,c)[0]["event_f1"],c) for c in tr.CUTS)
                assert (best,t) == (r["curve"][-1]["val_event_f1"],r["threshold"])
                trained[n,arm] = r
                records.append(dict(size=n,arm=arm,seed=seed,inputs=len(ids),updates=1200,batch=24,
                                    threshold=t,source_validation=best,staves=r["staves"],locations=r["locations"],
                                    parameters=r["parameters"],checkpoint=r["checkpoint"],stream=r["sample_stream"],
                                    seconds=r["seconds"],historical=int(arm=="grammar")))
                write(OUT/"training.csv",records)
    return trained


def reuse(panel,n,r):
    root = folder(n,r["seed"],r["arm"])
    paths,expected = {},{}
    if panel=="main":
        paths["raw"] = root / (OL+"_predictions.json")
        expected["raw"] = r["results"][OL]["total"]
    if r["arm"]=="grammar" and panel=="extra":
        path = D/"replication"/root.relative_to(PRIOR)
        meta = load(path/"result.json")
        paths["raw"] = path/"predictions.json"
        assert meta["source"]==r["checkpoint"] and meta["threshold"]==r["threshold"]
        assert meta["hash"]==sha(paths["raw"])
        expected["raw"] = meta["total"]
    if r["arm"]=="grammar" and n==240 and panel in ("main","extra"):
        base = LOW/"240_0"/str(r["seed"])
        m = load(base/"result.json")
        assert m["support"]==r["train"] and m["source"]==r["checkpoint"] and m["threshold"]==r["threshold"]
        paths["vsm"] = base/(panel+".json")
        assert sha(paths["vsm"])==m["hashes"][panel]
        expected["vsm"] = m[panel]["total"]
    return paths, expected


def shifted_from_single(model, data, ids, memory, single):
    """For historical CNN cells only, reuse view zero and infer the other three."""
    ctx = Context(model)
    assert set(single)==set(ids) and SHIFT[0]==0
    pred = {}
    for i in ids:
        pred[i] = []
        for (_,j,im,_),header in data.cache[i]:
            ctx.c,ctx.k = memory[i,j]
            views = [[e for e in single[i] if e[3]==j and e[4]>=0]]
            for shift in SHIFT[1:]:
                image = np.pad(im,((0,0),(shift,0)))
                views.append([[conf,p,str(d),int(j),x-shift,y,a]
                              for conf,p,d,x,y,a in tr.predict_strip(model,image,header[None]) if x>=shift])
            pred[i].extend(combine(views))
    return pred


@torch.inference_mode()
def evaluate(data, trained, lock):
    initial = prepare(data)
    scores, pages = [], []
    spec = members()
    for panel in TEST:
        group = [r for r in spec if r["panel"]==panel]
        ids = initial.get(panel) or cache(data,group)
        normalized = {r["id"]:r for r in group}
        assert set(ids)==normalized.keys()
        for n in COUNTS:
            support = trained[n,"grammar"]["train"]
            assert set(support).isdisjoint(ids)
            memory = None
            for arm in ARMS:
                r = trained[n,arm]
                t = r["threshold"]
                dest = OUT/"predictions"/panel/str(n)/arm
                prior,expected = reuse(panel,n,r)
                paths = {s:prior.get(s,dest/(s+".json")) for s in MODES}
                done = dest/"result.json"
                if not done.exists():
                    model = build(arm,r["seed"])
                    state = torch.load(folder(n,r["seed"],arm)/"selected.pt",weights_only=True,map_location="cpu")
                    model.load_state_dict(state["model"])
                    assert state["threshold"]==t
                    model.eval()
                    def store(name, pred):
                        assert set(pred)==set(ids)
                        save(paths[name], {i:[e for e in p if e[0]>=t] for i,p in pred.items()})
                    if not paths["raw"].exists():
                        store("raw",data.predict(model,ids))
                    if memory is None:
                        memory = retrieve(data,support,ids)
                    if paths["vsm"].exists() and "vsm" in prior:
                        store("vsm4",shifted_from_single(model,data,ids,memory,load(paths["vsm"])))
                    elif not paths["vsm4"].exists():
                        v, multi = with_memory(model,data,ids,memory,True)
                        store("vsm",v)
                        store("vsm4",multi)
                    del model
                    save(done,dict(checkpoint=r["checkpoint"],protocol=lock,hashes={s:sha(p) for s,p in paths.items()}))
                meta = load(done)
                assert meta["checkpoint"]==r["checkpoint"] and meta["protocol"]==lock
                for s,p in paths.items():
                    assert meta["hashes"][s]==sha(p)
                    out = load(p)
                    assert out.keys()==normalized.keys()
                    total, detail = tr.score(normalized,out,data.gold,t)
                    if s in prior:
                        assert expected[s]==total
                    head = dict(panel=panel,arm=arm,size=n,setting=s,threshold=t)
                    scores.append(dict(**head,inputs=len(ids),pages=len(detail),predictions=sha(p),
                                       reuse=int(s in prior),**total))
                    pages.extend(dict(**head,page=name,**row) for name,row in detail.items())
                    print(panel,n,arm,s,round(total["event_f1"],3),flush=True)
                write(OUT/"scores.csv",scores)
                write(OUT/"pages.csv",pages)
        for i in ids:
            data.cache.pop(i)
    assert len(scores)==96 and len(pages)==407*24
    save(OUT/"complete.json", dict(protocol=lock,**{f:sha(OUT/(f+".csv")) for f in ("training","scores","pages")}))
    print("Verified 2 smaller source sizes x 4 models x 3 settings on 407 pages.",flush=True)


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    data = tr.Data()
    choices, lock = freeze(data.man)
    trained = train(data,choices)
    evaluate(data,trained,lock)


if __name__ == "__main__":
    main()
