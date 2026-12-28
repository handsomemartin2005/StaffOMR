"""Evaluate two additional label-matched readouts without selecting a winner."""
from pathlib import Path

import cv2
import torch

from acl_cohorts import OL, ROOT, load, save, sha, validate
from acl_ol_shift_consensus import SHIFT
from eventnet_replay_dev import freeze, sc
from eventnet_rest_eval import ALL, FIELDS, tally
from eventnet_routing_fit import ARMS, OUT as TRAIN, SEED, THRESHOLD, build, folder, rp
from summarize_eventnet_dual import TEST, rows, index, total, metrics, numbers, write

OUT = TRAIN/"evaluation"
VIEWS = ("vsm", "vsm4")


def lock(data):
    done = load(TRAIN/"trained.json")
    assert done == dict(protocol=sha(TRAIN/"protocol.json"),sources=sha(TRAIN/"sources.csv"),
                        training=sha(TRAIN/"training.csv"))
    cfg = load(TRAIN/"protocol.json")
    assert cfg["driver"] == sha(ROOT/"tools/eventnet_routing_fit.py")
    assert all(h == sha(ROOT/"tools"/(k+".py")) for k,h in cfg["code"].items())
    assert cfg["precision"] == torch.get_float32_matmul_precision() == "highest"
    assert cfg["seed"] == SEED and cfg["threshold"] == THRESHOLD == .25
    assert list(SHIFT) == [0,49,98,147]
    sources = index(rows(TRAIN/"sources.csv",2),"arm")
    mixed = index(rows(TRAIN/"training.csv",2),"arm")
    weights = {}
    for arm in ARMS:
        src, dst = sources[arm,], mixed[arm,]
        assert src["checkpoint"] == dst["parent"] == sha(folder(arm)/"selected.pt")
        assert src["result"] == sha(folder(arm)/"result.json")
        assert src["stream"] == cfg["source_stream"] and dst["stream"] == cfg["mixed_stream"]
        assert dst["labels"] == cfg["mixed_labels"]
        assert float(src["threshold"]) == float(dst["threshold"]) == THRESHOLD
        assert dst["checkpoint"] == sha(folder(arm,5)/"selected.pt")
        info = load(folder(arm,5)/"result.json")
        assert info["protocol"] == done["protocol"]
        assert dst == {k:str(v) for k,v in info["info"].items()}
        weights[0,arm],weights[5,arm] = src,dst
    dev, five, split = freeze(data)
    original = rp.members()
    dev.update({p:[r for r in original if r["panel"]==p] for p in TEST})
    assert list(dev) == list(ALL)
    inputs = [r for group in dev.values() for r in group]
    assert len({r["id"] for r in inputs}) == len(inputs) == 2931
    assert not {data.rows[i]["work"] for i in five} & {r["work"] for r in inputs}
    source = data.man["folds"][OL]["train"]["480"]
    assert len(source) == 480 and all(data.rows[i]["dataset"]!=OL for i in source)
    code = ("eventnet_routing_fit","eventnet_replay_dev","eventnet_rest_eval","score_eventnet_budgets",
            "evaluate_eventnet_dual","acl_ol_memory","acl_ol_shift_consensus","eventnet_source_replay",
            "staff_query_lmx","staff_query_evaluate","acl_rescore")
    spec = dict(driver=sha(Path(__file__)), trained=sha(TRAIN/"trained.json"), dev=split, seed=SEED,
                inputs=[len(source),len(five)], source=list(TEST), joint5=list(ALL), views=list(VIEWS),
                threshold=THRESHOLD, code={k:sha(ROOT/"tools"/(k+".py")) for k in code})
    path = OUT/"protocol.json"
    if not path.exists():
        save(path,spec)
    assert load(path)==spec
    return dev,{0:source,5:five},weights,sha(path)


@torch.inference_mode()
def read(data, panel, tab, ids, bank, arm, k, fit, protocol):
    recipe = "joint5" if k else "source"
    base = OUT/"predictions"/panel/recipe/arm
    path = base/"read.json"
    if not path.exists():
        model = build(arm,SEED)
        obj = torch.load(folder(arm,k)/"selected.pt",map_location="cpu",weights_only=True)
        assert obj["step"] == (120 if k else 1200)
        model.load_state_dict(obj["model"],strict=True)
        predictions = rp.with_memory(model.eval(),data,ids,bank,True)
        details = {}
        for name, block in zip(VIEWS,predictions,strict=True):
            events = {i:[e for e in lst if e[0]>=THRESHOLD] for i,lst in block.items()}
            assert events.keys() == tab.keys()
            counts = tally(tab,events,data,[])
            f = base/(name+".json")
            save(f,events)
            details[name] = dict(sha=sha(f),counts=counts)
        save(path,dict(arm=arm,panel=panel,recipe=recipe,protocol=protocol,
                       checkpoint=fit["checkpoint"],reads=details))
    log = load(path)
    assert [log[f] for f in ("panel","arm","recipe","protocol","checkpoint")] == [
        panel,arm,recipe,protocol,fit["checkpoint"]]
    assert list(log["reads"]) == list(VIEWS)
    for view,block in log["reads"].items():
        assert block["sha"] == sha(base/(view+".json"))
        current = block["counts"]
        assert current.keys() == {r["page"] for r in tab.values()}
        c = total(current.values(),FIELDS)
        assert c["inputs"] == len(ids)
        header = dict(panel=panel,arm=arm,recipe=recipe,setting=view)
        yield (dict(**header,pages=len(current),predictions=block["sha"],checkpoint=fit["checkpoint"],
                    **c,**metrics(c)), [dict(**header,page=p,**numbers(row,FIELDS)) for p,row in current.items()])


def run():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    cv2.setNumThreads(1)
    rp.setup()
    data = rp.Data()
    groups, supports, weights, protocol = lock(data)
    scores,pages = [],[]
    # Each panel has the exact same embedding batch boundaries in both studies.
    # Share its frozen inputs between models, but keep the two VSM banks separate.
    prepared = {}
    for panel in ALL:
        if panel=="main":
            prepared = rp.prepare(data)
        tab = {r["id"]:r for r in groups[panel]}
        for i,r in tab.items():
            validate(r)
            sc.R[i]=r
            assert sha((ROOT/r["reference"]).with_suffix(".lmx")) == r["lmx_sha256"]
        ids = prepared.get(panel) or rp.cache(data,groups[panel])
        assert set(ids)==tab.keys()
        for k in ((5,0) if panel in TEST else (5,)):
            assert set(supports[k]).isdisjoint(ids)
            bank = rp.header_memory(data,supports[k],ids,False)
            for arm in ARMS:
                for r, block in read(data,panel,tab,ids,bank,arm,k,weights[k,arm],protocol):
                    scores.append(r)
                    pages.extend(block)
                    print(len(scores),"/ 44",r["recipe"],panel,arm,r["setting"],
                          round(r["event_f1"],4),r["matches"],r["predicted"],flush=True)
                write(OUT/"scores.csv",scores)
                write(OUT/"pages.csv",pages)
        for i in ids:
            data.cache.pop(i)
    assert len(scores)==44 and len(pages)==4756
    assert len(index(pages,"recipe","arm","setting","page"))==4756
    save(OUT/"complete.json",dict(protocol=protocol,pages=sha(OUT/"pages.csv"),scores=sha(OUT/"scores.csv")))
    print("Verified routing evaluations",len(scores),len(pages),flush=True)


if __name__ == "__main__":
    run()
