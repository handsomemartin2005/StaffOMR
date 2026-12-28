"""Evaluate locked, source-only weights on the original OLiMPiC synthetic panels."""
from collections import Counter,defaultdict
from pathlib import Path

import cv2
import torch

from acl_cohorts import OL, ROOT, load, save, sha, validate
from acl_ol_shift_consensus import SHIFT
from eventnet_source_rest_fit import BASE, ARMS, SOURCE, folder, setup
from eventnet_rest_eval import rp, model, fresh, sc, FIELDS, SEED, rest_counts
from eventnet_dual_panels import SPEC
from summarize_eventnet_dual import TEST, EVENT, rows, write, metrics, index, numbers, total

OUT = SOURCE/"evaluation"
VIEWS = ("vsm","vsm4")


def lock(data):
    source,_,_,_,digest=setup(data)
    manifest=load(BASE/"trained.json")
    assert manifest==dict(protocol=digest,training=sha(BASE/"training.csv"))
    trained=index(rows(BASE/"training.csv",4),"arm")
    assert set(trained)=={(a,) for a in ARMS}
    for (arm,),row in trained.items():
        path=folder(arm)
        assert row["checkpoint"]==sha(path/"selected.pt") and row["result"]==sha(path/"result.json")
        assert row["threshold"]==str(load(path/"result.json")["threshold"])
    assert list(SHIFT)==[0,49,98,147]
    cfg=dict(driver=sha(Path(__file__)),trained=sha(BASE/"trained.json"),seed=SEED,views=list(VIEWS),
             panels=list(TEST),panel_hash=sha(SPEC),source=source,threshold="last-step source validation only",
             code={n:sha(ROOT/"tools"/(n+".py")) for n in ("eventnet_rest_eval","eventnet_source_rest_fit",
                 "score_eventnet_budgets","eventnet_source_replay","evaluate_eventnet_dual",
                 "acl_ol_shift_consensus","staff_query_lmx","staff_query_evaluate","acl_rescore")},
             torch=str(torch.__version__),opencv=cv2.__version__,precision=torch.get_float32_matmul_precision())
    expected=load(SOURCE.parent/"supplement/scored/protocol.json")["code"]
    for n in ("staff_query_lmx","staff_query_evaluate","acl_rescore"):
        assert cfg["code"][n]==expected[n+".py"]
    path=OUT/"protocol.json"
    if not path.exists():
        save(path,cfg)
    assert load(path)==cfg
    return source,trained,sha(path)


def tally(tab,raw,data,t):
    by_system,issues=fresh(raw,t,tab)
    assert not issues and by_system.keys()==tab.keys()
    counts=defaultdict(Counter)
    for i,c in by_system.items():
        assert all(e[0]>=t for e in raw[i])
        counts[tab[i]["page"]].update(c)
        counts[tab[i]["page"]].update(rest_counts(raw[i],data.gold(i)))
    _,base=rp.score(tab,raw,data.gold,t)
    assert counts.keys()==base.keys()
    assert all(numbers(c,EVENT)==numbers(base[pg],EVENT) for pg,c in counts.items())
    return {pg:numbers(c,FIELDS) for pg,c in counts.items()}


@torch.inference_mode()
def read(arm,panel,bank,data,tab,ids,row,protocol):
    recipe="source"
    dest=OUT/"predictions"/panel/recipe/arm
    record=dest/"read.json"
    t=float(row["threshold"])
    if not record.exists():
        net=model(arm,SEED)
        weights=torch.load(folder(arm)/"selected.pt",map_location="cpu",weights_only=True)
        assert weights["step"]==1200 and weights["threshold"]==t
        net.load_state_dict(weights["model"])
        views=rp.with_memory(net,data,ids,bank,True)
        del net
        predictions={}
        for name,candidates in zip(VIEWS,views,strict=True):
            raw={i:[e for e in events if e[0]>=t] for i,events in candidates.items()}
            assert raw.keys()==tab.keys()
            counts=tally(tab,raw,data,t)
            path=dest/(name+".json")
            save(path,raw)
            predictions[name]=dict(sha=sha(path),counts=counts)
        save(record,dict(panel=panel,recipe=recipe,arm=arm,checkpoint=row["checkpoint"],
                         protocol=protocol,threshold=t,reads=predictions))
    doc=load(record)
    assert doc["protocol"]==protocol and doc["checkpoint"]==row["checkpoint"] and doc["threshold"]==t
    assert [doc[k] for k in ("panel","recipe","arm")]==[panel,recipe,arm]
    assert list(doc["reads"])==list(VIEWS)
    for setting,block in doc["reads"].items():
        assert block["sha"]==sha(dest/(setting+".json"))
        pg=block["counts"]
        assert pg.keys()=={r["page"] for r in tab.values()}
        c=total(pg.values(),FIELDS)
        assert c["inputs"]==len(ids)
        header=dict(panel=panel,arm=arm,recipe=recipe,setting=setting)
        yield (dict(**header,pages=len(pg),predictions=block["sha"],checkpoint=row["checkpoint"],
                    threshold=t,**c,**metrics(c)),[dict(**header,page=p,**v) for p,v in pg.items()])


@torch.inference_mode()
def run():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    cv2.setNumThreads(1)
    rp.setup()
    data=rp.Data()
    source,trained,protocol=lock(data)
    prepared=rp.prepare(data)
    scores,pages=[],[]
    for panel in TEST:
        tab={r["id"]:r for r in rp.members() if r["panel"]==panel}
        for i,r in tab.items():
            validate(r)
            sc.R[i]=r
            assert sha((ROOT/r["reference"]).with_suffix(".lmx"))==r["lmx_sha256"]
        ids=prepared.get(panel) or rp.cache(data,list(tab.values()))
        assert set(ids)==tab.keys() and not set(ids)&set(source)
        bank=rp.header_memory(data,source,ids,False)
        for arm in ARMS:
            for score,block in read(arm,panel,bank,data,tab,ids,trained[arm,],protocol):
                scores.append(score)
                pages.extend(block)
                print(len(scores),"/ 32",panel,arm,score["setting"],round(score["event_f1"],4),
                      "rest",score["matches_rest"],score["predicted_rest"],score["reference_rest"],flush=True)
            write(OUT/"scores.csv",scores)
            write(OUT/"pages.csv",pages)
        for i in ids:
            data.cache.pop(i)
    assert len(scores)==32 and len(pages)==3256
    assert len(index(pages,"recipe","arm","setting","page"))==len(pages)
    save(OUT/"complete.json",dict(protocol=protocol,pages=sha(OUT/"pages.csv"),scores=sha(OUT/"scores.csv")))


if __name__=="__main__":
    run()
