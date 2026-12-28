"""Fixed-weight five-page replication on all 375 OLiMPiC development pages.

A separate development check, not a new test set. No new fits and no tuning.
Reuse the four original dev30 support-only VSM runs, including their SER.
"""
from collections import Counter,defaultdict
from pathlib import Path
import cv2
import torch

from eventnet_replay_controls import (OUT as MIX, PREV, MODELS, model, reused, SEED, DEST,
                                     stage, OLD, rp, sc, fresh)
from eventnet_dual_dev import DEV
from eventnet_rhythm_holdout import SPEC
from acl_cohorts import OL, ROOT, load, save, sha
from summarize_eventnet_dual import (DEV as PANELS, EVENT, ARMS, rows, index, metrics, total, numbers, write)
from summarize_eventnet_additions import COUNTS

OUT=DEST/"replay_dev"


def weight(a,mode):
    if mode=="target":
        return stage(a,5)/"selected.pt"
    return (PREV if reused(a,5) else MIX)/"models"/a/"mixed5"/"selected.pt"


def existing(panel,a,mode):
    return panel=="dev30" and a in ARMS and mode=="target"


def input_path(panel,a,mode):
    if existing(panel,a,mode):
        return DEST/"supplement/eventnet/dev30/five"/a/"vsm.json"
    return OUT/"predictions"/panel/mode/(a+".json")


def freeze(data):
    dev=load(DEV)
    last=load(SPEC)
    cfg=load(DEST/"rhythm_context/protocol.json")
    assert cfg["development"]==sha(DEV)==last["dev"] and cfg["last"]==sha(SPEC)
    groups={p:dev[p] if p in dev else last["rows"] for p in PANELS}
    inputs=[r for block in groups.values() for r in block]
    assert len(inputs)==len({r["id"] for r in inputs})==1438
    assert len({r["page"] for r in inputs})==375
    cut={r["work"] for r in inputs}
    assert len(cut)==100
    assert not cut&{r["work"] for r in rp.members() if r["panel"]!="dev30"}
    assert not cut&{data.rows[i]["work"] for i in dev["support"]}
    assert dev["support"]==sum(data.man["supports"][OL][str(SEED)],[])
    support=sum(data.man["supports"][OL][str(SEED)][:5],[])
    assert len(support)==14
    parent=load(MIX/"protocol.json")
    assert parent["driver"]==sha(ROOT/"tools/eventnet_replay_controls.py")
    assert parent["score_driver"]==sha(ROOT/"tools/score_eventnet_budgets.py")
    assert parent["scorer"]==sha(OLD/"protocol.json")
    code=load(OLD/"protocol.json")["code"]
    for f in ("staff_query_lmx.py","staff_query_evaluate.py","acl_rescore.py"):
        assert sha(ROOT/"tools"/f)==code[f]
    assert sha(ROOT/".local-tools/olimpic-icdar24/app/linearization/Linearizer.py")==code["Linearizer.py"]
    mixed=index(rows(MIX/"training.csv",20),"arm","shots")
    assert sha(MIX/"training.csv")==load(MIX/"complete.json")["training"]
    prior=index(rows(DEST/"matched/training.csv",35),"arm","shots","steps")
    checkpoints={}
    for a in MODELS:
        for mode in ("target","mixed"):
            ref=prior[a,"5","120"] if mode=="target" else mixed[a,"5"]
            h=sha(weight(a,mode))
            assert h==ref["checkpoint"] and float(ref["threshold"])==.25
            checkpoints[a+"/"+mode]=h
    config=dict(driver=sha(Path(__file__)),development=sha(DEV),remaining=sha(SPEC),
                replay=sha(MIX/"complete.json"),checkpoints=checkpoints,shots=5,steps=120,threshold=.25,
                systems=1438,pages=375,works=100,panels=list(PANELS),regimes=["mixed","target"],
                primary="dual mixed vs shared mixed, same five-page VSM and 120 steps. Count all works.",
                other="dual mixed vs CNN mixed, swap mixed and dual target. Report all ten cells.",
                interpretation="development follow-up with fixed weights after the test diagnostics")
    path=OUT/"protocol.json"
    if path.exists():
        assert config==load(path)
    else:
        save(path,config)
    return groups,support,sha(path)


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    rp.setup()
    data=rp.Data()
    groups,support,lock=freeze(data)
    scores,pages=[],[]
    for panel,group in groups.items():
        tab={r["id"]:r for r in group}
        for i,r in tab.items():
            sc.R[i]=r
            assert sha((ROOT/r["reference"]).with_suffix(".lmx"))==r["lmx_sha256"]
        ids=rp.cache(data,group)
        bank=rp.header_memory(data,support,ids,False)
        for mode in ("mixed","target"):
            for a in MODELS:
                path=input_path(panel,a,mode)
                ck=weight(a,mode)
                meta=dict(protocol=lock,checkpoint=sha(ck))
                prior=existing(panel,a,mode)
                record=OUT/"counts"/panel/mode/(a+".json")
                if not record.exists():
                    if prior:
                        audit=load(OLD/panel/"five"/a/"vsm.json")
                        assert sha(path)==audit["source"]["sha256"] and not audit["failures"]
                        assert meta["checkpoint"]==load(path.parent/"result.json")["checkpoint"]
                        details=audit["systems"]
                    else:
                        if not path.exists():
                            net=model(a,SEED)
                            state=torch.load(ck,map_location="cpu",weights_only=True)
                            assert state["threshold"]==.25
                            net.load_state_dict(state["model"])
                            pred=rp.with_memory(net,data,ids,bank,False)[0]
                            save(path,{i:[e for e in ev if e[0]>=.25] for i,ev in pred.items()})
                            del net
                        details,problems=fresh(load(path),.25,tab)
                        assert not problems,problems
                    assert details.keys()==tab.keys()
                    counts=defaultdict(Counter)
                    for i,v in details.items():
                        counts[tab[i]["page"]].update(v)
                    counts={i:numbers(v,COUNTS) for i,v in counts.items()}
                    ref,units=rp.score(tab,load(path),data.gold,.25)
                    assert all(numbers(units[i],EVENT)==numbers(v,EVENT) for i,v in counts.items())
                    save(record,dict(**meta,predictions=sha(path),counts=counts))
                doc=load(record)
                assert all(doc[f]==v for f,v in meta.items()) and doc["predictions"]==sha(path)
                items=doc["counts"]
                assert items.keys()=={r["page"] for r in group}
                c=total(items.values(),COUNTS)
                head=dict(arm=a,mode=mode,panel=panel)
                pages.extend(dict(**head,page=i,**v,**metrics(v)) for i,v in items.items())
                scores.append(dict(**head,reuse=int(prior),pages=len(items),checkpoint=sha(ck),
                                   predictions=sha(path),**c,**metrics(c)))
                print(panel,mode,a,round(metrics(c)["event_f1"],3),flush=True)
                write(OUT/"pages.csv",pages)
                write(OUT/"scores.csv",scores)
        for i in ids:
            data.cache.pop(i)
    assert len(scores)==30 and len(pages)==3750
    save(OUT/"complete.json",dict(protocol=lock,scores=sha(OUT/"scores.csv"),pages=sha(OUT/"pages.csv")))


if __name__=="__main__":
    if not (OUT/"complete.json").exists():
        run()
    done=load(OUT/"complete.json")
    spec=load(OUT/"protocol.json")
    assert done["protocol"]==sha(OUT/"protocol.json") and spec["driver"]==sha(Path(__file__))
    for r in rows(OUT/"scores.csv",30):
        p,a,m=r["panel"],r["arm"],r["mode"]
        assert sha(input_path(p,a,m))==r["predictions"]
        assert sha(weight(a,m))==r["checkpoint"]==spec["checkpoints"][a+"/"+m]
    print("Verified 30 development reads including 4 prior dev30 predictions.")
