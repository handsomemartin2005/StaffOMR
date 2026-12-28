"""Matched, low-label replay controls. Reuse the recorded 1/5-page cells.

Post-hoc only. Report all four support sizes, no tuning or selection.
Use the exact same training function, sampler and decoder as the first replay.
"""
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import cv2
import torch

import eventnet_source_replay as rp
from acl_cohorts import D, ROOT, OL, load, save, sha
from eventnet_matched_views import MODELS, plain, swap, stage, SEED, DEST, verify
from eventnet_dual_panels import SPEC, rows as members
from score_eventnet_budgets import sc, fresh, OLD
from summarize_eventnet_additions import COUNTS
from summarize_eventnet_dual import TEST, EVENT, index, rows, total, metrics, write, numbers

OUT=DEST/"replay_controls"
PREV=DEST/"replay"
SIZES={5:14,1:4,10:34,20:70}
OLD_MODELS=("grammar","dual")


def model(arm,seed):
    return (swap if arm=="swap" else plain)(arm,seed)


def reused(arm,k):
    return arm in OLD_MODELS and k in (1,5)


def lock(data):
    ids,old=rp.setup_study(data)
    source=index(rows(DEST/"matched/training.csv",35),"arm","shots","steps")
    for k,n in SIZES.items():
        parts=data.man["supports"][OL][str(SEED)][:k]
        selected=sum(parts,[])
        assert len(selected)==n and len({data.rows[i]["work"] for i in selected})==k
        assert all(not data.rows[i]["test"] for i in selected)
        assert set(selected).isdisjoint(ids[0])
        if k in ids:
            assert ids[k]==selected
        ids[k]=selected
    origin={}
    for arm in MODELS:
        for k in ids:
            stage_dir=stage(arm,k)
            info=verify(stage_dir,arm,ids[k],120 if k else 1200,stage(arm,0) if k else None)
            assert info["threshold"]==.25
            assert info["checkpoint"]==source[arm,str(k),"120" if k else "0"]["checkpoint"]
            if not k:
                origin[arm]=info["checkpoint"]
    code=load(OLD/"protocol.json")["code"]
    for file in ("staff_query_lmx.py","staff_query_evaluate.py","acl_rescore.py"):
        assert sha(ROOT/"tools"/file)==code[file]
    assert code["Linearizer.py"]==sha(ROOT/".local-tools/olimpic-icdar24/app/linearization/Linearizer.py")
    assert sha(ROOT/"tools/eventnet_attribute_swap.py")==load(DEST/"matched/protocol.json")["controls"]
    spec=dict(driver=sha(Path(__file__)),replay=old,origin=origin,models=MODELS,
              sizes={str(k):v for k,v in SIZES.items()},seed=SEED,steps=120,batch=24,lr=.00035,
              test=list(TEST),primary="5 pages: dual vs parameter-matched mean under identical replay",
              secondary="1, 10 and 20 pages. All compared with target-only and original CNN.",
              view="single VSM, support only, 6 tiles per domain per update, final weights",
              purpose="post-hoc low-label controls. No winner selection or replacements.",
              inherited=["grammar/1","dual/1","grammar/5","dual/5"],manifest=sha(SPEC),
              scorer=sha(OLD/"protocol.json"),score_driver=sha(ROOT/"tools/score_eventnet_budgets.py"),
              parents={n:sha(DEST/n/"complete.json") for n in ("matched","replay","sequence/replay","sequence/matched")})
    path=OUT/"protocol.json"
    if path.exists():
        assert spec==load(path)
    else:
        save(path,spec)
    return ids,sha(path)


def train(data,ids,protocol):
    old=index(rows(PREV/"training.csv",6),"arm","mode")
    records=[]
    with patch.object(rp,"OUT",OUT),patch.object(rp,"build",model):
        for k in SIZES:
            for arm in MODELS:
                if reused(arm,k):
                    r=load(PREV/"models"/arm/("mixed"+str(k))/"result.json")["training"]
                    assert {f:str(v) for f,v in r.items()}==old[arm,"mixed"+str(k)]
                else:
                    r=rp.fit(data,arm,k,ids,protocol)
                records.append(dict(**r,reuse=int(reused(arm,k))))
            assert len({r["stream"] for r in records if r["shots"]==k})==1
            write(OUT/"training.csv",records)
    return {(r["arm"],r["shots"]):r for r in records}


@torch.inference_mode()
def evaluate(data,ids,protocol,training):
    initial=rp.prepare(data)
    original=members()
    reused_pages=index(rows(DEST/"sequence/replay/pages.csv"),"panel","arm","setting","page")
    scores,pages=[],[]
    for panel in TEST:
        group=[r for r in original if r["panel"]==panel]
        tab={r["id"]:r for r in group}
        for i,r in tab.items():
            sc.R[i]=r
            ref=ROOT/r["reference"]
            assert r["reference_sha256"]==sha(ref) and r["lmx_sha256"]==sha(ref.with_suffix(".lmx"))
        targets=initial.get(panel) or rp.cache(data,group)
        assert set(targets)==tab.keys() and not set(targets)&set(ids[0]+ids[20])
        assert not {data.rows[i]["work"] for i in ids[20]}&{r["work"] for r in group}
        for k in SIZES:
            bank=rp.header_memory(data,ids[k],targets,False)
            mode="mixed"+str(k)
            for arm in MODELS:
                cached=reused(arm,k)
                base=PREV if cached else OUT
                ck=base/"models"/arm/mode/"selected.pt"
                h=training[arm,k]["checkpoint"]
                assert h==sha(ck)
                dest=base/"predictions"/panel/arm/mode
                path=dest/(str(k)+".json")
                marker=dest/(str(k)+"_hash.json")
                if not marker.exists():
                    assert not cached
                    net=model(arm,SEED)
                    state=torch.load(ck,map_location="cpu",weights_only=True)
                    net.load_state_dict(state["model"])
                    assert state["threshold"]==.25
                    pred=rp.with_memory(net,data,targets,bank,False)[0]
                    save(path,{i:[e for e in notes if e[0]>=.25] for i,notes in pred.items()})
                    save(marker,dict(protocol=protocol,predictions=sha(path),checkpoint=h))
                    del net
                tag=sha(PREV/"protocol.json") if cached else protocol
                assert load(marker)==dict(protocol=tag,predictions=sha(path),checkpoint=h)
                head=dict(panel=panel,arm=arm,shots=k)
                part=OUT/"parts"/panel/arm/(str(k)+".json")
                if not part.exists():
                    if cached:
                        counts={r["page"]:numbers(reused_pages[panel,arm,mode+"_"+str(k),r["page"]],COUNTS)
                                for r in group}
                    else:
                        pred=load(path)
                        assert pred.keys()==tab.keys()
                        details,problems=fresh(pred,.25,tab)
                        assert not problems,problems
                        counts=defaultdict(Counter)
                        for i,c in details.items():
                            counts[tab[i]["page"]].update(c)
                        counts={p:numbers(v,COUNTS) for p,v in counts.items()}
                        ref,refpages=rp.score(tab,pred,data.gold,.25)
                        assert numbers(ref,EVENT)==total(counts.values(),EVENT)
                        assert all(numbers(refpages[i],EVENT)==numbers(v,EVENT) for i,v in counts.items())
                    save(part,dict(protocol=protocol,predictions=sha(path),counts=counts))
                block=load(part)
                assert block["protocol"]==protocol and block["predictions"]==sha(path)
                section=block["counts"]
                assert section.keys()=={r["page"] for r in group}
                pages.extend(dict(**head,page=p,**v,**metrics(v)) for p,v in section.items())
                c=total(section.values(),COUNTS)
                assert c["inputs"]==len(targets)
                scores.append(dict(**head,checkpoint=h,reuse=int(cached),predictions=sha(path),pages=len(section),
                                   **c,**metrics(c)))
                print(panel,arm,k,round(metrics(c)["event_f1"],4),round(metrics(c)["ser"],4),flush=True)
            write(OUT/"pages.csv",pages)
            write(OUT/"scores.csv",scores)
        for i in targets:
            data.cache.pop(i)
    assert len(scores)==80 and len(pages)==8140
    save(OUT/"complete.json",dict(protocol=protocol,**{k:sha(OUT/(k+".csv")) for k in ("training","pages","scores")}))


def check():
    marker=load(OUT/"complete.json")
    assert marker["protocol"]==sha(OUT/"protocol.json") and load(OUT/"protocol.json")["driver"]==sha(Path(__file__))
    for r in rows(OUT/"scores.csv",80):
        a,k=r["arm"],r["shots"]
        base=PREV if reused(a,int(k)) else OUT
        root=base/"models"/a/("mixed"+k)
        assert sha(root/"selected.pt")==r["checkpoint"]==load(root/"result.json")["training"]["checkpoint"]
        dest=base/"predictions"/r["panel"]/a/("mixed"+k)
        assert sha(dest/(k+".json"))==r["predictions"]==load(dest/(k+"_hash.json"))["predictions"]
    print("Verified 20 replay checkpoints and 80 prediction files including 16 pre-existing panels.",flush=True)


if __name__=="__main__":
    if not (OUT/"complete.json").exists():
        cv2.setNumThreads(1)
        rp.setup()
        data=rp.Data()
        ids,protocol=lock(data)
        training=train(data,ids,protocol)
        evaluate(data,ids,protocol,training)
    check()
