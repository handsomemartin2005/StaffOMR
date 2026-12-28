"""Paired reads for the support-rest variant. All decisions are frozen.

Only changes to the adaptation labels are new. Teacher-free inference uses
the existing VSM / HVSM and the same reference network as every comparator.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import cv2
import torch

from acl_cohorts import OL, ROOT, load, save, sha, validate
from apply_eventnet_context import correct, model as rhythm_model
from eventnet_replay_dev import PANELS, COUNTS, SEED, DEST, rp, model, freeze, fresh, sc
from eventnet_rest_fit import OUT, RECIPES
from acl_ol_shift_consensus import SHIFT
from summarize_eventnet_dual import TEST, EVENT, rows, index, metrics, total, numbers, write


ALL = (*PANELS, *TEST)
READS = {"mixed5":["vsm","vsm4"],"target5":["vsm"],"target50":["hvsm4","context"]}
FIELDS = (*COUNTS,"reference_rest","predicted_rest","matches_rest",
          "gold_third","pred_third","hits_third","added","removed")
THIRD = Fraction(1,3)


def lock(data):
    dev, five, dev_protocol = freeze(data)
    fifty = sum(data.man["supports"][OL][str(SEED)][:50],[])
    assert len(fifty)==184 and five==fifty[:14]
    support = {5:five,50:fifty}
    for k, ids in support.items():
        assert set(ids)==load(OUT/("support"+str(k)+".json")).keys()
    source = rp.members()
    groups = {**dev, **{p:[r for r in source if r["panel"]==p] for p in TEST}}
    members = [r for pp in groups.values() for r in pp]
    assert len({r["id"] for r in members})==len(members)==2931
    assert len({r["work"] for r in members})==200
    assert not {data.rows[i]["work"] for i in fifty} & {r["work"] for r in members}
    done = load(OUT/"trained.json")
    for key, doc in zip(("protocol","training","support","shapes"),
                        ("training_protocol.json","training.csv","support_counts.csv","shape_audit.csv")):
        assert done[key]==sha(OUT/doc)
    previous = load(OUT/"training_protocol.json")
    assert previous["driver"]==sha(ROOT/"tools/eventnet_rest_fit.py")
    assert all(h==sha(ROOT/"tools"/(f+".py")) for f,h in previous["code"].items())
    trained = index(rows(OUT/"training.csv",12),"recipe","arm")
    for (recipe,arm), row in trained.items():
        current = OUT/"models"/recipe/arm
        assert sha(current/"selected.pt")==row["checkpoint"]
        assert row=={k:str(v) for k,v in load(current/"result.json")["info"].items()}
        prior = previous["anchors"][recipe+"/"+arm]
        assert (row["parent"],row["stream"],row["original"]) == (prior["parent"],prior["stream"],prior["baseline"])
    assert list(SHIFT)==[0,49,98,147]
    cfg = dict(driver=sha(Path(__file__)),trained=sha(OUT/"trained.json"),dev=dev_protocol,reads=READS,
               support=support[5],panels=list(ALL),seed=SEED,threshold=.25,
               cv2=cv2.__version__,torch=str(torch.__version__),precision=torch.get_float32_matmul_precision(),
               primary=previous["primary"],diagnostic=previous["diagnostic"],
               evaluation="Never replace the original runs. Check rests and pitched notes separately. "
                          "Keep ordinary HVSM4 and optional context rows separate. All predictions, no tuning.",
               code={f:sha(ROOT/"tools"/(f+".py")) for f in (
                    "eventnet_rest_fit","eventnet_replay_dev","eventnet_replay_controls","eventnet_source_replay",
                    "evaluate_eventnet_dual","acl_ol_shift_consensus","eventnet_rhythm_context",
                    "apply_eventnet_context","eventnet_context_check","score_eventnet_budgets")},
               rhythm=sha(DEST/"rhythm_context/context.pt"))
    path = OUT/"protocol.json"
    if not path.exists():
        save(path,cfg)
    assert load(path)==cfg
    return support,groups,trained,sha(path)


def rest_counts(events, gold):
    pred = Counter(sc.token(e[1],e[2]) for e in events)
    def rest(c):
        return sum(n for (pitch,d),n in c.items() if pitch=="R")

    def third(c):
        return sum(n for (pitch,d),n in c.items() if d==THIRD)

    hits = pred & gold
    return dict(reference_rest=rest(gold),predicted_rest=rest(pred),matches_rest=rest(hits),
                gold_third=third(gold),pred_third=third(pred),hits_third=third(hits))


def tally(tab, raw, data, trace):
    by_system,issues = fresh(raw,.25,tab)
    assert not issues and by_system.keys()==tab.keys()
    counts = defaultdict(Counter)
    for i,c in by_system.items():
        counts[tab[i]["page"]].update(c)
        counts[tab[i]["page"]].update(rest_counts(raw[i],data.gold(i)))
    for i,j,old,new,prob in trace:
        assert new==raw[i][j][2] and {old,new}=={"1/2","1/3"}
        counts[tab[i]["page"]]["added" if new=="1/3" else "removed"]+=1
    _, base = rp.score(tab,raw,data.gold,.25)
    assert counts.keys()==base.keys()
    assert all(numbers(c,EVENT)==numbers(base[pg],EVENT) for pg,c in counts.items())
    return {pg:numbers(c,FIELDS) for pg,c in counts.items()}


@torch.inference_mode()
def read(arm,recipe,panel,bank,data,tab,ids,widths,rhythm,ck,protocol):
    dest = OUT/"predictions"/panel/recipe/arm
    record = dest/"read.json"
    if not record.exists():
        net = model(arm,SEED)
        path = OUT/"models"/recipe/arm/"selected.pt"
        weights = torch.load(path,map_location="cpu",weights_only=True)
        assert weights["step"]==RECIPES[recipe][1] and weights["threshold"]==.25
        net.load_state_dict(weights["model"])
        views = rp.with_memory(net,data,ids,bank,recipe!="target5")
        del net
        predictions = {}
        for setting in READS[recipe]:
            trace = []
            if setting=="context":
                raw,edits = correct(old,widths,rhythm)
                trace = edits["edits"]
            else:
                candidates = views[0 if setting=="vsm" else -1]
                raw = {i:[e for e in events if e[0]>=.25] for i,events in candidates.items()}
                old = raw
            assert raw.keys()==tab.keys()
            counts = tally(tab,raw,data,trace)
            if setting=="context":
                for pg,c in counts.items():
                    assert all(c[f]==predictions["hvsm4"]["counts"][pg][f] for f in
                               ("inputs","tokens","reference","predicted","pitch_matches",
                                "reference_rest","predicted_rest","matches_rest","gold_third"))
            path = dest/(setting+".json")
            save(path,raw)
            predictions[setting] = dict(sha=sha(path),counts=counts)
        save(record,dict(panel=panel,recipe=recipe,arm=arm,checkpoint=ck,protocol=protocol,reads=predictions))
    doc = load(record)
    assert doc["protocol"]==protocol and doc["checkpoint"]==ck
    assert [doc[k] for k in ("panel","recipe","arm")]==[panel,recipe,arm]
    assert list(doc["reads"])==READS[recipe]
    for setting,block in doc["reads"].items():
        assert block["sha"]==sha(dest/(setting+".json"))
        pg = block["counts"]
        assert pg.keys()=={r["page"] for r in tab.values()}
        c = total(pg.values(),FIELDS)
        assert c["inputs"]==len(ids)
        header = dict(panel=panel,arm=arm,recipe=recipe,setting=setting)
        yield (dict(**header,pages=len(pg),predictions=block["sha"],checkpoint=ck,**c,**metrics(c)),
               [dict(**header,page=p,**v) for p,v in pg.items()])

@torch.inference_mode()
def run():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    cv2.setNumThreads(1)
    rp.setup()
    data = rp.Data()
    support,groups,training,protocol = lock(data)
    rhythm = rhythm_model()
    prepared, scores, pages = {}, [], []
    for panel in ALL:
        if panel=="main":
            prepared = rp.prepare(data)
        tab = {r["id"]:r for r in groups[panel]}
        for i,r in tab.items():
            validate(r)
            sc.R[i]=r
            assert sha((ROOT/r["reference"]).with_suffix(".lmx"))==r["lmx_sha256"]
        ids = prepared.get(panel) or rp.cache(data,groups[panel])
        assert set(ids)==tab.keys()
        banks = {k:rp.header_memory(data,v,ids,k==50) for k,v in support.items()}
        widths = {i:[im.shape[1] for (_,_,im,_),_ in data.cache[i]] for i in ids}
        for recipe,(k,steps,arms) in RECIPES.items():
            for arm in arms:
                ck = training[recipe,arm]["checkpoint"]
                for score,block in read(arm,recipe,panel,banks[k],data,tab,ids,widths,rhythm,ck,protocol):
                    scores.append(score)
                    pages.extend(block)
                    print(len(scores),"/ 147",panel,recipe,arm,score["setting"],round(score["event_f1"],4),
                          "rest",score["matches_rest"],score["predicted_rest"],score["reference_rest"],flush=True)
                write(OUT/"scores.csv",scores)
                write(OUT/"pages.csv",pages)
        for i in ids:
            data.cache.pop(i)
    assert len(scores)==147 and len(pages)==16422
    assert len(index(pages,"recipe","arm","setting","page"))==len(pages)
    save(OUT/"complete.json",dict(protocol=protocol,pages=sha(OUT/"pages.csv"),scores=sha(OUT/"scores.csv")))


if __name__=="__main__":
    run()
