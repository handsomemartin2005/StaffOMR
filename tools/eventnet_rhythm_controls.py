"""Post-hoc lower-complexity controls. Apply identical switches to four frozen models.

Reuse dual and shared predictions/edits. The degenerate all-eighth rule checks
how much the event metric rewards copying the dominant rhythm. Never deploy it.
"""
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import torch

from acl_cohorts import D, ROOT, load, sha, save
from eventnet_dual_panels import ARMS, SPEC, rows as members
from eventnet_dual_rhythm import MODEL, LocalRhythm, eligible, revise
from eventnet_rhythm_check import OUT as FIRST, baseline, edit, freeze as locked
from score_eventnet_dual import TEST, sc
from score_eventnet_rhythm import values
from summarize_eventnet_dual import DATA, RAW, DEV_FIELDS, metrics, write, total, numbers, rows

OUT = DATA/"rhythm_controls"


def freeze():
    assert locked()==load(FIRST/"complete.json")["protocol"]
    for item in ("pages","scores"):
        assert sha(FIRST/(item+".csv"))==load(FIRST/"complete.json")[item]
    cfg = dict(previous=sha(FIRST/"complete.json"), driver=sha(Path(__file__)), model=sha(MODEL),
               mode="exploratory 50-page HVSM4 test-set controls after observing prior results",
               rules=["base","remove","all"], threshold=.25,
               all_rule="change all eligible triplet eighth notes to ordinary eighths. No new outputs.",
               inputs={f"{p}/{a}":[sha(v) for v in baseline(p,a)] for p in TEST for a in ARMS})
    path=OUT/"protocol.json"
    if path.exists():
        assert load(path)==cfg
    else:
        save(path,cfg)
    return sha(path)


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    lock = freeze()
    model = LocalRhythm().cuda().eval()
    model.load_state_dict(torch.load(MODEL,weights_only=True,map_location="cpu"))
    orig = load(D/"manifest.json")["rows"]
    assert sha(D/"manifest.json")==load(SPEC)["source"]
    first = {(r["panel"],r["arm"]):r["edits_file"] for r in rows(FIRST/"scores.csv",16)}
    detail, result = [], []
    for panel in TEST:
        group = [r for r in members() if r["panel"]==panel]
        for r in group:
            sc.R[r["id"]] = r
            assert sha(ROOT/r["image"])==r["image_sha256"] and sha(ROOT/r["reference"])==r["reference_sha256"]
            assert sha((ROOT/r["reference"]).with_suffix(".lmx"))==r["lmx_sha256"]
        for arm in ARMS:
            prior = (panel,arm) in first
            path,src = baseline(panel,arm)
            scores = load(path)["systems"]
            pred = {i:[e for e in items if e[0]>=.25] for i,items in load(src).items()}
            assert pred.keys()==scores.keys()=={r["id"] for r in group}
            log = (FIRST if prior else OUT)/panel/(arm+".json")
            if prior:
                assert first[panel,arm]==sha(log)
            elif not log.exists():
                save(log,dict(protocol=lock,source=sha(src),**edit(model,pred,group,orig)))
            record = load(log)
            assert record["source"]==sha(src)
            assert record["protocol"]==(sha(FIRST/"protocol.json") if prior else lock)
            edits = {(i,n):p for i,n,p in record["edits"]}
            assert len(edits)==len(record["edits"]) and all(p<.25 for p in edits.values())
            by_page = {rule:defaultdict(Counter) for rule in (["all"] if prior else ["base","remove","all"])}
            eligible_count = 0
            for r in group:
                i = r["id"]
                events = pred[i]
                candidates = {n for n,e in enumerate(events) if e[2]=="1/3" and eligible(e[-1])}
                eligible_count += len(candidates)
                if not prior:
                    stats = values(i,events)
                    assert all(stats[k]==scores[i][k] for k in stats if k in RAW)
                for rule,block in by_page.items():
                    chosen = [n for n in candidates if rule=="all" or rule=="remove" and (i,n) in edits]
                    if chosen:
                        new = list(events)
                        for n in chosen:
                            new[n]=revise(events[n],0. if rule=="all" else edits[i,n])
                            assert new[n][2]=="1/2"
                        v=values(i,new)
                        v["removed"]=len(chosen)
                    elif prior:
                        v = {**scores[i],"gold_third":sum(n for (_,d),n in sc.gold(i).items() if str(d)=="1/3"),
                             "pred_third":0,"hits_third":0}
                        assert not any(e[2]=="1/3" for e in events)
                    else:
                        v=stats
                    block[r["page"]].update(v)
            assert record["eligible"]==eligible_count
            for rule,pages in by_page.items():
                head=dict(panel=panel,arm=arm,method=rule)
                for name,c in pages.items():
                    detail.append(dict(**head,page=name,**numbers(c,DEV_FIELDS),**metrics(c)))
                counts = total(pages.values(),DEV_FIELDS)
                assert counts["removed"]==dict(base=0,remove=len(edits),all=eligible_count)[rule]
                if rule=="all":
                    assert counts["pred_third"]==counts["hits_third"]==0
                result.append(dict(**head,pages=len(pages),eligible=eligible_count,edits_file=sha(log),
                                   **counts,**metrics(counts)))
                print(panel,arm,rule,round(metrics(counts)["event_f1"],3),counts["removed"],flush=True)
            write(OUT/"scores.csv",result)
            write(OUT/"pages.csv",detail)
    assert len(detail)==407*8 and len(result)==32
    save(OUT/"complete.json",dict(protocol=lock,pages=sha(OUT/"pages.csv"),scores=sha(OUT/"scores.csv")))


if __name__=="__main__":
    run()
