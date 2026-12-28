"""Evaluate the two single-run homogeneous controls on the frozen OLiMPiC panels."""
from pathlib import Path
import cv2
import torch
from divisi_same_encoder import (ARMS, OUT, OL, ROOT, SEED, THRESHOLD, build, folder,
                                 rp, save, sha, load, rows, index, write)
from acl_cohorts import validate, D
from run_eventnet_dual import configure
from eventnet_rest_eval import sc, tally, FIELDS
from summarize_eventnet_dual import TEST, total, metrics

EVAL=OUT/"evaluation"


def panels(data):
    members=rp.members()
    groups={p:[r for r in members if r["panel"]==p] for p in TEST}
    allrows=sum(groups.values(),[])
    assert len({r["page"] for r in allrows})==407 and len({r["id"] for r in allrows})==1493
    works={r["work"] for r in allrows}
    five=sum(data.man["supports"][OL][str(SEED)][:5],[])
    source=data.man["folds"][OL]["train"]["480"]
    assert len(works)==100 and not works.intersection(data.rows[i]["work"] for i in five)
    assert len(five)==14 and len(source)==480 and not any(data.rows[i]["test"] for i in source+five)
    prepared=rp.prepare(data)
    for panel,group in groups.items():
        tab={r["id"]:r for r in group}
        for i,r in tab.items():
            validate(r)
            sc.R[i]=r
            assert sha((ROOT/r["reference"]).with_suffix(".lmx"))==r["lmx_sha256"]
        ids=prepared.get(panel) or rp.cache(data,group)
        assert set(ids)==set(tab)
        yield panel,tab,ids,{0:source,5:five}
        for i in ids:
            data.cache.pop(i)


def main():
    assert __debug__
    cv2.setNumThreads(1)
    configure()
    done=load(OUT/"trained.json")
    for k,f in [("sources","sources.csv"),("training","training.csv"),("protocol","protocol.json")]:
        assert done[k]==sha(OUT/f)
    assert load(OUT/"protocol.json")["driver"]==sha(ROOT/"tools/divisi_same_encoder.py")
    data=rp.Data()
    spec=dict(trained=sha(OUT/"trained.json"),driver=sha(Path(__file__)),manifest=sha(D/"manifest.json"),
              reference=data.man["frozen"],threshold=THRESHOLD,views=[4,1],
              code={k:sha(ROOT/"tools"/(k+".py")) for k in
                    ("evaluate_eventnet_dual","acl_ol_shift_consensus","staff_query_model","eventnet_rest_eval")})
    if not (EVAL/"protocol.json").exists():
        save(EVAL/"protocol.json",spec)
    assert load(EVAL/"protocol.json")==spec
    pages=[]
    for panel,tab,ids,pools in panels(data):
        for k in (5,0):
            bank=rp.header_memory(data,pools[k],ids,False)
            for arm in ARMS:
                file=folder(arm,k)/"selected.pt"
                record=index(rows(OUT/("training.csv" if k else "sources.csv"),2),"arm")[arm,]
                assert sha(file)==record["checkpoint"]
                base=EVAL/panel/str(k)/arm
                if not (base/"result.json").exists():
                    model=build(arm)
                    weights=torch.load(file,map_location="cpu",weights_only=True)
                    assert weights["step"]==(120 if k else 1200)
                    model.load_state_dict(weights["model"],strict=True)
                    raw=rp.with_memory(model.eval(),data,ids,bank,k==0)[-1]
                    events={i:[e for e in ev if e[0]>=THRESHOLD] for i,ev in raw.items()}
                    counts=tally(tab,events,data,[])
                    save(base/"events.json",events)
                    save(base/"result.json",dict(pages=counts,checkpoint=sha(file),
                        predictions=sha(base/"events.json"),protocol=sha(EVAL/"protocol.json")))
                info=load(base/"result.json")
                assert info["predictions"]==sha(base/"events.json") and info["checkpoint"]==sha(file)
                assert info["protocol"]==sha(EVAL/"protocol.json")
                c=total(info["pages"].values(),FIELDS)
                print(panel,k,arm,metrics(c),flush=True)
                pages.extend(dict(panel=panel,shots=k,arm=arm,page=p,**v) for p,v in info["pages"].items())
                write(EVAL/"pages.csv",pages)
    scores=[]
    for arm in ARMS:
        for k in (0,5):
            for name,n,g in [("main",10,1798),("full",407,95369)]:
                block=[r for r in pages if r["arm"]==arm and r["shots"]==k and (name=="full" or r["panel"]==name)]
                assert len(block)==len({r["page"] for r in block})==n
                c=total(block,FIELDS)
                assert c["reference"]==g
                scores.append(dict(arm=arm,shots=k,panel=name,**c,**metrics(c)))
    write(EVAL/"scores.csv",scores)
    save(EVAL/"complete.json",{k:sha(EVAL/k) for k in ("protocol.json","scores.csv","pages.csv")})


if __name__=="__main__":
    main()
