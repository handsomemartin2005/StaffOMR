"""Original workspace integrity checks for all post-study experiments."""
from pathlib import Path
import json

from summarize_eventnet_dual import DATA, TEST, ARMS, rows, sha, load, index, write

ROOT=DATA.parents[2]
TOOLS=ROOT/"tools"
D=DATA.parent
OL="OLiMPiC"


def locked(name,driver):
    base=DATA/name
    marker=load(base/"complete.json")
    path=base/"protocol.json"
    protocol=load(path)
    assert marker["protocol"]==sha(path) and protocol["driver"]==sha(TOOLS/(driver+".py"))
    for field in ("training","pages","scores"):
        if field in marker and isinstance(marker[field],str):
            assert marker[field]==sha(base/(field+".csv"))
    return marker["protocol"]


def pairs():
    root=DATA/"matched"
    tag=locked("matched","eventnet_matched_views")
    prior=index(rows(DATA/"training.csv",28),"arm","shots","steps")
    train=index(rows(root/"training.csv",35),"arm","shots","steps")
    places={}
    for k,r in train.items():
        a,n,s=k
        if a=="swap":
            folder=DATA/("long" if s=="720" else "short")/a/OL/"77142_480"/a/("source" if n=="0" else "shot"+n)
        else:
            folder=ROOT/prior[k]["path"]
        assert sha(folder/"selected.pt")==r["checkpoint"]
        info=load(folder/"result.json")
        assert info["checkpoint"]==r["checkpoint"] and info["sample_stream"]==r["stream"]
        places[k]=folder
    prev={r["sha256"]:ROOT/r["path"] for name in ("eval","control","supplement/eventnet")
          for r in rows(DATA/name/"scores.csv")}
    results=[]
    for r in rows(root/"scores.csv",240):
        p,a,k,n,s=[r[f] for f in ("panel","arm","shots","steps","setting")]
        t=train[a,k,n]
        dest=root/p/a/(k+"_"+n)
        link=load(dest/"results.json")
        assert tag==link["protocol"] and link["checkpoint"]==t["checkpoint"]
        h=link["outputs"][s]
        path=(prev.get(h,places[a,k,n]/"OLiMPiC_predictions.json") if int(r["reuse"])
              else dest/(s+".json"))
        assert sha(path)==h==r["predictions"]
        results.append(("matched",p,a,k+"_"+n+"_"+s,h,link["checkpoint"]))
    base=DATA/"one_page"
    single=locked("one_page","eventnet_one_page")
    for r in rows(base/"scores.csv",30):
        p,a,k,m=[r[f] for f in ("panel","arm","shots","bank")]
        dest=base/p/a/k
        info=load(dest/(m+"_hash.json"))
        assert info["checkpoint"]==train[a,k,str(int(k)*120)]["checkpoint"]
        assert info["protocol"]==single and info["predictions"]==sha(dest/(m+".json"))==r["predictions"]
        results.append(("one_page",p,a,k+"_"+m,info["predictions"],info["checkpoint"]))
    return results


def small():
    root=DATA/"source_budget"
    tag=locked("source_budget","eventnet_source_budget")
    configs=index(rows(root/"training.csv",8),"arm","size")
    result=[]
    for r in rows(root/"scores.csv",96):
        p,a,k,s=[r[f] for f in ("panel","arm","size","setting")]
        ref=configs[a,k]
        folder=root/"predictions"/p/k/a
        link=load(folder/"result.json")
        assert link["checkpoint"]==ref["checkpoint"] and link["protocol"]==tag
        suffix=Path(OL)/(ref["seed"]+"_"+k)/a/"source"
        src=(D/"runs" if a=="grammar" else root)/suffix
        assert sha(src/"selected.pt")==ref["checkpoint"]
        path=folder/(s+".json")
        if int(r["reuse"]):
            if s=="raw":
                path=src/(OL+"_predictions.json") if p=="main" else D/"replication"/suffix/"predictions.json"
            else:
                assert a=="grammar" and s=="vsm" and k=="240"
                path=D/"ol_adapt_v2/low/240_0"/ref["seed"]/(p+".json")
        assert sha(path)==r["predictions"]==link["hashes"][s]
        result.append(("source_budget",p,a,k+"_"+s,r["predictions"],ref["checkpoint"]))
    return result


def replay():
    root=DATA/"replay"
    tag=locked("replay","eventnet_source_replay")
    train=index(rows(root/"training.csv",6),"arm","mode")
    for (a,m),r in train.items():
        dest=root/"models"/a/m
        assert sha(dest/"selected.pt")==r["checkpoint"]
        training=load(dest/"result.json")
        assert training["protocol"]==tag and {k:str(v) for k,v in training["training"].items()}==r
        assert sum(training["counts"].values())==2880
    cfg=load(root/"protocol.json")
    result=[]
    for r in rows(root/"scores.csv",56):
        p,a,m,k=[r[f] for f in ("panel","arm","mode","bank")]
        folder=root/"predictions"/p/a/m
        link=load(folder/(k+"_hash.json"))
        assert tag==link["protocol"] and link["checkpoint"]==r["checkpoint"]
        if (a,m) in train:
            assert link["checkpoint"]==train[a,m]["checkpoint"]
        else:
            assert link["checkpoint"]==cfg["origin"][a+("/0" if m=="source" else "/5")]
        assert r["predictions"]==sha(folder/(k+".json"))==link["predictions"]
        result.append(("replay",p,a,m+"_"+k,r["predictions"],r["checkpoint"]))
    return result


def rhythm():
    versions={"rhythm_check_v2":"eventnet_rhythm_check","rhythm_controls":"eventnet_rhythm_controls",
              "rhythm_context":"eventnet_rhythm_context","context_check":"eventnet_context_check",
              "context_ablation":"eventnet_context_ablation"}
    locks={k:locked(k,v) for k,v in versions.items()}
    for panel in TEST:
        for a in ARMS:
            key=panel+"/"+a
            f=load(DATA/"supplement/scored"/panel/"fifty"/a/"hvsm4.json")["source"]
            digest=sha(ROOT/f["file"])
            assert f["sha256"]==digest
            sub="rhythm_check_v2" if a in ("dual","shared") else "rhythm_controls"
            for name in (sub,"context_check"):
                path=DATA/name/panel/(a+".json")
                item=load(path)
                assert item["source"]==digest and item["protocol"]==locks[name]
                if name=="context_check":
                    rec=load(DATA/name/"complete.json")["markers"][key]
                    assert rec["edits"]==sha(path) and len(item["edits"])==rec["modified"]
                else:
                    ref=[r for r in rows(DATA/name/"scores.csv") if r["panel"]==panel and r["arm"]==a]
                    assert all(v["edits_file"]==sha(path) for v in ref) and ref
    path=DATA/"rhythm_context"
    assert load(path/"fit.json")["checkpoint"]==sha(path/"context.pt")
    for rel,h in load(path/"complete.json")["pieces"].items():
        folder=path/rel
        assert sha(folder/"complete.json")==h
        meta=load(folder/"complete.json")
        assert meta["model"]==sha(path/"context.pt") and meta["edits"]==sha(folder/"edits.json")
        assert meta["pages"]==sha(folder/"pages.csv") and meta["protocol"]==locks["rhythm_context"]
    folder=DATA/"context_ablation"
    for label,h in load(folder/"complete.json")["traces"].items():
        assert sha(folder/(label+".json"))==h
        model=folder/label.split("/")[0]
        assert sha(model/"context.pt")==load(model/"fit.json")["checkpoint"]
    print("Verified context / image rhythm edits, three context model weights and the two development controls.")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--early",action="store_true")
    args=p.parse_args()
    rhythm()
    data=pairs()
    if args.early:
        print("Confirmed",len(data),"matched / single-page sources.")
    else:
        data.extend(small())
        data.extend(replay())
        assert len(data)==422
        write(DATA/"additional_checks.csv",[dict(zip(("group","panel","arm","mode","prediction","checkpoint"),r)) for r in data])
        print("Verified 422 checksums linking matched, single-page, smaller source and replay outputs to their weights.")
