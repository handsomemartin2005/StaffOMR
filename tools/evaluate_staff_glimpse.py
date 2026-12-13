"""Paired scoring of locked candidates on the ten development and nine scan images."""
import hashlib
import json
from collections import Counter
from fractions import Fraction
from time import perf_counter

import torch

from staff_query_data import OUT,ROOT,save
from staff_query_evaluate import Transcriber,metric,score_xml,write_csv
from staff_query_glimpse import DEST,ALL_MODES,NativeReader,Glimpse
from staff_query_model import gold_counts


def event_counts(events):
    return Counter((e["pitch"],Fraction(e["duration"])) for e in events)


def anchor(e):
    return tuple(e[k] for k in ("staff","x","y","source_x","source_y","confidence"))


def run():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows=[r for r in json.loads((OUT/"final/evaluation_manifest.json").read_text()) if
          r["suite"]=="ten" or (r["suite"]=="confirmation" and r["domain"]=="debussy")]
    assert len(rows)==19
    modes=["base",*ALL_MODES]
    # Load and lock every candidate model before reading any test reference.
    readers={m:NativeReader(m) for m in ALL_MODES}
    for mode in ALL_MODES:
        assert all((DEST/f"{dom}_{mode}.pt").is_file() for dom in ("print","hand"))
    save(DEST/"protocol.json",dict(images=rows,selection="source validation attributes only",primary="gated",
         registered_parameters={m:sum(p.numel() for p in Glimpse(m).parameters()) for m in ALL_MODES}))
    trans=Transcriber()
    precomputed={}
    for i,r in enumerate(rows):
        image=ROOT/r["image"]
        assert hashlib.sha256(image.read_bytes()).hexdigest()==r["image_sha256"]
        old=json.loads((OUT/"final/predictions"/r["suite"]/(r["name"]+".json")).read_text())
        for m in modes[i%len(modes):]+modes[:i%len(modes)]:
            trans.glimpse=readers.get(m)
            torch.cuda.synchronize()
            start=perf_counter()
            pred=trans.predict(image)
            torch.cuda.synchronize()
            elapsed=1000*(perf_counter()-start)
            assert list(map(anchor,pred))==list(map(anchor,old)),(r["name"],m,"candidate mismatch")
            assert all(e["attributes"][j]==o["attributes"][j] for e,o in zip(pred,old) for j in (0,3,6))
            if m=="base":
                assert pred==old
            path=DEST/"predictions"/m/r["suite"]/(r["name"]+".musicxml")
            save(path.with_suffix(".json"),pred)
            score_xml(pred).write(path,encoding="utf-8",xml_declaration=True)
            precomputed[m,r["name"]]=(pred,elapsed,path)
    results=[]
    for r in rows:
        ref=ROOT/r["reference"]
        gold=gold_counts(ref)
        old=precomputed["base",r["name"]][0]
        before=event_counts(old)&gold
        for m in modes:
            pred,elapsed,path=precomputed[m,r["name"]]
            after=event_counts(pred)&gold
            scores=metric(path,ref)
            assert scores["joint"]==after.total()
            results.append(dict(suite=r["suite"],domain=r["domain"],name=r["name"],mode=m,**scores,
                                gain=(after-before).total(),loss=(before-after).total(),retain=(before&after).total(),
                                changed=sum((o["pitch"],o["duration"])!=(e["pitch"],e["duration"]) for o,e in zip(old,pred)),
                                ms=elapsed))
    write_csv(DEST/"per_image.csv",results)
    summary=[]
    for suite,domain in [("ten","all"),("ten","olimpic"),("ten","debussy"),("confirmation","debussy")]:
        for m in modes:
            group=[r for r in results if r["suite"]==suite and domain in ("all",r["domain"]) and r["mode"]==m]
            sums={k:sum(r[k] for r in group) for k in ("gold","predicted","joint","pitch","duration","gain","loss","retain","changed")}
            scores={k+"_f1":200*sums[k]/(sums["gold"]+sums["predicted"]) for k in ("joint","pitch","duration")}
            summary.append(dict(suite=suite,domain=domain,mode=m,n=len(group),**sums,**scores,
                                retention=100*sums["retain"]/(sums["retain"]+sums["loss"]),
                                mean_ms=sum(r["ms"] for r in group)/len(group)))
    write_csv(DEST/"summary.csv",summary)
    for row in summary:
        print(row["suite"],row["domain"],row["mode"],round(row["joint_f1"],2),row["gain"],row["loss"])


if __name__=="__main__":
    run()
