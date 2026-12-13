"""Lock source-trained heads, transcribe the ten images, then score the frozen exports."""
import csv
import hashlib
import json
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from staff_query_evaluate import Transcriber,score_xml,metric,write_csv
from staff_query_data import ROOT,OUT,save
from staff_query_weak import WeakReader,DEST


def spatial(refs,added):
    out=[]
    for staff in {e["staff"] for e in added}:
        gold=[r for r in refs if r["strip"] and int(r["strip"])==staff and r["outcome"] not in ("correct","C_decode","C_other_strip")]
        pred=[e for e in added if e["staff"]==staff]
        if not gold:continue
        gx,gy=np.array([(float(r["x"]),float(r["y"])) for r in gold]).T
        px,py=np.array([(e["x"],e["y"]) for e in pred]).T
        ax=abs(gx[:,None]-px)/8
        ay=abs(gy[:,None]-py)/4
        cost=np.where((ax<=1)&(ay<=1),np.hypot(ax,ay),1e6)
        rr,cc=linear_sum_assignment(np.column_stack([cost,np.full((len(gold),len(gold)),10*(len(gold)+1))]))
        for i,j in zip(rr,cc):
            if j<len(pred):
                r,e=gold[i],pred[j]
                out.append(dict(ref_id=r["ref_id"],staff=staff,x=e["x"],y=e["y"],pitch=e["pitch"],duration=e["duration"],
                                gold_pitch=r["pitch"],gold_duration=r["duration"],
                                complete=int((e["pitch"],e["duration"])==(r["pitch"],r["duration"]))))
    return out


def run():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows=json.loads((ROOT/"outputs/score_cycle_ten/split.json").read_text())["test"]
    modes=("base","loose","select","full")
    manifest=dict(seed=68241,modes=modes,images=[r["name"] for r in rows],
                  selection="Source dev pagewise content F1. Break ties in favor of fewer additions.",
                  weights={d:hashlib.sha256((DEST/f"{d}.pt").read_bytes()).hexdigest() for d in ("hand","print")})
    save(DEST/"protocol.json",manifest)
    reader=WeakReader(Transcriber())
    for r in rows:
        image=ROOT/r["image"]
        assert hashlib.sha256(image.read_bytes()).hexdigest()==r["image_sha256"]
        pred=reader.predict_modes(image,modes)
        old=json.loads((OUT/"final/predictions/ten"/(r["name"]+".json")).read_text())
        assert pred["base"]==old
        pool={(e["staff"],e["x"],e["y"]) for e in pred["loose"] if "peak_confidence" in e}
        for mode,events in pred.items():
            assert [e for e in events if "peak_confidence" not in e]==old
            assert all((e["staff"],e["x"],e["y"]) in pool for e in events if "peak_confidence" in e)
            path=DEST/"predictions"/mode/(r["name"]+".musicxml")
            save(path.with_suffix(".json"),events)
            score_xml(events).write(path,encoding="utf-8",xml_declaration=True)
    with (OUT/"coverage_audit/reference_events.csv").open(encoding="utf-8-sig") as f:
        audit=list(csv.DictReader(f))
    results=[]; matches=[]
    for r in rows:
        baseline=None
        for mode in modes:
            path=DEST/"predictions"/mode/(r["name"]+".musicxml")
            events=json.loads(path.with_suffix(".json").read_text())
            added=[e for e in events if "peak_confidence" in e]
            m=metric(path,ROOT/r["reference"])
            assert m["predicted"]==len(events)
            if baseline is None:baseline=m["joint"]
            hits=spatial([a for a in audit if a["image"]==r["name"]],added)
            for h in hits:matches.append(dict(image=r["name"],mode=mode,**h))
            results.append(dict(image=r["name"],domain=r["domain"],mode=mode,**m,added=len(added),gain=m["joint"]-baseline,
                                located=len(hits),complete=sum(h["complete"] for h in hits)))
    write_csv(DEST/"per_image.csv",results)
    write_csv(DEST/"new_position_matches.csv",matches)
    summary=[]
    for domain in ("all","olimpic","debussy"):
        for mode in modes:
            group=[r for r in results if r["mode"]==mode and domain in ("all",r["domain"])]
            sums={k:sum(r[k] for r in group) for k in ("gold","predicted","joint","added","gain","located","complete")}
            summary.append(dict(domain=domain,mode=mode,**sums,f1=200*sums["joint"]/(sums["predicted"]+sums["gold"])))
    write_csv(DEST/"summary.csv",summary)
    assert [r["joint"] for r in summary[:2]]==[214,309] and [r["predicted"] for r in summary[:2]]==[611,3625]
    for r in summary:print(r)

if __name__=="__main__":run()
