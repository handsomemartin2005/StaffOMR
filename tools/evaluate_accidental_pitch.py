"""Verify and score the accidental-only change on locked source and target pairs."""
import json
from collections import Counter
import numpy as np
import torch
from prepare_pitch_audit import DEST,read,write
from audit_weak_pitch import spell
from staff_query_evaluate import Transcriber,score_xml,metric
from staff_query_weak import WeakReader
from staff_query_data import OUT,ROOT,save
from evaluate_staff_weak import spatial
from train_staff_weak import load,take
from staff_query_model import CLEF_BASES


def record(r,pitch):
    g=r["gold_pitch"];old=r["old_pitch"]
    dur=r["old_duration"]==r["gold_duration"]
    return dict(**r,revised_pitch=pitch,fixed=int(pitch==g and old!=g),broken=int(pitch!=g and old==g),
                pitch_correct=int(pitch==g),old_pitch_correct=int(old==g),complete=int(dur and pitch==g),
                old_complete=int(dur and old==g),joint_fixed=int(dur and pitch==g and old!=g),
                joint_broken=int(dur and pitch!=g and old==g))


def run():
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    reader=WeakReader(Transcriber())
    target=read(DEST/"target_factors.csv")
    audit=read(OUT/"coverage_audit/reference_events.csv")
    rows=[];pipeline=[];aligned=[]
    for p in json.loads((ROOT/"outputs/score_cycle_ten/split.json").read_text())["test"]:
        name=p["name"]
        modes=("select","accidental","audit_alter")
        events=reader.predict_modes(ROOT/p["image"],modes)
        reference=json.loads((OUT/"weak_peak/predictions/select"/(name+".json")).read_text())
        assert reference==events["select"]
        assert len(reference)==len(events["accidental"])
        for old,new in zip(reference,events["accidental"]):
            assert all(old[k]==new[k] for k in old if k not in ("pitch","attributes"))
            assert old["attributes"][:4]+old["attributes"][5:]==new["attributes"][:4]+new["attributes"][5:]
            if "peak_confidence" not in old:assert old==new
        for mode in modes[:2]:
            path=DEST/"predictions"/mode/(name+".musicxml")
            path.parent.mkdir(exist_ok=True,parents=True)
            score_xml(events[mode]).write(path,encoding="utf-8",xml_declaration=True)
            adds=[e for e in events[mode] if "peak_confidence" in e]
            hits=spatial([a for a in audit if a["image"]==name],adds)
            aligned += [dict(image=name,mode=mode,**v) for v in hits]
            pipeline.append(dict(image=name,domain=p["domain"],mode=mode,**metric(path,ROOT/p["reference"]),
                                 added=len(adds),located=len(hits),aligned_complete=sum(v["complete"] for v in hits)))
        lookup={(e["staff"],e["x"],e["y"]):e for e in events["audit_alter"] if "peak_confidence" in e}
        for r in (r for r in target if r["image"]==name):
            s,t,y,c=map(int,r["weak_cell"].split("."))
            e=lookup[s,t*192+c*4-32,y*4]
            assert e["duration"]==r["old_duration"]
            rows.append(record(r,e["pitch"]))
    d=load("hand","dev")
    w=take(d,(d["kind"]==0)&(d["state"]==2))
    head=reader.accidental
    b=w["old"];base=torch.as_tensor(CLEF_BASES,device="cuda")[b[:,5].long()]
    letter=(base+(80-w["xy"][:,1])//4)%7
    with torch.inference_mode():
        logits,_=head.head(*[w[k] for k in ("header","wide","hidden","geometry")],letter)
    conf,alt=logits.softmax(1).max(1)
    chosen=torch.where(conf>=head.cuts["hand"],alt,b[:,4]).tolist()
    src=[record(r,"R" if int(r["pred_rest"]) else spell(int(r["g0"]),int(r["pred_base"]),a-2)) for r,a in zip(read(DEST/"source_factors.csv"),chosen)]
    assert len(src)==31 and len(rows)==232
    write("target_change.csv",rows);write("source_change.csv",src);write("pipeline.csv",pipeline);write("pipeline_position_matches.csv",aligned)
    for label,data in [("target",rows),("source",src)]:
        print(label,{k:sum(r[k] for r in data) for k in ("pitch_correct","old_pitch_correct","fixed","broken","complete","old_complete","joint_fixed","joint_broken")})
    for domain in ("all","olimpic","debussy"):
        for mode in modes[:2]:
            g=[r for r in pipeline if r["mode"]==mode and domain in ("all",r["domain"])]
            totals={k:sum(r[k] for r in g) for k in ("gold","predicted","joint","added","located","aligned_complete")}
            print(domain,mode,totals,200*totals["joint"]/(totals["gold"]+totals["predicted"]))

if __name__=="__main__":run()
