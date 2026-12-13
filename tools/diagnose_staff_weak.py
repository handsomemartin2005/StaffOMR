"""Post-freeze readout diagnostics. Nothing here selects checkpoints or thresholds."""
import csv
import json
import numpy as np
import torch
from staff_query_data import OUT,ROOT,save
from staff_query_evaluate import Transcriber,write_csv
from staff_query_weak import DEST,WeakReader
from train_staff_weak import load,take


@torch.inference_mode()
def swaps(net,domain):
    d=load(domain,"dev")
    d=take(d,(d["kind"]!=2)&(d["target"]>=0).all(1)&(d["target"][:,0]==0))
    t=d["target"].cpu().numpy()
    xy=d["xy"].cpu().numpy()
    geom=d["geometry"].cpu().numpy()
    rng=np.random.default_rng(68041)
    out=[]
    for label,attr,keys in [("wide_duration",1,["wide"]),("detail_dots",2,["detail"]),("header_clef",5,["header"])]:
        pairs=[]
        for i in rng.permutation(len(t)):
            near=(abs(xy[:,1]-xy[i,1])<=4)&(t[:,attr]!=t[i,attr])
            if attr in (1,2):
                near&=(t[:,5]==t[i,5])&(abs(geom[:,2]-geom[i,2])<.26)
            if attr==2:near&=t[:,1]==t[i,1]
            options=np.flatnonzero(near)
            if len(options):pairs.append((i,rng.choice(options)))
            if len(pairs)>=512:break
        if not pairs:continue
        a,b=np.asarray(pairs).T
        before=take(d,a)
        after=dict(before)
        for k in keys:after[k]=d[k][b]
        p=net(before)[1][attr].softmax(1)
        q=net(after)[1][attr].softmax(1)
        y=before["target"][:,attr].long();ix=torch.arange(len(a),device="cuda")
        out.append(dict(domain=domain,swap=label,n=len(a),changed=int((p.argmax(1)!=q.argmax(1)).sum()),
                        ptrue_before=float(p[ix,y].mean()),ptrue_after=float(q[ix,y].mean()),
                        nll_before=float(-p[ix,y].log().mean()),nll_after=float(-q[ix,y].log().mean())))
    return out


def run():
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    reader=WeakReader(Transcriber())
    diag=[r for dom,(net,_,_) in reader.networks.items() for r in swaps(net,dom)]
    write_csv(DEST/"source_interventions.csv",diag)
    with (OUT/"coverage_audit/reference_events.csv").open(encoding="utf-8-sig") as f:
        refs=[r for r in csv.DictReader(f) if r["outcome"]=="B_low_peak"]
    out=[];pool=[]
    for r in json.loads((ROOT/"outputs/score_cycle_ten/split.json").read_text())["test"]:
        events=reader.predict_modes(ROOT/r["image"],("inspect","loose"))
        new={(e["staff"],e["x"],e["y"]):e for e in events["inspect"] if "peak_confidence" in e}
        old={(e["staff"],e["x"],e["y"]):e for e in events["loose"] if "peak_confidence" in e}
        pool.extend(e["confidence"] for e in new.values() if r["domain"]=="debussy")
        for ref in (a for a in refs if a["image"]==r["name"]):
            staff,t,yr,xc=map(int,ref["matched_cell"].split("."))
            key=staff,t*192+4*xc-32,4*yr
            g=ref["pitch"],ref["duration"]
            a,b=old[key],new[key]
            assert (a["pitch"],a["duration"])==(ref["matched_pitch"],ref["matched_duration"])
            out.append(dict(image=r["name"],ref=ref["ref_id"],weak_cell=ref["matched_cell"],gold_pitch=g[0],gold_duration=g[1],
                     old_pitch=a["pitch"],old_duration=a["duration"],new_pitch=b["pitch"],new_duration=b["duration"],
                     quality=b["confidence"],old_correct=int((a["pitch"],a["duration"])==g),
                     new_correct=int((b["pitch"],b["duration"])==g)))
    assert len(out)==232 and sum(r["old_correct"] for r in out)==13
    write_csv(DEST/"fixed_232.csv",out)
    print(diag)
    print("correct",sum(r["new_correct"] for r in out),"pitch",sum(r["new_pitch"]==r["gold_pitch"] for r in out),
          "duration",sum(r["new_duration"]==r["gold_duration"] for r in out),"quality max",max(pool))

if __name__=="__main__":run()
