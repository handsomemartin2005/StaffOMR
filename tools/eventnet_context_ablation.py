"""Development-only, matched feature controls for RhythmContext.

Keep architecture, random stream, loss, support data and thresholds fixed.
Mask features during both fitting and application. Evaluate the original
dual model only. Never apply either ablation on test or select a checkpoint.
"""
from collections import Counter,defaultdict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import eventnet_rhythm_context as core
from acl_cohorts import ROOT, sha, load, save, validate
from score_eventnet_dual import sc
from score_eventnet_rhythm import values
from summarize_eventnet_dual import DEV_FIELDS, DEV, DATA, rows, index, numbers, metrics, write

OUT = DATA/"context_ablation"
MODES = ("one_staff","center")
PROTO = OUT/"protocol.json"
BASE = core.RhythmContext


class Masked(BASE):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode

    def forward(self,x):
        masked=x.clone()
        if self.mode=="one_staff":
            masked[:,:,14:]=0.
        elif self.mode=="center":
            masked[:,:core.WINDOW]=0.
            masked[:,core.WINDOW+1:]=0.
        else:
            raise ValueError(self.mode)
        return super().forward(masked)


def fit(mode,support):
    parent=OUT/mode
    path=parent/"context.pt"
    parent.mkdir(exist_ok=True,parents=True)
    if not (parent/"fit.json").exists():
        assert not path.exists()
        with patch.multiple(core, OUT=parent, PROTOCOL=PROTO,CHECKPOINT=path,
                            RhythmContext=lambda:Masked(mode)):
            core.fit(support)
    data=load(parent/"fit.json")
    assert sha(path)==data["checkpoint"] and data["protocol"]==sha(PROTO)
    reference=load(core.OUT/"fit.json")
    assert all(reference[k]==data[k] for k in ("seen","positives","positive_works","parameters"))
    assert len(data["losses"])==len(reference["losses"])
    net=Masked(mode).eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def run_eval(nets,dev):
    output, logs = [],{}
    source=index([r for r in rows(core.PREV/"directions_pages.csv") if r["arm"]=="dual"
                  and r["method"]=="base"],"page")
    for panel in DEV:
        members={r["id"]:r for r in dev[panel]}
        filename=core.prior(panel,"dual")
        assert sha(filename)==load(core.PROTOCOL)["origin"][panel+"/dual"][0]
        pred=load(filename)
        assert pred.keys()==members.keys()
        ids,xs=[],[]
        for i,r in members.items():
            validate(r)
            sc.R[i]=r
            assert sha((ROOT/r["reference"]).with_suffix(".lmx"))==r["lmx_sha256"]
            widths=[a.shape[1] for a,_ in core.strips(ROOT/r["image"],True,False,True)]
            windows=core.onset_windows(pred[i],widths)
            for k,e in enumerate(pred[i]):
                if core.eligible(e[-1]):
                    ids.append((i,k))
                    xs.append(windows[k])
        batch=torch.tensor(np.stack(xs))
        for mode,net in nets.items():
            record=OUT/mode/(panel+".json")
            if not record.exists():
                probs=torch.cat([net(block).sigmoid() for block in batch.split(512)])
                assert probs.isfinite().all()
                edits=[]
                for (i,k),s in zip(ids,probs.tolist(),strict=True):
                    e=pred[i][k]
                    f=core.revise(e,s)
                    if f!=e:
                        edits.append([i,k,e[2],f[2],s])
                save(record,dict(checkpoint=sha(OUT/mode/"context.pt"),protocol=sha(PROTO),
                                 candidates=len(ids),edits=edits))
            logs[mode+"/"+panel]=sha(record)
            data=load(record)
            assert data["checkpoint"]==sha(OUT/mode/"context.pt") and data["protocol"]==sha(PROTO)
            assert data["candidates"]==len(ids)
            new={i:list(v) for i,v in pred.items()}
            pages=defaultdict(Counter)
            for i,k,a,b,s in data["edits"]:
                e=new[i][k]
                assert e[2]==a and {a,b}=={"1/2","1/3"}
                new[i][k]=core.revise(e,s)
                assert new[i][k][2]==b
                pages[members[i]["page"]]["added" if b=="1/3" else "removed"]+=1
            for i,items in new.items():
                pages[members[i]["page"]].update(values(i,items))
            for page,c in pages.items():
                ref=source[page,]
                assert all(c[k]==int(ref[k]) for k in ("predicted","reference","inputs","tokens","pitch_matches","gold_third"))
                output.append(dict(panel=panel,arm="dual",method=mode,page=page,
                                   **numbers(c,DEV_FIELDS),**metrics(c)))
            print(mode,panel,len(pages),round(metrics(sum(pages.values(),Counter()))["event_f1"],4),flush=True)
    assert len(output)==750
    write(OUT/"pages.csv",output)
    save(OUT/"complete.json",dict(pages=sha(OUT/"pages.csv"),protocol=sha(PROTO),
                                  training={m:sha(OUT/m/"fit.json") for m in nets},traces=logs))


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    dev=load(core.DEV)
    dev["dev120"]=load(core.SPEC)["rows"]
    core.freeze(dev)
    cfg=dict(driver=sha(Path(__file__)),parent=sha(core.OUT/"complete.json"),seed=core.SEED,
             training=sha(core.PROTOCOL),rules=list(MODES),arm="dual",steps=core.STEPS,
             controls=["mask second-staff features 14:32","only keep center row with adjacent gaps"],
             scope="development only, both masks apply throughout training and inference")
    if PROTO.exists():
        assert cfg==load(PROTO)
    else:
        save(PROTO,cfg)
    trained = {m:fit(m,dev["support"]) for m in MODES}
    run_eval(trained,dev)


if __name__=="__main__":
    run()
