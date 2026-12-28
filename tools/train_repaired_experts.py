"""Fine-tune the two existing staff-query experts on versioned, source-only supervision."""
import csv
import json
from collections import defaultdict
import cv2
import numpy as np
import torch
from staff_query_model import Headers,EventNet,training_batch,loss_for,validation,records
from staff_query_data import OUT,ROOT,cached,split,save
from staff_query_hand import read_page,validate

DEST=OUT/"repair_v1"


def build():
    recovered=defaultdict(list)
    with (DEST/"rest_labels.csv").open() as f:
        for r in csv.DictReader(f):
            if r["status"]=="aligned":
                recovered[r["sample"],int(r["staff"])].append([float(r["x"]),float(r["y"]),1,int(r["typ"]),int(r["dots"]),int(r["ratio"]),0,30,0,0])
    sets=split()
    for name in sets["train"]+sets["validation"]:
        path=DEST/"sources"/cached(name).name
        path.parent.mkdir(exist_ok=True)
        with np.load(cached(name)) as src:
            data={key:src[key] for key in src.files}
        for key in list(data):
            if key.startswith("y"):
                new=recovered.get((name,int(key[1:])),[])
                if new:
                    data[key]=np.concatenate([data[key],np.float32(new)])
        np.savez_compressed(path,**data)


def load(ids,repaired):
    if not repaired:return records(ids)
    entries=[]
    for name in ids:
        with np.load(DEST/"sources"/cached(name).name) as d:
            entries.extend((name,k,d[k],d["y"+k[2:]]) for k in d.files if k.startswith("im"))
    return entries


def tune(domain,control=False):
    seed=6513
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    if domain=="hand":
        sets=json.loads((OUT/"hand_split.json").read_bytes())
        ann=ROOT/"data/muscima_pp/MUSCIMA-pp_v2.0/v2.0/data/annotations"
        tr,dev=([r for s in sets[k] for r in read_page(ann/(s+".xml"))] for k in ("train","validation"))
    else:
        sets=split()
        tr,dev=(load(sets[k],not control) for k in ("train","validation"))
    header=Headers()
    def emb(rows):
        return torch.cat([header([r[2] for r in rows[i:i+32]]) for i in range(0,len(rows),32)])
    tm,vm=emb(tr),emb(dev)
    del header
    model=EventNet().cuda()
    old=OUT/("hand.pt" if domain=="hand" else "best.pt")
    model.load_state_dict(torch.load(old,weights_only=True)["model"])
    opt=torch.optim.AdamW(model.parameters(),lr=.00032)
    steps=300 if domain=="hand" else 650
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000045)
    best=-1;logs=[]
    suffix="print_control" if control else domain
    for step in range(1,steps+1):
        model.train()
        batch=training_batch(tr,tm,rng)
        if not control:
            labels=batch[-1]
            # Mask pitch-only targets for rests; their existence, class and duration remain supervised.
            labels[labels[:,0]==1,4:6]=-1
        loss=loss_for(model,batch);opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();sched.step()
        if step%100==0 or step==steps:
            f,t=validate(model,dev,vm) if domain=="hand" else validation(model,dev,vm,sets["validation"])
            logs.append(dict(step=step,f1=float(f),threshold=t))
            if f>best:
                best=f
                torch.save(dict(model=model.state_dict(),threshold=t,step=step),DEST/(suffix+".pt"))
            save(DEST/(suffix+"_training.json"),logs)
            print(suffix,step,round(float(f),4),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1);torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    build()
    tune("print")
    tune("print",True)
    tune("hand")
