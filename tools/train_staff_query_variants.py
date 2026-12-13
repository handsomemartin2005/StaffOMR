"""Train isolated score-specific EventNet variants on the print source split."""
import argparse
from pathlib import Path

import numpy as np
import torch

from staff_query_data import OUT, save, split
from staff_query_model import EventNet, Headers, loss_for, records, training_batch, validation


VARIANTS = {
    "lattice": dict(phase_film=True, anisotropic=True),
    "causal": dict(causal_scan=True),
    "events": dict(sparse_events=True, pitch_grammar=True),
    "events_phase": dict(phase_film=True, sparse_events=True, pitch_grammar=True),
    "style": dict(style_film=True),
    "all_modules_print": dict(phase_film=True, anisotropic=True, causal_scan=True,
                               sparse_events=True, pitch_grammar=True, style_film=True),
}


def encode(header_model, entries):
    memories=[]
    styles=[]
    for start in range(0,len(entries),32):
        memory,style=header_model.encode([entry[2] for entry in entries[start:start+32]])
        memories.append(memory)
        styles.append(style)
    return torch.cat(memories),torch.cat(styles)


def train(variant,steps,seed,destination=None):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rng=np.random.default_rng(seed)
    sets=split()
    train_entries=records(sets["train"])
    dev_entries=records(sets["validation"])
    headers=Headers()
    train_vectors=encode(headers,train_entries)
    dev_vectors=encode(headers,dev_entries)
    del headers

    model=EventNet(**VARIANTS[variant]).cuda()
    baseline=torch.load(OUT/"best.pt",map_location="cpu",weights_only=True)["model"]
    current=model.state_dict()
    compatible={key:value for key,value in baseline.items()
                if key in current and value.shape==current[key].shape}
    model.load_state_dict(compatible,strict=False)
    if model.fuse[0].weight.shape[1] < baseline["fuse.0.weight"].shape[1]:
        model.fuse[0].weight.data.copy_(baseline["fuse.0.weight"][:,:model.fuse[0].weight.shape[1]])

    optimizer=torch.optim.AdamW(model.parameters(),lr=.0012)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.0001)
    destination=destination or OUT/variant
    destination.mkdir(parents=True,exist_ok=True)
    best=-1
    log=[]
    use_keys=VARIANTS[variant].get("pitch_grammar",False)
    for step in range(1,steps+1):
        model.train()
        batch=training_batch(train_entries,train_vectors,rng,key_targets=use_keys)
        loss=loss_for(model,batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
        schedule.step()
        if step%100==0 or step==steps:
            score,threshold=validation(model,dev_entries,dev_vectors[0],sets["validation"],dev_vectors[1])
            row=dict(step=step,val_event_f1=100*score,threshold=threshold,loss=float(loss.detach()),
                     variant=variant,seed=seed,modules=VARIANTS[variant])
            log.append(row)
            if score>best:
                best=score
                torch.save(dict(model=model.state_dict(),threshold=threshold,step=step,
                                dev_f1=100*score,variant=variant,seed=seed,modules=VARIANTS[variant]),
                           destination/"best.pt")
            save(destination/"training.json",log)
            print(row,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--variant",choices=sorted(VARIANTS),required=True)
    parser.add_argument("--steps",type=int,default=1400)
    parser.add_argument("--seed",type=int,default=77141)
    parser.add_argument("--output-dir",type=Path)
    args=parser.parse_args()
    train(args.variant,args.steps,args.seed,args.output_dir)
