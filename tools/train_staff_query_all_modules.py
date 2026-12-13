"""Train the all-module shared model on OLiMPiC and MUSCIMA++ source data."""
import argparse
import json
import math
from collections import Counter

import cv2
import numpy as np
import torch

from staff_query_data import CORPUS, OUT, ROOT, derive, save, split, strips
from staff_query_hand import read_page
from staff_query_model import (CLEF_BASES, EventNet, Headers, attrs_to_event, gold_counts,
                               loss_for, predict_strip, training_batch)
from staff_query_unified import ALL_MODULES


DEST=OUT/"all_modules"
HAND_ANN=ROOT/"data/muscima_pp/MUSCIMA-pp_v2.0/v2.0/data/annotations"


def dataset_entries(domain,ids):
    entries=[]
    if domain=="print":
        for name in ids:
            path=CORPUS/(name+".png")
            sections=strips(path,normalize_paper=True,track_lines=False)
            labels=derive(CORPUS/(name+".musicxml"),sections)
            entries.extend((name,f"im{index}",image,np.asarray(events,dtype=np.float32))
                           for index,((image,_),events) in enumerate(zip(sections,labels)) if len(events))
    else:
        for name in ids:
            entries.extend((sample,key,image,np.asarray(events,dtype=np.float32))
                           for sample,key,image,events in read_page(HAND_ANN/(name+".xml")))
    return entries


@torch.inference_mode()
def encode(headers,entries):
    memories=[]
    styles=[]
    for start in range(0,len(entries),32):
        memory,style=headers.encode([row[2] for row in entries[start:start+32]])
        memories.append(memory)
        styles.append(style)
    return torch.cat(memories),torch.cat(styles)


def gold_by_sample(entries,print_ids,hand_ids):
    gold={name:gold_counts(CORPUS/(name+".musicxml")) for name in print_ids}
    for sample in hand_ids:
        gold[sample]=Counter()
    for sample,_,_,labels in entries:
        if sample not in hand_ids:
            continue
        for x,y,rest,typ,dots,ratio,alter,base,key,grace in labels:
            clef=CLEF_BASES.index(base) if base in CLEF_BASES else -1
            if clef<0:
                continue
            pitch,duration=attrs_to_event([rest,typ,dots,ratio,alter,clef,grace],y)
            gold[sample][pitch,duration]+=1
    return gold


def evaluate_threshold(model,entries,embeddings,styles,gold):
    model.eval()
    raw={sample:[] for sample in gold}
    for index,(sample,_,image,_) in enumerate(entries):
        raw[sample].extend(predict_strip(model,image,embeddings[index:index+1],
                                         style=styles[index:index+1]))
    scores=[]
    for threshold in (.12,.2,.3,.4,.5,.6,.7):
        matched=predicted=reference=0
        for sample,events in raw.items():
            accepted=Counter((pitch,duration) for confidence,pitch,duration,*_ in events
                             if confidence>=threshold)
            predicted+=accepted.total()
            reference+=gold[sample].total()
            matched+=(accepted&gold[sample]).total()
        scores.append((2*matched/max(1,predicted+reference),threshold))
    return max(scores)


def balanced_training_data(print_entries,hand_entries,print_vectors,hand_vectors):
    repeats=math.ceil(len(print_entries)/len(hand_entries))
    repeated_hand=(hand_entries*repeats)[:len(print_entries)]
    hand_memory,hand_style=hand_vectors
    repeated_indices=np.arange(len(repeated_hand))%len(hand_entries)
    memories=torch.cat((print_vectors[0],hand_memory[repeated_indices]))
    styles=torch.cat((print_vectors[1],hand_style[repeated_indices]))
    return print_entries+repeated_hand,(memories,styles)


def train(steps,seed):
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rng=np.random.default_rng(seed)
    splits=split()
    hand_splits=json.loads((OUT/"hand_split.json").read_text(encoding="utf-8"))

    print_train=dataset_entries("print",splits["train"])
    hand_train=dataset_entries("hand",hand_splits["train"])
    print_dev=dataset_entries("print",splits["validation"])
    hand_dev=dataset_entries("hand",hand_splits["validation"])
    headers=Headers()
    print_vectors=encode(headers,print_train)
    hand_vectors=encode(headers,hand_train)
    dev_print_vectors=encode(headers,print_dev)
    dev_hand_vectors=encode(headers,hand_dev)
    del headers

    train_entries,train_vectors=balanced_training_data(
        print_train,hand_train,print_vectors,hand_vectors)
    dev_entries=print_dev+hand_dev
    dev_vectors=(torch.cat((dev_print_vectors[0],dev_hand_vectors[0])),
                 torch.cat((dev_print_vectors[1],dev_hand_vectors[1])))
    dev_gold=gold_by_sample(dev_entries,splits["validation"],hand_splits["validation"])

    model=EventNet(**ALL_MODULES).cuda()
    baseline=torch.load(OUT/"best.pt",map_location="cpu",weights_only=True)["model"]
    compatible={key:value for key,value in baseline.items()
                if key in model.state_dict() and value.shape==model.state_dict()[key].shape}
    model.load_state_dict(compatible,strict=False)
    base_fuse=baseline["fuse.0.weight"]
    model.fuse[0].weight.data.copy_(base_fuse[:,:model.fuse[0].weight.shape[1]])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00006)
    best=-1
    log=[]
    DEST.mkdir(parents=True,exist_ok=True)
    for step in range(1,steps+1):
        model.train()
        batch=training_batch(train_entries,train_vectors,rng,key_targets=True)
        loss=loss_for(model,batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
        schedule.step()
        if step%100==0 or step==steps:
            score,threshold=evaluate_threshold(model,dev_entries,dev_vectors[0],dev_vectors[1],dev_gold)
            row=dict(step=step,val_event_f1=100*score,threshold=threshold,
                     train_print_strips=len(print_train),train_hand_strips=len(hand_train),
                     val_print_strips=len(print_dev),val_hand_strips=len(hand_dev),
                     loss=float(loss.detach()))
            log.append(row)
            if score>best:
                best=score
                torch.save(dict(model=model.state_dict(),threshold=threshold,step=step,
                                dev_f1=100*score,variant="all_modules",seed=seed,
                                modules=ALL_MODULES),DEST/"best.pt")
            save(DEST/"training.json",log)
            print(row,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=1400)
    parser.add_argument("--seed",type=int,default=77141)
    arguments=parser.parse_args()
    train(arguments.steps,arguments.seed)
