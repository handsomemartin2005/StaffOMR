"""Train the upstream SMT with four-domain-only vocabularies and source-loss selection."""
import json
import os
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
D = Path(os.environ.get("RIGOR_TRANSFER_DATA", D))
sys.path.insert(0,str(ROOT/".local-tools/SMT"))
from smt_model.configuration_smt import SMTConfig
from smt_model.modeling_smt import SMTModelForCausalLM

def load(path):
    return json.loads(path.read_bytes())

def tokens(i):
    text = (D/"labels"/(i+".kern")).read_text(encoding="utf8").strip()
    text = re.sub(r"(?<==)\d+", "", text)
    return text.replace(" ", " <s> ").replace("\t"," <t> ").replace("\n"," <b> ").split()

def image_batch(ids,images):
    batch = torch.ones(len(ids),1,max(images[i].shape[0] for i in ids),max(images[i].shape[1] for i in ids))
    for j,i in enumerate(ids):
        im=images[i]
        batch[j,0,:im.shape[0],:im.shape[1]]=torch.from_numpy(im).float()/255
    return batch.cuda()

def batches(items):
    for j in range(0,len(items),4):
        yield items[j:j+4]

def main():
    torch.set_num_threads(2)
    if "RIGOR_TRANSFER_DATA" in os.environ:
        torch.cuda.set_per_process_memory_fraction(min(1., 11 * 1024**3 / torch.cuda.get_device_properties(0).total_memory))
    torch.set_float32_matmul_precision("high")
    rows = {r["id"]:r for r in load(D/"manifest.json")}
    images = {}
    for i,r in rows.items():
        im = cv2.imread(str(ROOT/r["image"]),0)
        h,w = im.shape
        ratio = min(128/h,1024/w)
        images[i] = cv2.resize(im,(max(16,round(ratio*w)),max(16,round(ratio*h))),interpolation=cv2.INTER_AREA)
    for domain,fold in load(D/"native_folds.json").items():
        dest = D/"runs"/"SMT"/domain
        dest.mkdir(parents=True,exist_ok=True)
        if (dest/"done.json").exists():
            continue
        torch.manual_seed(42)
        rng=random.Random(42)
        seq = {i:tokens(i) for split in ("train","val") for i in fold[split]}
        words = ["<pad>","<bos>","<eos>","<unk>"]+sorted({w for i in fold["train"] for w in seq[i]})
        vocab = {w:j for j,w in enumerate(words)}
        cfg=dict(maxh=128,maxw=1024,maxlen=1024,out_categories=len(words),w2i=vocab,i2w={str(j):w for j,w in enumerate(words)})
        (dest/"options.json").write_text(json.dumps(dict(config=cfg,batch=4,epochs=12,lr=1e-4,seed=42)),encoding="utf8")
        model=SMTModelForCausalLM(SMTConfig(**cfg)).cuda()
        opt=torch.optim.Adam(model.parameters(),lr=1e-4)
        seq = {i:torch.tensor([1]+[vocab.get(w,3) for w in s]+[2]) for i,s in seq.items()}
        assert all(len(s)<=1024 for s in seq.values())
        def forward(ids):
            y=torch.nn.utils.rnn.pad_sequence([seq[i] for i in ids],batch_first=True).cuda()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=model(encoder_input=image_batch(ids,images),decoder_input=y[:,:-1],labels=y[:,1:]).loss
            return loss,sum(len(seq[i])-1 for i in ids)
        best=float("inf")
        updates=0
        for epoch in range(1,13):
            train=fold["train"][:]
            rng.shuffle(train)
            model.train()
            total=n=0
            for batch in batches(train):
                opt.zero_grad(set_to_none=True)
                loss,size=forward(batch)
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1)
                opt.step()
                updates+=1
                total+=loss.item()*size
                n+=size
            model.eval()
            with torch.no_grad():
                dev=[(l.item()*s,s) for b in batches(fold["val"]) for l,s in [forward(b)]]
            val=sum(l for l,s in dev)/sum(s for l,s in dev)
            record=dict(epoch=epoch,train=total/n,val=val,updates=updates)
            with (dest/"curve.jsonl").open("a") as f:
                print(json.dumps(record),file=f)
            print(domain,record,flush=True)
            if val<best:
                best=val
                torch.save(model.state_dict(),dest/"best.pt")
        model.load_state_dict(torch.load(dest/"best.pt",weights_only=True))
        # Decode one image at a time so the encoder sees no batch-dependent padding.
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            for split in ("val","test"):
                pred={}
                for i in fold[split]:
                    out,_=model.predict(image_batch([i],images),convert_to_str=True)
                    pred[i]="".join(out)
                (dest/(split+".json")).write_text(json.dumps(pred),encoding="utf8")
        (dest/"done.json").write_text(json.dumps(dict(epochs=12,updates=updates)))

if __name__=="__main__":
    main()
