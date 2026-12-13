"""Two-stage source training followed by quality calibration and operating-point selection."""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from staff_query_data import save
from staff_query_weak import Branch,DEST,INPUTS,SIZES,quality_features,tokens

KEYS=(*INPUTS,"relation","score","xy","kind","old","target","state")


def load(domain,group):
    paths=sorted((DEST/"cache"/domain/group).glob("*.npz"))
    assert len(paths)==len(json.loads((DEST/"source_split.json").read_text())[domain][group])
    chunks={k:[] for k in KEYS}
    pages=[]
    for page,path in enumerate(paths):
        with np.load(path) as d:
            if not d.files:
                continue
            for k in KEYS:
                chunks[k].append(torch.from_numpy(d[k]).cuda())
            pages.append(torch.full((len(d["xy"]),),page,device="cuda"))
    return {**{k:torch.cat(v) for k,v in chunks.items()},"page":torch.cat(pages)}


def take(d,idx):
    return {k:v[idx] for k,v in d.items()}


def draw(pool,n):
    return pool[torch.randint(len(pool),(n,),device="cuda")]


def attr_loss(heads,target):
    losses=[]
    for i,h in enumerate(heads):
        valid=target[:,i]>=0
        if valid.any():
            losses.append(F.cross_entropy(h[valid],target[valid,i].long()))
    return sum(losses)


def joint(rows,d):
    t=d["target"].cpu().numpy()
    xy=d["xy"].cpu().numpy()
    ok=(t>=0).all(1)
    result=np.zeros(len(t),bool)
    if ok.any():
        result[ok]=[a==b for a,b in zip(tokens(rows.cpu().numpy()[ok],xy[ok]),tokens(t[ok],xy[ok]))]
    return result


@torch.inference_mode()
def predict(net,d):
    chunks=[]; states=[]; features=[]
    for start in range(0,len(d["xy"]),512):
        b=take(d,slice(start,start+512))
        z,h,s=net(b)
        chunks.append(torch.stack([a.argmax(1) for a in h],1))
        states.append(s.softmax(1)[:,2])
        features.append(quality_features(z,h,s,b))
    return torch.cat(chunks),torch.cat(states),torch.cat(features)


def old_rows(d):
    return torch.column_stack([d["old"],torch.full_like(d["old"][:,0],2)])


def thresholds(score,correct,base,den):
    # Optimize geometry-aligned complete-event F1 for all source peaks, including the option to add zero.
    s=score.detach().cpu().numpy()
    options=[(2*base/den,0,1.01)]
    for cut in np.unique(np.quantile(s,np.linspace(0,1,121))):
        keep=s>=cut
        f=2*(base+correct[keep].sum())/(den+keep.sum())
        options.append((f,-int(keep.sum()),float(cut)))
    f,neg,cut=max(options)
    return dict(threshold=cut,source_spatial_f1=100*f,added=-neg)


def content_cut(domain,dev,w,score,rows):
    from staff_query_data import CORPUS
    from rebuttal_metrics import xml_root,musicxml_element_events
    names=json.loads((DEST/"source_split.json").read_text())[domain]["dev"]
    gold=Counter()
    for i,name in enumerate(names):
        if domain=="print":
            events=[(e.pitch,str(e.duration)) for e in musicxml_element_events(xml_root(CORPUS/(name+".musicxml")),implicit_rest=False)]
        else:
            anchor=take(dev,(dev["page"]==i)&(dev["kind"]==2)&(dev["target"]>=0).all(1))
            events=tokens(anchor["target"].cpu().numpy(),anchor["xy"].cpu().numpy())
        gold.update((i,e) for e in events)
    high=take(dev,dev["kind"]==1)
    counted=Counter(zip(high["page"].tolist(),tokens(old_rows(high).cpu().numpy(),high["xy"].cpu().numpy())))
    hits=(counted&gold).total()
    den=gold.total()+counted.total()
    init=200*hits/den
    best=(init,0,1.01)
    events=list(zip(w["page"].tolist(),tokens(rows.cpu().numpy(),w["xy"].cpu().numpy())))
    scores=score.tolist()
    order=sorted(range(len(events)),key=scores.__getitem__,reverse=True)
    for k,idx in enumerate(order,1):
        event=events[idx]
        hits+=counted[event]<gold[event]
        counted[event]+=1
        if k==len(order) or scores[idx]!=scores[order[k]]:
            best=max(best,(200*hits/(den+k),-k,scores[idx]))
    return dict(threshold=best[2],source_content_f1=best[0],added=-best[1],base_f1=init)


def train(domain):
    torch.manual_seed(68241)
    tr=load(domain,"train")
    dev=load(domain,"dev")
    calib=load(domain,"calib")
    net=Branch().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0013)
    kind=tr["kind"]; state=tr["state"]; target=tr["target"]
    good=torch.where(target[:,0]>=0)[0]
    weak=torch.where((kind==0)&(state==2))[0]
    classes=[torch.where((kind==0)&(state==k))[0] for k in range(3)]
    counts={s:len(idx) for s,idx in zip(["background","duplicate","add"],classes)}
    counts["ignored"]=int(((kind==0)&(state<0)).sum())
    counts["anchors"]=int((kind==2).sum())
    log=[]
    # An independent small-batch fit checks alignment, gradients and label representation.
    tiny=draw(torch.where((kind==2)&(target>=0).all(1))[0],64)
    probe=Branch().cuda()
    probe_opt=torch.optim.AdamW(probe.parameters(),lr=.003)
    b=take(tr,tiny)
    for _ in range(150):
        _,h,_=probe(b)
        loss=attr_loss(h,b["target"])
        probe_opt.zero_grad(set_to_none=True);loss.backward();probe_opt.step()
    test_rows,_,_=predict(probe,b)
    probe_fit=int(joint(test_rows,b).sum())
    print(domain,counts,"small batch",probe_fit,flush=True)
    best=-1
    for phase,steps in [(1,1000),(2,550)]:
        if phase==2:
            net.load_state_dict(decoder)
            net.requires_grad_(False)
            net.select.requires_grad_(True)
            for pg in opt.param_groups:pg["lr"]=.00045
        for step in range(1,steps+1):
            if phase==1:
                nweak=int(80*step/steps)
                ids=torch.cat([draw(good,192-nweak),draw(weak,nweak)])
            else:
                ids=torch.cat([draw(c,52) for c in classes]+[draw(good,36)])
            d=take(tr,ids)
            _,h,s=net(d)
            loss=attr_loss(h,d["target"])
            if phase==2:
                labelled=(d["kind"]==0)&(d["state"]>=0)
                loss+=F.cross_entropy(s[labelled],d["state"][labelled].long())
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),4)
            opt.step()
            if step in (250,500,750,steps):
                v=take(dev,(dev["kind"]==0)&(dev["state"]==2))
                r,_,_=predict(net,v)
                log.append(dict(phase=phase,step=step,n=len(r),correct=int(joint(r,v).sum()),old=int(joint(old_rows(v),v).sum())))
                if phase==1 and log[-1]["correct"]>best:
                    best=log[-1]["correct"]
                    decoder=copy.deepcopy(net.state_dict())
                    read_step=step
    # Decoder and selector are frozen. Logistic quality fit uses held-out pages only.
    c=take(calib,(calib["kind"]==0)&(calib["state"]>=0))
    r,_,f=predict(net,c)
    label=joint(r,c)&(c["state"].cpu().numpy()==2)
    mean=f.mean(0);scale=f.std(0).clamp_min(.05)
    features=(f-mean)/scale
    head=torch.nn.Linear(f.shape[1],1).cuda()
    torch.nn.init.zeros_(head.weight);torch.nn.init.constant_(head.bias,-3.)
    fit=torch.optim.Adam(head.parameters(),lr=.025)
    y=torch.from_numpy(label.astype(np.float32)).cuda()
    for _ in range(180):
        loss=F.binary_cross_entropy_with_logits(head(features)[:,0],y)+.04*head.weight.square().sum()
        fit.zero_grad(set_to_none=True);loss.backward();fit.step()
    weakdev=take(dev,dev["kind"]==0)
    r,s,f=predict(net,weakdev)
    quality=head((f-mean)/scale)[:,0].sigmoid().detach()
    actual=weakdev["state"].cpu().numpy()==2
    high=take(dev,dev["kind"]==1)
    den=len(high["xy"])+int((dev["kind"]==2).sum())
    base=int(joint(old_rows(high),high).sum())
    spatial=dict(select=thresholds(s,joint(old_rows(weakdev),weakdev)&actual,base,den),
                 full=thresholds(quality,joint(r,weakdev)&actual,base,den))
    select=content_cut(domain,dev,weakdev,s,old_rows(weakdev))
    full=content_cut(domain,dev,weakdev,quality,r)
    torch.save(dict(net=net.state_dict(),quality=head.state_dict(),mean=mean,scale=scale,
                    select=select["threshold"],full=full["threshold"]),DEST/f"{domain}.pt")
    info=dict(counts=counts,read_step=read_step,spatial_operating_points=spatial,small_batch=probe_fit,curve=log,source_dev_weak=int(actual.sum()),calibration_events=len(y),
              calibration_complete=int(y.sum()),selector=select,full=full,source_baseline_spatial_f1=200*base/den)
    save(DEST/f"{domain}_training.json",info)
    print(domain,info,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("domains",nargs="*",default=["hand","print"])
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    for domain in ap.parse_args().domains:train(domain)
