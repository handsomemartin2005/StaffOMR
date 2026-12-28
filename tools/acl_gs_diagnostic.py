"""Post-hoc GrandStaff diagnostic: freeze proposals and adapt only attributes.
Independent support strips are aligned to their own XML, using only the source checkpoint.
"""
import sys, time, hashlib, argparse
from pathlib import Path
from collections import defaultdict
from xml.etree import ElementTree as ET
import torch,cv2,numpy as np
from acl_cohorts import D,ROOT,SEEDS,SHOTS,GS,sha,load,save
from acl_transfer import Data,build,evaluate,training_batch,loss_for,EXTRA,BS
from prepare_staff_query_native_rhythm import part_groups,monotone_alignment,event_columns
from acl_coordinate_audit import evidence
BASE=D/'gs_diagnostic'

def match(groups,events):
    obs=event_columns(events);a=monotone_alignment(groups,obs,2);b=monotone_alignment(groups,obs,9)
    return {i:v for i,(_,v) in a.items() if a[i]==b.get(i)}

def aligned(data,network,ids,t):
    assert all(not data.rows[i]['test'] and data.rows[i]['dataset']==GS for i in ids)
    pred=data.predict(network,ids);bank={};stats={}
    for i in ids:
        groups=part_groups(ET.parse(ROOT/data.rows[i]['reference']).find('part'),event_attributes=True)
        stats[i]=dict(total=0,used=0,ink=[],shift=[]);bank[i]=[]
        for (_,j,im,lab),v in data.cache[i]:
            events=[dict(x=x,y=y,pitch=p) for conf,p,d,s,x,y,a in pred[i] if s==j and conf>=t]
            ref=groups.get(j+1,[]);stats[i]['total']+=sum(len(g) for _,g in ref)
            labels=[]
            for k,(typ,dots,ratio,grace,alter,clef,key) in match(ref,events).items():
                e=events[k];labels.append([e['x'],e['y'],int(e['pitch']=='R'),typ,dots,ratio,alter,clef,key,grace])
            if labels:
                y=np.asarray(labels,np.float32);arr=evidence(im,y)
                stats[i]['used']+=len(y);stats[i]['ink'].extend(arr[:,0].tolist());stats[i]['shift'].extend(arr[:,1].tolist())
                bank[i].append(((i,j,im,y),v))
    return bank,stats

def fit(data,seed,arm):
    root=BASE/str(seed)/arm;root.mkdir(exist_ok=True,parents=True)
    src=D/'runs'/GS/f'{seed}_480'/arm/'source';config=load(src/'result.json')
    ck=torch.load(src/'selected.pt',map_location='cpu',weights_only=True);net=build(arm,seed);net.load_state_dict(ck['model']);t=ck['threshold']
    groups=data.man['supports'][GS][str(seed)];all_ids=sum(groups,[])
    bank,stats=aligned(data,net,all_ids,t);save(root/'alignment.json',stats)
    for k in SHOTS:
        ids=sum(groups[:k],[])
        for mode in ['raw_frozen','aligned_frozen']:
            dest=root/(mode+'_'+str(k));dest.mkdir(exist_ok=True,parents=True)
            if (dest/'result.json').exists():continue
            pairs=[p for i in ids for p in (bank[i] if mode.startswith('aligned') else data.cache[i]) if len(p[0][3])]
            if not pairs:
                save(dest/'failure.json',dict(ids=ids,reason='No concordant training events'));continue
            net.load_state_dict(ck['model']);net.eval()
            for name,p in net.named_parameters():p.requires_grad_(name.startswith(('event_interaction.','attrs.','key_head.','alter_gate.','native_projection.')))
            entries=[p[0] for p in pairs];mem=torch.stack([p[1] for p in pairs]);torch.manual_seed(seed+10000);rng=np.random.default_rng(seed+10000)
            opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00035)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EXTRA,eta_min=.00035/12);losses=[]
            for step in range(EXTRA):
                batch=training_batch(entries,mem,rng,n=BS,key_targets=True)
                while not batch[3].numel():batch=training_batch(entries,mem,rng,n=BS,key_targets=True)
                loss=loss_for(net,batch,supervise_heat=False);opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);opt.step();sched.step();losses.append(float(loss.detach()))
            torch.save(dict(model=net.state_dict(),threshold=t,step=EXTRA),dest/'selected.pt')
            out=evaluate(data,net,t,[GS],dest);assert out[GS]['total']['predicted']==config['results'][GS]['total']['predicted']
            original=load(src/(GS+'_predictions.json'));final=load(dest/(GS+'_predictions.json'))
            for i in original:assert [e[3:6] for e in original[i] if e[0]>=t]==[e[3:6] for e in final[i] if e[0]>=t]
            meta=dict(mode=mode,arm=arm,seed=seed,shots=k,train=ids,used=sorted({e[0] for e in entries}),updates=EXTRA,threshold=t,locations=sum(len(e[3]) for e in entries),
                      parent_sha256=config['checkpoint'],checkpoint=sha(dest/'selected.pt'),results=out,losses=losses)
            save(dest/'result.json',meta);print(seed,arm,k,mode,meta['locations'],round(out[GS]['total']['event_f1'],2),flush=True)

def main():
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    code=[Path(__file__).resolve(),ROOT/'tools/prepare_staff_query_native_rhythm.py',ROOT/'tools/prepare_staff_query_grandstaff.py',ROOT/'tools/acl_transfer.py',ROOT/'tools/acl_coordinate_audit.py']
    spec=dict(frozen=sha(D/'manifest.json'),code={p.name:sha(p) for p in code},seeds=SEEDS,shots=SHOTS,mode=['raw_frozen','aligned_frozen'],status='post hoc, not a replacement for the original curve')
    if (BASE/'protocol.json').exists():assert load(BASE/'protocol.json')==spec
    else:save(BASE/'protocol.json',spec)
    todo=[(s,a) for s in SEEDS for a in ['grammar','local'] if (D/'runs'/GS/f'{s}_480'/a/'source/result.json').exists() and not (BASE/str(s)/a/'aligned_frozen_50/result.json').exists()]
    if todo:
        data=Data()
        for seed,arm in todo:fit(data,seed,arm)
    print('DIAGNOSTIC_READY',len(list(BASE.glob('*/*/*/result.json'))),flush=True)
if __name__=='__main__':main()
