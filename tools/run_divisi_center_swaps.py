"""Class-agnostic event centers from Ultralytics, with the frozen Divisi attribute readout.

Run with Python 3.11. A 12 x 8 pixel pseudo-box describes a point target
at one staff space height. The score is attached to its nearest grid cell.
"""
import argparse, sys, os
from pathlib import Path
import cv2, torch, numpy as np
from torch import nn
from acl_cohorts import ROOT,O,D,OL,DO,KO,GS,load,save,sha
from acl_transfer import Data,training_batch,score,CUTS
from eventnet_source_replay import BlockSampling,DOMAINS
from eventnet_source_rest_fit import augment,folder
from eventnet_dual_domains import source
from eventnet_dual import DualEventNet
from eventnet_dual_panels import rows as members
from eventnet_dual_supplement import cache
from evaluate_eventnet_dual import prepare,with_memory,header_memory
from score_eventnet_budgets import sc,fresh
from summarize_eventnet_dual import TEST,write
from summarize_eventnet_additions import COUNTS
from summarize_eventnet_dual import total,numbers,metrics
sys.path.append(str(ROOT/'.local-tools/yolo-venv/Lib/site-packages'))
from ultralytics.nn.tasks import DetectionModel,RTDETRDetectionModel
from ultralytics.cfg import get_cfg
from ultralytics import __version__
from collections import Counter,defaultdict
BASE=D/'eventnet_dual'
BUDGET=O/'acl_budget_01a2b129'
OUT=BASE/'center_swaps'
PLAN=load(BUDGET/'plan.json')

def detector(kind):
    if kind=='yolo':
        model=DetectionModel('yolo11n.yaml',ch=1,nc=1,verbose=False)
    else:
        model=RTDETRDetectionModel('rtdetr-l.yaml',ch=1,nc=1,verbose=False)
    model.nc=1
    model.args=get_cfg()
    return model.cuda()

class CenterSwap(DualEventNet):
    def forward(self,x,*args,**kwargs):
        base=super().forward(x,*args,**kwargs)
        z=self.detector(x)[0]
        if self.kind=='yolo':
            z=z.transpose(1,2)
            xy=z[:,:,:2]/4
        else:
            xy=z[:,:,:2]*z.new_tensor([64,32])
        assert xy.shape[:2]==z[:,:,4].shape
        xy=xy.round().long()
        index=xy[:,:,0].clamp(0,63)+64*xy[:,:,1].clamp(0,31)
        heat=torch.zeros_like(base[0]).flatten(1)
        heat.scatter_reduce_(1,index,z[:,:,4].float(),reduce='amax')
        return (torch.logit(heat.view_as(base[0]),eps=1e-7),*base[1:])

def model_for(ds,k,kind,det):
    seed=PLAN[ds]['seed']
    if ds==OL:
        path=(BASE/'joint_rests/models/mixed5/dual' if k else folder('dual'))/'selected.pt'
    else:
        path=BUDGET/ds/'5/dual/adapt.pt' if k else source(ds,'dual',seed)/'selected.pt'
    state=torch.load(path,map_location='cpu',weights_only=True)
    model=CenterSwap()
    model.load_state_dict(state.get('model',state))
    model.detector=det
    model.kind=kind
    model.attachment_hash=sha(path)
    return model.cuda().eval()

def step(model,bat):
    x,_,indices,_=bat
    idx,y,xpos=indices
    boxes=torch.stack([xpos/64,y/32,torch.full_like(y,12,dtype=torch.float)/256,torch.full_like(y,8,dtype=torch.float)/128],1)
    b={'img':x,'batch_idx':idx,'cls':torch.zeros((len(idx),1),device=x.device),'bboxes':boxes}
    loss=model(b)[0].sum()
    return loss

def fit(data,ds,k,kind,det,dest,lock):
    seed=PLAN[ds]['seed']
    src=data.man['folds'][ds]['train']['480']
    tgt=sum(PLAN[ds]['groups'][:5],[]) if k else []
    entries,h=data.training(src+tgt)
    if ds==OL:
        labels=load(BASE/'source_rests/training/labels.json')
        if k:labels.update(load(BASE/'rest_repair/support5.json'))
        entries=augment(entries,labels)
    if k:
        domains=np.array([data.rows[e[0]]['dataset'] for e in entries])
        groups=([np.flatnonzero(domains==d) for d in (*DOMAINS,OL)] if ds==OL else
                [np.flatnonzero(domains!=ds)]*3+[np.flatnonzero(domains==ds)])
    steps=120 if k else 1200
    lr=(.00035 if k else .0015) if kind=='yolo' else (.00003 if k else .0001)
    ck=dest/'selected.pt'
    if ck.exists():
        prior=load(dest/'trained.json')
        assert prior['protocol']==lock and prior['sha256']==sha(ck)
        det.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
        return
    det.train()
    torch.manual_seed(seed+10000*int(bool(k)))
    rng=np.random.default_rng(seed+10000*int(bool(k)))
    opt=torch.optim.AdamW(det.parameters(),lr=lr)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr/12)
    logs=[]
    for j in range(steps):
        sampler=BlockSampling(rng,groups) if k else rng
        batch=training_batch(entries,h,sampler,n=24,key_targets=True)
        opt.zero_grad(set_to_none=True)
        loss=step(det,batch)
        loss.backward()
        nn.utils.clip_grad_norm_(det.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        logs.append(float(loss.detach()))
        if j%100==99:print(ds,kind,k,j+1,logs[-1],flush=True)
    dest.mkdir(exist_ok=True,parents=True)
    torch.save(det.state_dict(),ck)
    save(dest/'trained.json',dict(protocol=lock,sha256=sha(ck),losses=logs,lr=lr,steps=steps,
          parent=sha(dest.parent/'0/selected.pt') if k else None,train=src+tgt,
          parameters=sum(v.numel() for v in det.parameters() if v.requires_grad)))

@torch.inference_mode()
def evaluate(data,ds,k,kind,det,dest):
    model=model_for(ds,k,kind,det)
    source_ids=data.man['folds'][ds]['train']['480']
    bank_ids=source_ids if not k or ds==DO else sum(PLAN[ds]['groups'][:5],[])
    if k==0 and not (dest/'threshold.json').exists():
        val=data.man['folds'][ds]['val']
        assert all(data.rows[i]['dataset']!=ds and not data.rows[i]['test'] for i in val)
        raw=data.predict(model,val)
        f,t=max((score(data.rows,raw,data.gold,c)[0]['event_f1'],c) for c in CUTS)
        save(dest/'threshold.json',dict(threshold=t,validation=val,event_f1=f))
    threshold=load(dest.parent/'0/threshold.json')['threshold']
    prepared=prepare(data) if ds==OL else {'main':data.man['tests'][ds]}
    if ds!=OL:data.prepare(prepared['main'])
    for p in (TEST if ds==OL else ['main']):
        path=dest/(p+'.json')
        if path.exists():continue
        if ds==OL:
            group=[r for r in members() if r['panel']==p]
            for r in group:sc.R[r['id']]=r
        ids=prepared.get(p) or cache(data,group)
        memory=header_memory(data,bank_ids,ids,False)
        # with_memory installs a context on its argument. Keep it local to this panel.
        original=model.pitch_distribution
        try: pred=with_memory(model,data,ids,memory,k==0)[-1]
        finally:model.pitch_distribution=original
        raw={i:[e for e in es if e[0]>=threshold] for i,es in pred.items()}
        agg,pages=score(data.rows,raw,data.gold,threshold)
        if ds==OL:
            detail,issues=fresh(raw,threshold,sc.R)
            assert not issues
            counts=total(detail.values(),COUNTS)
            assert counts['matches']==agg['matches']
            agg.update(edit=counts['edit'],tokens=counts['tokens'],ser=metrics(counts)['ser'])
        if p=='main':assert len(pages)==10 and agg['reference']=={OL:1798,GS:884,DO:656,KO:4482}[ds]
        save(dest/(p+'_events.json'),raw)
        save(path,dict(total=agg,pages=pages,threshold=threshold,bank=bank_ids,readout=model.attachment_hash,
                       predictions=sha(dest/(p+'_events.json')),checkpoint=sha(dest/'selected.pt'),
                       parameters=sum(v.numel() for v in model.parameters() if v.requires_grad)))
        print(ds,k,kind,p,agg,flush=True)

def run(kind,ds):
    seed=PLAN[ds]['seed']
    data=Data()
    torch.manual_seed(seed)
    det=detector(kind)
    base=OUT/kind/ds
    cfg=dict(driver=sha(Path(__file__)),detector=kind,version=__version__,seed=seed,
             frozen=data.man['frozen'],manifest=sha(D/'manifest.json'),plan=sha(BUDGET/'plan.json'),
             box=[12,8],labels='recovered' if ds==OL else 'original',batch=24,updates=[1200,120])
    if (base/'protocol.json').exists():assert load(base/'protocol.json')==cfg
    else:save(base/'protocol.json',cfg)
    for k in (0,5):
        fit(data,ds,k,kind,det,base/str(k),sha(base/'protocol.json'))
    for k in (0,5):
        data=Data()
        det.load_state_dict(torch.load(base/str(k)/'selected.pt',map_location='cpu',weights_only=True))
        evaluate(data,ds,k,kind,det,base/str(k))

if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    ap=argparse.ArgumentParser()
    ap.add_argument('kind',choices=['yolo','rtdetr'])
    ap.add_argument('folds',nargs='*')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.smoke:
        net=detector(args.kind)
        x=torch.zeros((2,1,128,256),device='cuda')
        loss=step(net,(x,None,torch.tensor([[0,1],[14,16],[25,34]],device='cuda'),None))
        loss.backward()
        with torch.no_grad():
            m=model_for(OL,0,args.kind,net)
            print(loss.item(),m(x,torch.zeros((2,8,384),device='cuda'),native=x)[0].shape)
    else:
        for dataset in args.folds:run(args.kind,dataset)
