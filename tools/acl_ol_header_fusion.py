"""Compare support-trained header readers on the frozen 720-step OLiMPiC model."""
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from acl_cohorts import D, ROOT, OL, SEEDS, load, save, sha
from acl_ol_adapt_v2 import runtime, prepare_panels, OUT
from acl_ol_memory import retrieve, predict
from acl_transfer import build, CLEF_BASES, score
from staff_full_header import KeyNet, keylog

DEST = OUT/'header_fusion'
STEPS = 500
ARMS = {'reader':(0.,1.), 'mean':(.5,.5), 'sum':(1.,1.), 'vsm2':(2.,0.), 'cnn_sum':(1.,1.), 'cnn_mean':(.5,.5)}

class NoSequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(288,256),nn.SiLU(),nn.Linear(256,96))
    def forward(self,x):
        return self.mlp(x),None


def header(im):
    a=np.zeros((96,128),np.uint8)
    w=min(128,im.shape[1])
    a[:,:w]=im[16:112,:w]
    return a


def training_set(data,support):
    entries,_=data.training(support)
    crops,labels,used=[],[],[]
    for i,j,im,y in entries:
        v=y[(y[:,2]==0)&(np.abs(y[:,8])<=7)]
        if len(v)==0:continue
        base,key=map(int,v[v[:,0].argmin(),7:9])
        if base not in CLEF_BASES:continue
        crops.append(header(im))
        labels.append((CLEF_BASES.index(base),key))
        used.append([i,int(j)])
    return torch.tensor(np.stack(crops),device='cuda'),torch.tensor(labels,device='cuda'),used


def fit(x,y,seed,kind,dst):
    torch.manual_seed(seed)
    net=KeyNet().cuda()
    if kind=='cnn':net.seq=NoSequence().cuda()
    for layer in [net.pos,net.attn]:layer.requires_grad_(False)
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.002,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0001)
    rng=torch.Generator(device='cuda').manual_seed(seed+16000)
    losses=[]
    seen=torch.zeros(len(x),device='cuda',dtype=torch.bool)
    start=time.monotonic()
    for _ in range(STEPS):
        idx=torch.randint(len(x),(32,),generator=rng,device='cuda')
        seen[idx]=True
        a=x[idx].float()
        # Horizontal translation and minor baseline/scale variation, same stream for both readers.
        t=torch.rand((32,4),generator=rng,device='cuda')*2-1
        theta=torch.zeros(32,2,3,device='cuda')
        theta[:,0,0]=1+.035*t[:,0]
        theta[:,1,1]=1+.025*t[:,1]
        theta[:,0,2]=.045*t[:,2]
        theta[:,1,2]=.025*t[:,3]
        grid=F.affine_grid(theta,a[:,None].shape,align_corners=False)
        a=F.grid_sample(a[:,None],grid,align_corners=False)[:,0]
        sign,count,clef,*_=net(a,idx.new_full((len(idx),),128))
        c,k=y[idx].T
        loss=F.cross_entropy(clef,c)+F.cross_entropy(sign,k.sign()+1)+F.cross_entropy(count,k.abs())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
        opt.step()
        sch.step()
        losses.append(loss.detach())
    assert seen.all()
    vals=torch.stack(losses).cpu().numpy()
    assert np.isfinite(vals).all()
    torch.save(net.state_dict(),dst)
    meta=dict(seconds=time.monotonic()-start,parameters=sum(p.numel() for p in params),first=float(vals[:25].mean()),last=float(vals[-25:].mean()),hash=sha(dst))
    print('FIT',seed,kind,meta,flush=True)
    return net.eval(),meta


@torch.no_grad()
def read(net,data,targets):
    entries=[((i,int(j)),header(im)) for i in targets for (_,j,im,_),_ in data.cache[i]]
    result={}
    for n in range(0,len(entries),64):
        sub=entries[n:n+64]
        x=torch.tensor(np.stack([a for _,a in sub]),device='cuda')
        z=net(x,torch.full((len(x),),128,device='cuda',dtype=torch.long))
        for (ij,_),c,k in zip(sub,z[2].softmax(1),keylog(z).softmax(1)):result[ij]=(c,k)
    return result


def run():
    data=runtime()
    main,extra=prepare_panels(data)
    targets=main+extra
    cfg=dict(steps=STEPS,seeds=SEEDS,arms=ARMS,primary='mean',support_pages=50,
             script=sha(Path(__file__)),model=sha(ROOT/'tools/staff_full_header.py'),memory=sha(ROOT/'tools/acl_ol_memory.py'),
             main=sha(D/'manifest.json'),extra=sha(D/'replication/manifest.json'))
    assert cfg['memory']==load(OUT/'memory/protocol.json')['runner']
    if (DEST/'protocol.json').exists():
        import json
        assert load(DEST/'protocol.json')==json.loads(json.dumps(cfg))
    else:save(DEST/'protocol.json',cfg)
    for seed in SEEDS:
        support=sum(data.man['supports'][OL][str(seed)][:50],[])
        src=OUT/'720_50_480/grammar'/OL/str(seed)/'grammar/shot50'
        base=OUT/'memory/720'/str(seed)
        ref=load(base/'result.json')
        m=load(src/'result.json')
        assert support==m['train']==ref['support']
        assert len({data.rows[i]['work'] for i in support})==50
        assert not {data.rows[i]['work'] for i in support}&{data.rows[i]['work'] for i in targets}
        assert ref['source']==m['checkpoint']==sha(src/'selected.pt')
        ck=torch.load(src/'selected.pt',map_location='cpu',weights_only=True)
        thr=ck['threshold']
        assert thr==m['threshold']==ref['threshold']
        dst=DEST/str(seed)
        dst.mkdir(parents=True,exist_ok=True)
        x,y,used=training_set(data,support)
        meta=dict(support=support,used=used,threshold=thr,checkpoint=m['checkpoint'])
        votes=retrieve(data,support,targets)
        learned={}
        for kind in ('bigru','cnn'):
            net,meta[kind]=fit(x,y,seed,kind,dst/(kind+'.pt'))
            learned[kind]=read(net,data,targets)
        save(dst/'training.json',meta)
        for arm,(a,b) in ARMS.items():
            learned_votes=learned['cnn' if arm.startswith('cnn') else 'bigru']
            mem={ij:tuple(a*p+b*q for p,q in zip(v,learned_votes[ij])) for ij,v in votes.items()}
            model=build('grammar',seed)
            model.load_state_dict(ck['model'])
            preds=predict(data,targets,model,mem)
            result={}
            for panel,ids in [('main',main),('extra',extra)]:
                pred={i:preds[i] for i in ids}
                total,pages=score(data.rows,pred,data.gold,thr)
                assert len(pages)==(10 if panel=='main' else 50) and total['reference']==(1798 if panel=='main' else 12976)
                dest=dst/arm/(panel+'.json')
                save(dest,pred)
                result[panel]=dict(total=total,pages=pages,hash=sha(dest))
            save(dst/arm/'result.json',result)
            print('DONE',seed,arm,[round(result[panel]['total']['event_f1'],3) for panel in ['main','extra']],flush=True)

if __name__=='__main__':run()
