from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
import torch,acl_transfer as tr
from eventnet_dual_domains import source,CONFIG,build
from eventnet_source_replay import BlockSampling
from evaluate_eventnet_dual import with_memory,header_memory
torch.set_num_threads(2);cv2.setNumThreads(1);torch.set_float32_matmul_precision('high')
data=tr.Data();m=data.man;cfg=load(CONFIG)
assert sha(D/'manifest.json')==cfg['manifest']
for d in [GS,DO,KO,MU]:
 seed=cfg['selected'][d]['seed'];src=m['folds'][d]['train']['480']
 for k in ([0,5] if d in (GS,MU) else [0]):
  tgt=sum(m['supports'][d][str(seed)][:5],[]) if k else []
  tests=[d] if k else m['folds'][d]['targets']
  ids=sum([m['tests'][t] for t in tests],[])
  data.prepare(ids)
  memory=None
  if not(k and d==MU):memory=header_memory(data,tgt or src,ids,False)
  if k:
   entries,vec=data.training(src+tgt)
   groups=[np.array([j for j,e in enumerate(entries) if e[0] in bank]) for bank in [set(src),set(tgt)]]
   groups=[groups[0]]*3+[groups[1]]
  for arm in ['grammar','dual']:
   dest=X/'matched'/d/str(k)/arm
   if (dest/'result.json').exists():continue
   parent=source(d,arm,seed);r=load(parent/'result.json')
   assert sha(parent/'selected.pt')==r['checkpoint'] and r['train']==src and r['selected']==1200
   net=build(arm,seed);net.load_state_dict(torch.load(parent/'selected.pt',weights_only=True,map_location='cpu')['model'])
   losslog=[];stream=[]
   if k:
    net.train();torch.manual_seed(seed+10000);rng=np.random.default_rng(seed+10000)
    opt=torch.optim.AdamW(net.parameters(),lr=.00035)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,120,eta_min=.00035/12)
    class Draw:
     def integers(self,*a,**kw):
      if kw.get('size')==24:
       z=np.concatenate([rng.choice(b,size=6) for b in groups]);rng.shuffle(z);stream.append(z.tolist());return z
      return rng.integers(*a,**kw)
     def __getattr__(self,x):return getattr(rng,x)
    for step in range(120):
     batch=tr.training_batch(entries,vec,Draw(),n=24,key_targets=True)
     loss=tr.loss_for(net,batch);opt.zero_grad(set_to_none=True);loss.backward()
     torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True);opt.step();schedule.step();losslog.append(float(loss.detach()))
    assert len(stream)==120 and set(tgt)<={entries[j][0] for z in stream for j in z}
    dest.mkdir(parents=True,exist_ok=True);torch.save(net.state_dict(),dest/'adapt.pt')
   preds=with_memory(net,data,ids,memory,not k)[-1] if memory else data.predict(net,ids)
   totals={}
   for t in tests:
    total,pages=tr.score(data.rows,{i:preds[i] for i in m['tests'][t]},data.gold,r['threshold'])
    assert total['reference']==tr.TOTAL[t] and len(pages)==10
    totals[t]=dict(total=total,pages=pages)
    print(d,k,arm,t,total['event_f1'])
   save(dest/'predictions.json',preds)
   save(dest/'result.json',dict(parent=r['checkpoint'],seed=seed,support=tgt,threshold=r['threshold'],loss=losslog,stream=stream,results=totals,vsm=memory is not None,views=1 if k else 4))
