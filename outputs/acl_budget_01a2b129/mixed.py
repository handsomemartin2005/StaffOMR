from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
C=O/'acl_cross_01a2b129'
A=D/'eventnet_dual'
m=load(D/'manifest.json');rows=m['rows']
import torch,acl_transfer as tr
from eventnet_dual_domains import source,CONFIG,build
from eventnet_source_replay import BlockSampling
from evaluate_eventnet_dual import with_memory,header_memory
if sys.argv[-1]=="ol":import eventnet_source_rest_fit as sf,eventnet_rest_fit as tf
torch.set_num_threads(2);cv2.setNumThreads(1)
ol=sys.argv[-1]=='ol'
torch.set_float32_matmul_precision('highest' if ol else 'high')
data=tr.Data();plan=load(X/'plan.json')
for d in ([OL] if ol else [DO,GS,KO]):
 p=plan[d];seed=p['seed'];src=m['folds'][d]['train']['480']
 ids=m['tests'][d];data.prepare(ids)
 for k in p['shots'][1:]:
  if k==5 and d in [GS,OL]:continue
  tgt=sum(p['groups'][:k],[])
  entries,vec=data.training(src+tgt)
  if ol:
   _,accepted,_=tf.support_labels(m,k)
   entries=sf.augment(entries,{**load(sf.BASE/'labels.json'),**accepted})
  bank=tgt if d!=DO and not (d==GS and k==1) else src
  memory=header_memory(data,bank,ids,False)
  groups=[np.array([j for j,e in enumerate(entries) if e[0] in b]) for b in [set(src),set(tgt)]]
  groups=[groups[0]]*3+[groups[1]]
  if ol:
   groups=[np.array([j for j,e in enumerate(entries) if rows[e[0]]['dataset']==dom]) for dom in [GS,DO,KO,OL]]
  for arm in ['grammar','dual']:
   dest=X/d/str(k)/arm
   if (dest/'result.json').exists():continue
   parent=sf.folder(arm) if ol else source(d,arm,seed);r=load(parent/'result.json')
   assert sha(parent/'selected.pt')==r['checkpoint'] and r['train']==src and r['selected']==1200
   net=build(arm,seed);net.load_state_dict(torch.load(parent/'selected.pt',weights_only=True,map_location='cpu')['model'])
   losslog=[];stream=[]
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
    gen=BlockSampling(rng,groups) if ol else Draw()
    batch=tr.training_batch(entries,vec,gen,n=24,key_targets=True)
    if ol:stream.append(gen.picked.tolist())
    assert batch[3].numel()
    loss=tr.loss_for(net,batch);opt.zero_grad(set_to_none=True);loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True);opt.step();schedule.step();losslog.append(float(loss.detach()))
   assert len(stream)==120
   seen={entries[j][0] for z in stream for j in z}&set(tgt)
   dest.mkdir(parents=True,exist_ok=True);torch.save(net.state_dict(),dest/'adapt.pt')
   preds=with_memory(net,data,ids,memory,False)[0]
   total,pages=tr.score(data.rows,preds,data.gold,r['threshold'])
   assert total['reference']==tr.TOTAL[d] and len(pages)==10
   save(dest/'predictions.json',preds)
   save(dest/'result.json',dict(parent=r['checkpoint'],seed=seed,support=tgt,seen=len(seen),bank='source' if bank==src else 'target',threshold=r['threshold'],loss=losslog,stream=stream,checkpoint=sha(dest/'adapt.pt'),results={d:dict(total=total,pages=pages)}))
   print(d,k,arm,len(seen),len(tgt),total['event_f1'])
