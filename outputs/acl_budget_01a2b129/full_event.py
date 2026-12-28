from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
C=O/'acl_cross_01a2b129'
A=D/'eventnet_dual'
m=load(D/'manifest.json');rows=m['rows']

import torch,acl_transfer as tr,gc
from eventnet_dual_domains import build
from evaluate_eventnet_dual import header_memory,with_memory
from eventnet_dual_supplement import cache
torch.set_num_threads(2);cv2.setNumThreads(1);torch.set_float32_matmul_precision('highest')
data=tr.Data();plan=load(X/'plan.json')
samples=[r for r in load(A/'supplement/manifest.json')['rows'] if r['panel']!='dev30']
main=m['tests'][OL];extra=[r for r in samples if r['panel']!='main']
assert set(main)=={r['id'] for r in samples if r['panel']=='main'} and len(samples)==1493 and len({r['page'] for r in samples})==407
data.prepare(main)
for j in range(0,len(extra),96):
 f=X/'full_event'/f'{j}.json'
 if f.exists():continue
 ids=cache(data,extra[j:j+96]);out={}
 for k in [1,10,20,50]:
  tgt=sum(plan[OL]['groups'][:k],[]);data.prepare(tgt)
  memory=header_memory(data,tgt,ids,False)
  for arm in ['grammar','dual']:
   dest=X/OL/str(k)/arm;r=load(dest/'result.json')
   assert sha(dest/'adapt.pt')==r['checkpoint']
   net=build(arm,77142);net.load_state_dict(torch.load(dest/'adapt.pt',map_location='cpu',weights_only=True))
   pred=with_memory(net,data,ids,memory,False)[0]
   out[str(k)+arm]={i:[e for e in v if e[0]>=r['threshold']] for i,v in pred.items()}
   del net;gc.collect()
 save(f,out);print(j)
 for i in ids:del data.cache[i]
for r in extra:data.rows[r['id']]=r
preds={str(k)+a:load(X/OL/str(k)/a/'predictions.json') for k in [1,10,20,50] for a in ['grammar','dual']}
for j in range(0,len(extra),96):
 for name,v in load(X/'full_event'/f'{j}.json').items():preds[name].update(v)
for name,pred in preds.items():
 th=load(X/OL/name[:-len('grammar') if 'grammar' in name else -4]/('grammar' if 'grammar' in name else 'dual')/'result.json')['threshold']
 total,pages=tr.score(data.rows,pred,data.gold,th)
 assert len(pred)==1493 and len(pages)==407 and total['reference']==95369
 save(X/'full_event'/(name+'.json'),dict(total=total,pages=pages));print(name,total)

