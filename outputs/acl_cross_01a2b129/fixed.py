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
from eventnet_dual_fixed import compare,measure,strips
for name,d in [('FP-GrandStaff',GS),('Polish Scores',MU)]:
 seed=cfg['selected'][d]['seed'];src=m['folds'][d]['train']['480']
 rows=load(X/'panels.json')[name];items={r['page']:r for r in rows}
 for i,r in items.items():
  validate(r)
  pic=strips(ROOT/r['image'],True,False,True)
  data.cache[i]=[((i,j,im,None),v) for j,((im,_),v) in enumerate(zip(pic,data.enc([a for a,_ in pic])))]
 memory=header_memory(data,src,list(items),False)
 for arm in ['grammar','dual']:
  dest=X/'matched'/name/'0'/arm
  parent=source(d,arm,seed);r=load(parent/'result.json')
  assert sha(parent/'selected.pt')==r['checkpoint'] and r['train']==src
  net=build(arm,seed);net.load_state_dict(torch.load(parent/'selected.pt',weights_only=True,map_location='cpu')['model'])
  pred=with_memory(net,data,list(items),memory,True)[1]
  pages={i:compare(items[i],[[p,t,x,y] for c,p,t,j,x,y,_ in z if c>=r['threshold']]) for i,z in pred.items()}
  c=sum(pages.values(),Counter());c.setdefault("hidden",0);total=measure(c)
  print(name,arm,total)
  save(dest/'predictions.json',pred)
  save(dest/'result.json',dict(seed=seed,threshold=r['threshold'],parent=r['checkpoint'],results={name:dict(total=total,pages=pages)}))
