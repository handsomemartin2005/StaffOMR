from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
import acl_transfer as tr,torch
from eventnet_dual_domains import source,CONFIG,build
torch.set_num_threads(2);cv2.setNumThreads(1)
torch.set_float32_matmul_precision('high')
m=load(D/'manifest.json');cfg=load(CONFIG)
assert cfg['manifest']==sha(D/'manifest.json')
tr.build=build
data=tr.Data()
save(X/'protocol.json',dict(manifest=cfg['manifest'],driver=sha(Path(__file__)),mode='shot5',steps=120,selection=cfg['selected']))
for d in [GS,MU]:
 seed=cfg['selected'][d]['seed']
 parent=source(d,'dual',seed)
 ref=load(source(d,'grammar',seed).parent/'shot5/result.json')
 ids=sum(m['supports'][d][str(seed)][:5],[])
 assert ids==ref['train'] and ref['updates']==120
 folder=tr.path(X,(seed,480,d,'dual','shot5'))
 assert sha(parent/'selected.pt')==load(parent/'result.json')['checkpoint']
 tr.train(data,folder,'dual',seed,ids,[],[d],120,parent=parent,mode='shot5')
 result=load(folder/'result.json')
 assert ref['sample_stream']==result['sample_stream']
 print(d,ref['results'][d]['total'],result['results'][d]['total'])
