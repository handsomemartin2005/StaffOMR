"""Complete the paired dense-backbone controls without altering the frozen initial queue."""
from pathlib import Path
import sys
import cv2,torch
from acl_cohorts import D,ROOT,OL,GS,MU,SEEDS,SHOTS,sha,load,save
from acl_transfer import Data,train,EXTRA,path

def main():
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    jobs=[[s,480,d,'dense',k] for s in SEEDS for d in [GS,OL,MU] for k in ['continue']+['shot'+str(i) for i in SHOTS]]
    base=D/'runs';p=D/'dense_extension.json';spec=dict(main=sha(base/'protocol.json'),runner=sha(Path(__file__)),jobs=jobs)
    if p.exists():assert load(p)==spec
    else:save(p,spec)
    if '--freeze' in sys.argv:return
    data=Data()
    for job in jobs:
        s,n,d,arm,stage=job;folder=path(base,job);parent=folder.parent/'source'
        if not (parent/'result.json').exists() or (folder/'result.json').exists():continue
        f=data.man['folds'][d];ids=f['train'][str(n)] if stage=='continue' else sum(data.man['supports'][d][str(s)][:int(stage[4:])],[])
        train(data,folder,arm,s,ids,[],f['targets'],EXTRA,parent=parent,mode=stage)
    print('DENSE_READY',sum((path(base,j)/'result.json').exists() for j in jobs),flush=True)
if __name__=='__main__':main()
