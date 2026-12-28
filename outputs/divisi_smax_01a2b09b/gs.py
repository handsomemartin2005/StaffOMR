from pathlib import Path
import os,sys
os.environ['HF_HUB_OFFLINE']='1'
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'tools'))
from acl_cohorts import load,save,sha,O,D,DO,KO
import torch,cv2,acl_rescore as sc
from collections import Counter
from acl_transfer import Data
from eventnet_dual_domains import source,build
from evaluate_eventnet_dual import with_memory
from acl_ol_memory import retrieve
from divisi_smax import retrieve_smax
@torch.inference_mode()
def run():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('high')
    data=Data()
    from acl_cohorts import GS
    from eventnet_dual_domains import CONFIG
    from acl_transfer import score
    seed=load(CONFIG)['selected'][GS]['seed']
    ck=source(GS,'dual',seed)/'selected.pt'
    m=data.man
    ids=sum([m['tests'][t] for t in m['folds'][GS]['targets']],[])
    data.prepare(ids)
    support=m['folds'][GS]['train']['480']
    state=torch.load(ck,weights_only=True,map_location='cpu')
    threshold=load(ck.parent/'result.json')['threshold']
    for f in [retrieve,retrieve_smax]:
        net=build('dual',seed)
        net.load_state_dict(state['model'])
        pred=with_memory(net.eval(),data,ids,f(data,support,ids),True)[-1]
        total,pages=score(data.rows,{i:pred[i] for i in m['tests'][GS]},data.gold,threshold)
        print(f.__name__,total)
        if f==retrieve:assert round(total['event_f1'],2)==45.74
        else:save(out/'gs.json',dict(total=total,pages=pages))
run()
