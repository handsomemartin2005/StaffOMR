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
    B=O/'acl_budget_01a2b129'
    for ds in (DO,KO):
        plan=load(B/'plan.json')[ds]
        seed=plan['seed']
        ids=data.man['tests'][ds];data.prepare(ids)
        refs=load(O/'divisi_final_audit'/f'{ds}_reference_check.json')
        for k in (0,5):
            ck=B/ds/'5/dual/adapt.pt' if k else source(ds,'dual',seed)/'selected.pt'
            folder=ck.parent if k else O/'acl_cross_01a2b129/matched'/ds/'0/dual'
            threshold=load(folder/'result.json')['threshold']
            state=torch.load(ck,weights_only=True,map_location='cpu')
            support=sum(plan['groups'][:5],[]) if k and ds!=DO else data.man['folds'][ds]['train']['480']
            for f in [retrieve,retrieve_smax]:
                net=build('dual',seed)
                net.load_state_dict(state.get('model',state))
                bank=f(data,support,ids)
                pred=with_memory(net.eval(),data,ids,bank,k==0)[-1]
                c=Counter()
                for pg,r in refs.items():
                    seq=[];ev=Counter()
                    for i in r['systems']:
                        e=[z for z in pred[i] if z[0]>=threshold]
                        ev.update(sc.token(z[1],z[2]) for z in e)
                        seq.extend(sc.seq_from_events(e))
                    c.update(sc.counts(ev,sc.gold(r['systems'][0])))
                    c.update(tokens=len(r['tokens']),edit=sc.distance(seq,r['tokens']))
                c.update(event_f1=200*c['matches']/(c['predicted']+c['reference']),ser=100*c['edit']/c['tokens'])
                print(ds,k,f.__name__,c)
                if f==retrieve:
                    old=load(O/'divisi_final_audit/page_ser'/ds/f'Divisi{k}.json')['total']
                    assert all(c[z]==old[z] for z in ['matches','predicted','reference','edit','tokens']),old
                else:save(out/f'{ds}{k}.json',dict(checkpoint=sha(ck),total=dict(c),predictions=pred))
run()
