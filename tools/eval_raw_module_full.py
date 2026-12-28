from collections import Counter
from pathlib import Path
import torch
from acl_transfer import Data, score, predict_strip
from acl_cohorts import OL, load, save
from eventnet_dual_panels import rows as members
from eventnet_source_replay import cache
from run_eventnet_dual import SEED, stage
from run_divisi_module_baseline import build

OUT=Path('outputs/acl_transfer/eventnet_dual/module_ablation/recovered/full_test')
PANELS=('main','extra','new42','other')
EXPECTED={'main':10,'extra':50,'new42':116,'other':231}
@torch.inference_mode()
def main():
    torch.set_num_threads(2); data=Data(); groups={n:[r for r in members() if r['panel']==n] for n in PANELS}
    for shots in (0,5):
      arm='full_sr'; folder=stage(arm,shots); result=load(folder/'result.json'); net=build(arm,SEED).eval(); state=torch.load(folder/'selected.pt',map_location='cpu',weights_only=True); net.load_state_dict(state['model']); thr=float(result['threshold'])
      merged=Counter(); detail={}
      for name in PANELS:
        rs=groups[name]; ids=[r['id'] for r in rs] if all(r['id'] in data.rows for r in rs) else cache(data,rs); data.prepare(ids); pred={}
        for i in ids:
          pred[i]=[[conf,p,str(d),int(j),x,y,a] for (_,j,im,_),h in data.cache[i] for conf,p,d,x,y,a in predict_strip(net,im,h[None])]
        total,pages=score(data.rows,pred,data.gold,thr); merged.update({k:total[k] for k in ('matches','predicted','reference')}); detail[name]=dict(total=total,pages=pages); save(OUT/f'{arm}_shot{shots}_raw_{name}.json',pred); print(arm,shots,name,total['event_f1'],flush=True)
      f1=200*merged['matches']/(merged['predicted']+merged['reference']); print('TOTAL',shots,f1,flush=True); save(OUT/f'{arm}_shot{shots}_raw_results.json',dict(event_f1=f1,panels=detail))
if __name__=='__main__':main()
