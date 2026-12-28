"""Dense-control extension on the exact OLiMPiC robustness split. No change to original 63 checks."""
from acl_replication import OUT,ROOT,D,M,R,OL,SEEDS,Path,sha,load,save,validate,np,cv2
from acl_cohorts import SHOTS
import sys

def main():
    cases=[[s,480,'dense',k] for s in SEEDS for k in ['continue']+['shot'+str(i) for i in SHOTS]]
    spec=dict(cases=cases,runner=sha(Path(__file__)),original=sha(OUT/'manifest.json'),dense=sha(D/'dense_extension.json'))
    path=OUT/'dense_extension.json'
    if path.exists():assert load(path)==spec
    else:save(path,spec)
    if '--freeze' in sys.argv:return
    import torch
    from acl_transfer import Data,build,score
    from staff_query_data import strips
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    data=Data();ids=[];pending=[]
    for r in load(OUT/'manifest.json')['rows']:
        validate(r);i=r['id'];ids.append(i);data.rows[i]=r;data.cache[i]=[]
        for j,(im,_) in enumerate(strips(ROOT/r['image'],True,False,True)):
            pending.append((i,j,im,np.empty((0,10))))
    for j in range(0,len(pending),32):
        block=pending[j:j+32];mem=data.enc([e[2] for e in block]).clone()
        for entry,v in zip(block,mem):data.cache[entry[0]].append((entry,v))
    for seed,n,arm,stage in cases:
        trial=Path(OL)/f'{seed}_{n}'/arm/stage;source=D/'runs'/trial;dest=OUT/trial
        if (dest/'result.json').exists() or not (source/'result.json').exists():continue
        meta=load(source/'result.json');assert meta['checkpoint']==sha(source/'selected.pt')
        model=build(arm,seed);ck=torch.load(source/'selected.pt',map_location='cpu',weights_only=True);model.load_state_dict(ck['model']);t=ck['threshold'];assert t==meta['threshold']
        pred=data.predict(model,ids);total,pages=score(data.rows,pred,data.gold,t);assert len(pages)==50
        save(dest/'predictions.json',pred);save(dest/'result.json',dict(trial=trial.as_posix(),source=meta['checkpoint'],threshold=t,total=total,pages=pages,hash=sha(dest/'predictions.json')))
        print(str(trial),round(total['event_f1'],2),flush=True)
    print('REPLICATION_READY',len(list(OUT.glob('*/*/*/*/result.json'))),flush=True)
if __name__=='__main__':main()
