"""Supplementary OLiMPiC work-level robustness check, separate from the 10-page panel."""
import random,sys,hashlib
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,cv2
from acl_cohorts import ROOT,D,OL,SEEDS,GS,DO,KO,load,save,sha,pixels,validate
from check_works import signatures
C=ROOT/'.local-tools/olimpic-1.0-synthetic';OUT=D/'replication';M=load(D/'manifest.json');R=M['rows']

def freeze():
    paths=(C/'samples.test.txt').read_text().split();pages=defaultdict(list)
    used={r['work'] for r in R.values() if r['dataset']==OL}
    for s in paths:
        if s.split('/')[1] not in used:pages[s.rsplit('-s',1)[0]].append(s)
    rng=random.Random(245197);order=sorted(pages);rng.shuffle(order);held=[]
    seen={r['pixels'] for r in R.values()};titles=set();grams=set()
    f=M['folds'][OL]
    for i in sorted(set(f['train']['480']+f['val']+M['tests'][OL]+[i for i in R if i.startswith('support_')])):
        a,b=signatures(R[i]);titles.update(a);grams.update(b)
    skips=Counter();chosen=set()
    for pg in order:
        work=pg.split('/')[1]
        if work in chosen:continue
        group=[];px=set()
        for s in sorted(pages[pg]):
            img=C/(s+'.png');ref=C/(s+'.musicxml');seq=C/(s+'.lmx');digest=pixels(img)
            r=dict(id=s.replace('/','_'),dataset=OL,work=work,page=pg,image=img.relative_to(ROOT).as_posix(),reference=ref.relative_to(ROOT).as_posix(),test=True,split='robustness',image_sha256=sha(img),reference_sha256=sha(ref),lmx_sha256=sha(seq),pixels=digest)
            a,b=signatures(r)
            if a&titles or b&grams or digest in seen|px:skips['overlap']+=1;break
            group.append(r);px.add(digest)
        else:
            held.extend(group);chosen.add(work);seen.update(px)
            if len(chosen)==50:break
    assert len(chosen)==50
    protocol=dict(rows=held,units=len(chosen),seed=245197,main=sha(D/'manifest.json'),split=sha(C/'samples.test.txt'),excluded=dict(skips),runner=sha(Path(__file__)),
                  cases=[[seed,n,arm,stage] for seed in SEEDS for n in [120,240,480] for arm in ['grammar','local','dense'] for stage in (['source','continue','shot1','shot5','shot10','shot20','shot50'] if n==480 and arm!='dense' else ['source'])])
    if (OUT/'manifest.json').exists():assert load(OUT/'manifest.json')==protocol
    else:save(OUT/'manifest.json',protocol)
    print('FROZEN',len(chosen),len(held),len(protocol['cases']),dict(skips),flush=True)

def run():
    import torch
    from acl_transfer import Data,build,score,token,read
    from staff_query_data import strips
    torch.set_num_threads(1);cv2.setNumThreads(1);torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(3*1024**3/torch.cuda.get_device_properties(0).total_memory)
    p=load(OUT/'manifest.json');assert p['runner']==sha(Path(__file__)) and p['main']==sha(D/'manifest.json')
    data=Data();ids=[];pending=[]
    for r in p['rows']:
        validate(r);i=r['id'];ids.append(i);data.rows[i]=r;data.cache[i]=[]
        for j,(im,_) in enumerate(strips(ROOT/r['image'],True,False,True)):
            pending.append((i,j,im,np.empty((0,10))))
    for j in range(0,len(pending),32):
        block=pending[j:j+32];mem=data.enc([e[2] for e in block]).clone()
        for entry,v in zip(block,mem):data.cache[entry[0]].append((entry,v))
    for seed,n,arm,stage in p['cases']:
        trial=Path(OL)/f'{seed}_{n}'/arm/stage;source=D/'runs'/trial;dest=OUT/trial
        if (dest/'result.json').exists() or not (source/'result.json').exists():continue
        meta=load(source/'result.json');assert meta['checkpoint']==sha(source/'selected.pt')
        model=build(arm,seed);ck=torch.load(source/'selected.pt',map_location='cpu',weights_only=True);model.load_state_dict(ck['model']);t=ck['threshold'];assert t==meta['threshold']
        pred=data.predict(model,ids);total,pages=score(data.rows,pred,data.gold,t);assert len(pages)==50
        save(dest/'predictions.json',pred);save(dest/'result.json',dict(trial=trial.as_posix(),source=meta['checkpoint'],threshold=t,total=total,pages=pages,hash=sha(dest/'predictions.json')))
        print(str(trial),round(total['event_f1'],2),flush=True)
    print('REPLICATION_READY',len(list(OUT.glob('*/*/*/*/result.json'))),flush=True)
if __name__=='__main__':
    if '--freeze' in sys.argv:freeze()
    else:run()
