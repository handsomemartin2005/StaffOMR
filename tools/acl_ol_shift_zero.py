"""Zero-target-label check of the same fixed shifted-view consensus on source-only VSM."""
import time
import numpy as np
import cv2
import torch
import acl_rescore as sc
from acl_score_zeus_replication import score
from acl_cohorts import ROOT,D,OL,SEEDS,load,save,sha
from acl_ol_shift_consensus import SHIFT,combine,RESULT,OUT,Data,prepare_panels,build,Context,retrieve,predict_strip


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
    data=Data()
    main,extra=prepare_panels(data)
    sc.R.update({i:data.rows[i] for i in extra})
    dest=RESULT/'zero'
    low=OUT/'low'
    proto=load(low/'protocol.json')
    assert proto['main']==sha(D/'manifest.json') and proto['rep']==sha(D/'replication/manifest.json')
    assert proto['memory']==sha(ROOT/'tools/acl_ol_memory.py')
    assert sha(ROOT/'tools/acl_ol_shift_consensus.py')==load(RESULT/'protocol.json')['script']
    save(dest/'protocol.json',dict(steps=0,source=480,source_only=True,offsets=SHIFT,seeds=SEEDS,script=sha(ROOT/'tools/acl_ol_shift_zero.py'),parent=sha(RESULT/'protocol.json')))
    totals=[];pages=[];pairs=[]
    for seed in SEEDS:
        source=D/'runs'/OL/f'{seed}_480/grammar/source'
        support=data.man['folds'][OL]['train']['480']
        meta=load(source/'result.json')
        original=load(low/'480_0'/str(seed)/'result.json')
        assert support==meta['train']==original['support'] and len(support)==480
        assert all(data.rows[i]['dataset']!=OL for i in support)
        assert sha(source/'selected.pt')==meta['checkpoint']==original['source']
        ck=torch.load(source/'selected.pt',map_location='cpu',weights_only=True)
        t=ck['threshold']
        assert t==meta['threshold']==original['threshold']
        memory=retrieve(data,support,main+extra)
        model=build('grammar',seed)
        model.load_state_dict(ck['model'])
        model.eval()
        ctx=Context(model)
        for panel,ids in [('main',main),('extra',extra)]:
            modes={'single':{},'shift':{}}
            for i in ids:
                for pred in modes.values():pred[i]=[]
                for (_,j,im,_),mem in data.cache[i]:
                    ctx.c,ctx.k=memory[i,j]
                    views=[]
                    for s in SHIFT:
                        image=np.pad(im,((0,0),(s,0))) if s else im
                        views.append([[conf,p,str(d),int(j),x-s,y,a] for conf,p,d,x,y,a in predict_strip(model,image,mem[None]) if x>=s])
                    modes['single'][i].extend(views[0]);modes['shift'][i].extend(combine(views))
            for mode,pred in modes.items():
                path=dest/str(seed)/f'{panel}_{mode}.json'
                save(path,pred)
                rec=sc.rescore(load(path),OL,threshold=t) if panel=='main' else score(load(path),t)
                assert not rec['total']['failed'] and not rec['total']['conversion_failed']
                if mode=='single':
                    drift=rec['total']['event_f1']-original[panel]['total']['event_f1']
                    assert abs(drift)<.15,drift
                info=dict(panel=panel,mode=mode,seed=seed)
                totals.append({**info,**rec['total'],'threshold':t,'single_drift':drift,'sha256':sha(path)})
                pages.extend({**info,'page':p,**r} for p,r in rec['pages'].items())
                print(seed,panel,mode,rec['total']['event_f1'],drift,flush=True)
    assert len(pages)==360 and len(totals)==12
    sc.table(dest/'results.csv',totals)
    sc.table(dest/'pages.csv',pages)
    for panel,n in [('main',10),('extra',50)]:
        draws=np.random.default_rng(203152).integers(n,size=(10000,n))
        def stats(mode):
            a=np.array([[[r[k] for k in ['matches','predicted','reference']] for r in sorted(pages,key=lambda x:x['page']) if (r['seed'],r['panel'],r['mode'])==(s,panel,mode)] for s in SEEDS])
            assert a.shape==(3,n,3)
            def f(x):return 200*x[...,0]/(x[...,1]+x[...,2])
            return f(a.sum(1)).mean(),f(a[:,draws].sum(2)).mean(0),f(a).mean(0)
        x,u,w=stats('shift');y,v,z=stats('single')
        lo,hi=np.percentile(u-v,[2.5,97.5])
        row=dict(panel=panel,single=y,shift=x,delta=x-y,lo=lo,hi=hi,wins=int((w>z).sum()),ties=int((w==z).sum()),losses=int((w<z).sum()))
        pairs.append(row);print(row)
    sc.table(dest/'paired.csv',pairs)

if __name__=='__main__':
    run()
