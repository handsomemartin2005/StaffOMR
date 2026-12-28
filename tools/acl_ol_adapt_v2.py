"""Fixed-budget OLiMPiC adaptation extension. Does not alter the original experiment."""
from pathlib import Path
import argparse
import cv2, numpy as np, torch
from acl_transfer import Data, build, score, train, strips
from acl_cohorts import ROOT,D,OL,SEEDS,sha,load,save,validate
OUT=D/'ol_adapt_v2'


def runtime():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
    original=load(D/'runs/protocol.json')
    assert original['manifest']==sha(D/'manifest.json')
    for p,h in original['code'].items():assert sha(ROOT/p)==h,p
    return Data()


def prepare_panels(data):
    main=data.man['tests'][OL]
    data.prepare(main)
    extended=load(D/'replication/manifest.json')
    assert extended['main']==sha(D/'manifest.json')
    ids=[]
    pending=[]
    for r in extended['rows']:
        validate(r)
        i=r['id']
        assert i not in data.rows
        data.rows[i]=r
        ids.append(i)
        data.cache[i]=[]
        for j,(im,_) in enumerate(strips(ROOT/r['image'],True,False,True)):
            pending.append((i,j,im,np.empty((0,10))))
    for j in range(0,len(pending),32):
        block=pending[j:j+32]
        mem=data.enc([e[2] for e in block]).clone()
        for entry,v in zip(block,mem):data.cache[entry[0]].append((entry,v))
    assert len(main)==34 and len(ids)==191
    return main,ids


def run(arm,steps,shots,source):
    data=runtime()
    main,extra=prepare_panels(data)
    base=OUT/f'{steps}_{shots}_{source}'/arm
    conf=dict(script=sha(Path(__file__)),previous=sha(D/'runs/protocol.json'),extra=sha(D/'replication/manifest.json'),
              seeds=SEEDS,steps=steps,shots=shots,arm=arm,source=source,lrate=.00035,threshold='source',batch=24)
    if (base/'protocol.json').exists():assert conf==load(base/'protocol.json')
    else:save(base/'protocol.json',conf)
    for seed in SEEDS:
        parent=D/'runs'/OL/f'{seed}_{source}'/arm/'source'
        pm=load(parent/'result.json')
        assert pm['checkpoint']==sha(parent/'selected.pt')
        assert pm['train']==data.man['folds'][OL]['train'][str(source)]
        ids=sum(data.man['supports'][OL][str(seed)][:shots],[])
        assert len({data.rows[i]['work'] for i in ids})==shots
        assert not {data.rows[i]['work'] for i in ids}&{data.rows[i]['work'] for i in main+extra}
        dest=base/OL/str(seed)/arm/f'shot{shots}'
        train(data,dest,arm,seed,ids,[],[OL],steps,parent=parent,mode=f'shot{shots}')
        meta=load(dest/'result.json')
        assert meta['checkpoint']==sha(dest/'selected.pt') and meta['train']==ids and meta['threshold']==pm['threshold']
        if (dest/'extra.json').exists():continue
        model=build(arm,seed)
        model.load_state_dict(torch.load(dest/'selected.pt',weights_only=True,map_location='cpu')['model'])
        pred=data.predict(model,extra)
        total,pages=score(data.rows,pred,data.gold,meta['threshold'])
        assert len(pages)==50 and total['reference']==12976
        save(dest/'extra_predictions.json',pred)
        save(dest/'extra.json',dict(total=total,pages=pages,checkpoint=meta['checkpoint'],predictions=sha(dest/'extra_predictions.json')))
        print('EXTRA',seed,arm,steps,shots,total,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm',default='grammar',choices=['grammar','dense','local'])
    parser.add_argument('--steps',type=int,default=720)
    parser.add_argument('--shots',type=int,default=50)
    parser.add_argument('--source',type=int,default=480)
    run(**vars(parser.parse_args()))
