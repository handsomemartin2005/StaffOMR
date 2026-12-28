"""Exploratory OLiMPiC shifted-view consensus. No extra labels or fitting."""
from collections import defaultdict
from pathlib import Path
import time
import cv2
import torch
import numpy as np
from acl_cohorts import ROOT,D,OL,SEEDS,load,save,sha
from acl_ol_adapt_v2 import OUT, prepare_panels
from acl_ol_header_fusion import KeyNet, read, retrieve, DEST
from acl_ol_memory import Context
from acl_transfer import Data,build,predict_strip,score

SHIFT=(0,49,98,147)
RESULT=OUT/'shift_consensus'


def combine(views):
    # One vote per view on the same staff position. Keep chord tones separate.
    by_row=defaultdict(list)
    for v,events in enumerate(views):
        for e in events:
            by_row[e[5]].append((v,e))
    out=[]
    for events in by_row.values():
        groups=[]
        for v,e in sorted(events,key=lambda x:-x[1][0]):
            nearest=min(((abs(e[4]-g[0][1][4]),j) for j,g in enumerate(groups)
                         if abs(e[4]-g[0][1][4])<=6 and all(k!=v for k,_ in g)),default=None)
            if nearest is None:
                groups.append([(v,e)])
            else:
                groups[nearest[1]].append((v,e))
        for g in groups:
            votes=defaultdict(float)
            for _,e in g:
                votes[e[1],e[2]]+=e[0]
            best=max(votes,key=votes.get)
            rep=next(e for _,e in g if (e[1],e[2])==best)
            out.append([sum(votes.values())/len(views),*rep[1:]])
    return sorted(out,key=lambda e:(e[4],e[5]))


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory)
    proto=load(DEST/'protocol.json')
    assert sha(D/'manifest.json')==proto['main'] and sha(D/'replication/manifest.json')==proto['extra']
    for key,name in [('script','acl_ol_header_fusion'),('memory','acl_ol_memory'),('model','staff_full_header')]:
        assert proto[key]==sha(ROOT/f'tools/{name}.py')
    old=load(D/'runs/protocol.json')['code']
    current={p:sha(ROOT/p) for p in old}
    diff={p:h for p,h in current.items() if h!=old[p]}
    # Upstream cleanup changed the training driver. Verify restored baselines below.
    assert all(Path(p).name=='acl_transfer.py' for p in diff),diff
    data=Data()
    main,extra=prepare_panels(data)
    targets=main+extra
    spec=dict(offsets=SHIFT,arms=['mean','sum'],primary='mean',seeds=SEEDS,script=sha(Path(__file__)),
              source=sha(DEST/'protocol.json'),current=current,historical=old,driver_diff=diff)
    save(RESULT/'protocol.json',spec)
    for seed in SEEDS:
        folder=DEST/str(seed)
        train=load(folder/'training.json')
        support=sum(data.man['supports'][OL][str(seed)][:50],[])
        assert support==train['support'] and len({data.rows[i]['work'] for i in support})==50
        assert not {data.rows[i]['work'] for i in support}&{data.rows[i]['work'] for i in targets}
        ckpath=OUT/'720_50_480/grammar'/OL/str(seed)/'grammar/shot50/selected.pt'
        assert sha(ckpath)==train['checkpoint'] and sha(folder/'bigru.pt')==train['bigru']['hash']
        ck=torch.load(ckpath,map_location='cpu',weights_only=True)
        thr=ck['threshold']
        assert thr==train['threshold']
        vsm=retrieve(data,support,targets)
        net=KeyNet().cuda()
        net.load_state_dict(torch.load(folder/'bigru.pt',map_location='cpu',weights_only=True))
        reader=read(net.eval(),data,targets)
        for arm in spec['arms']:
            model=build('grammar',seed)
            model.load_state_dict(ck['model'])
            model.eval()
            ctx=Context(model)
            a,b=proto['arms'][arm]
            for panel,ids in [('main',main),('extra',extra)]:
                original=load(folder/arm/'result.json')[panel]
                assert sha(folder/arm/(panel+'.json'))==original['hash']
                base={};pred={}
                start=time.monotonic()
                for i in ids:
                    base[i]=[];pred[i]=[]
                    for (_,j,im,_),mem in data.cache[i]:
                        ctx.c,ctx.k=[a*u+b*v for u,v in zip(vsm[i,j],reader[i,j])]
                        views=[]
                        for s in SHIFT:
                            image=np.pad(im,((0,0),(s,0))) if s else im
                            views.append([[conf,p,str(t),int(j),x-s,y,attr]
                                          for conf,p,t,x,y,attr in predict_strip(model,image,mem[None]) if x>=s])
                        base[i].extend(views[0]);pred[i].extend(combine(views))
                elapsed=time.monotonic()-start
                dest=RESULT/str(seed)/arm
                total0,pages0=score(data.rows,base,data.gold,thr)
                assert pages0.keys()==original['pages'].keys()
                drift=total0['event_f1']-original['total']['event_f1']
                assert abs(drift)<0.15, (total0,original['total'])
                total,pages=score(data.rows,pred,data.gold,thr)
                assert len(pages)==(10 if panel=='main' else 50) and total['reference']==(1798 if panel=='main' else 12976)
                path=dest/(panel+'.json')
                save(path,pred)
                save(dest/(panel+'_single.json'),base)
                save(dest/(panel+'_scores.json'),dict(pages=pages,total=total,baseline=total0,threshold=thr,
                      baseline_pages=pages0,drift=drift,single_hash=sha(dest/(panel+'_single.json')),
                      hash=sha(path),seconds=elapsed,protocol=sha(RESULT/'protocol.json')))
                print(seed,arm,panel,'F1',total0['event_f1'],total['event_f1'],'drift',round(drift,4),'seconds',round(elapsed,2),flush=True)

if __name__=='__main__':
    run()
