"""Batch independent tiles without changing crop boundaries, SEI groups or view voting."""
from eval_divisi_smax_ablations import (OUT, O, load, save, sha, Path, make, ckpt, rp, torch,
                                         cv2, time, panels, retrieve_smax, ARMS, MODULES, FIELDS, ZERO)
from acl_ol_memory import Context
from acl_ol_shift_consensus import SHIFT, combine
from staff_query_model import DIM, WIDTH, attrs_to_event
from torch.nn import functional as F
import numpy as np
from collections import defaultdict
from functools import lru_cache

@lru_cache(maxsize=32768)
def token(row,y):
    pitch,duration=attrs_to_event(row,y)
    return pitch,str(duration)

def batches(data,ids,shifted,n):
    assert WIDTH==256
    tiles=[]; headers=[]; coords=[]
    for i in ids:
        for (_,j,im,_),h in data.cache[i]:
            for s in SHIFT if shifted else (0,):
                pad=np.pad(im,((0,0),(32+s,WIDTH)))
                for x in range(0,im.shape[1]+s,192):
                    tiles.append(pad[:,x:x+WIDTH])
                    headers.append(h)
                    coords.append((i,j,s,x-32-s,im.shape[1]))
                    if len(tiles)==n:
                        yield tiles,headers,coords
                        tiles=[];headers=[];coords=[]
    if tiles:
        yield tiles,headers,coords

@torch.inference_mode()
def infer(model,data,ids,bank,shifted,n=128):
    assert not model.staff_context and model.aligned_native and model.pitch_grammar
    assert not model.causal_scan and not model.original_pixels_residual
    views=defaultdict(list)
    ctx=Context(model)
    try:
        for tiles,headers,coords in batches(data,ids,shifted,n):
            x=torch.as_tensor(np.stack(tiles),device='cuda')[:,None].float()/255
            logits,_,grid,native=model(x,torch.stack(headers),return_features=True,native=x)
            conf=logits.sigmoid()
            mask=(conf>=F.max_pool2d(conf[:,None],(1,5),1,(0,2))[:,0])&(conf>.06)
            mask[:,:,:8]=False
            mask[:,:,-8:]=False
            idx=mask.nonzero()
            if not len(idx): continue
            ctx.c,ctx.k=(torch.stack(s)[idx[:,0]] for s in zip(*(bank[i,j] for i,j,*_ in coords)))
            out,_=model.event_attributes(grid,idx,native)
            attr=torch.stack([out[key].argmax(-1) for key in DIM],1)
            joint=out['pitch'].flatten(1).argmax(-1)
            attr[:,4],attr[:,5]=joint%5,joint//5
            scores=conf[tuple(idx.T)].tolist()
            for (t,r,c),a,v in zip(idx.tolist(),attr.tolist(),scores,strict=True):
                i,j,s,offset,w=coords[t]
                xx=offset+4*c
                if 0<=xx<w:
                    pitch,duration=token(tuple(a),r*4)
                    views[i,j,s].append([v,pitch,duration,int(j),xx,r*4,a])
    finally:
        model.pitch_distribution=ctx.original
    raw={i:[] for i in ids}
    for i in ids:
        for (_,j,_,_),_ in data.cache[i]:
            raw[i].extend(combine([views[i,j,s] for s in SHIFT]) if shifted else views[i,j,0])
    return raw

@torch.inference_mode()
def run():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('highest')
    start=time.monotonic()
    data=rp.Data()
    cfg=load(OUT/'protocol.json')
    assert cfg['smax']==sha(Path(__file__).with_name('divisi_smax.py'))
    assert cfg['frozen'] == data.man['frozen'] if 'frozen' in cfg else load(ZERO/'protocol.json')['frozen']==data.man['frozen']
    done={}
    for p,tab,ids,pools in panels(data):
        for k in (5,0):
            assert cfg['banks'][str(k)]==pools[k]
            bank=retrieve_smax(data,pools[k],ids)
            for a in (list(ARMS if k else ('dual','grammar'))+list(MODULES)):
                d=OUT/p/str(k)/a
                ck=ckpt(a,k)
                h=sha(ck)
                if (d/'result.json').exists():
                    record=load(d/'result.json')
                    assert record['checkpoint']==h and record['predictions']==sha(O/record['file'])
                    done[f'{p}/{k}/{a}']=sha(d/'result.json')
                    if p!='main' or a not in ('dual','grammar','no_mahs_sr','sei_off'):continue
                elif a=='dual' or (a=='no_hvsm' and not k):
                    f=ZERO/p/str(k)/('direct' if a=='dual' else a)/'result.json'
                    rr=load(f)
                    assert rr['checkpoint']==h and rr['predictions']==sha(f.with_name('events.json'))
                    save(d/'result.json',dict(rr,arm=a,protocol=sha(OUT/'protocol.json'),
                         file=str(f.with_name('events.json').relative_to(O))))
                    done[f'{p}/{k}/{a}']=sha(d/'result.json')
                    continue
                model=make(a,k,ck)
                bm=bank if a!='no_hvsm' else {i:(c*0,y*0) for i,(c,y) in bank.items()}
                raw=infer(model,data,ids,bm,k==0)
                raw={i:[e for e in v if e[0]>=.25] for i,v in raw.items()}
                score,by_page=rp.score(data.rows,raw,data.gold,.25)
                if (d/'result.json').exists():
                    old=load(d/'result.json')
                    assert old['score']==score and old['pages']==by_page, (p,k,a,old['score'],score)
                    print('Validated original',p,k,a,flush=True)
                else:
                    target=d/'events.json'
                    save(target,raw)
                    save(d/'result.json',dict(panel=p,arm=a,shots=k,checkpoint=h,protocol=sha(OUT/'protocol.json'),
                         batch_driver=sha(Path(__file__)),file=str(target.relative_to(O)),
                         predictions=sha(target),score=score,pages=by_page))
                done[f'{p}/{k}/{a}']=sha(d/'result.json')
                print(f"{time.monotonic()-start:.1f}s",p,k,a,round(score['event_f1'],4),flush=True)
                del model,raw
    save(OUT/'batch_complete.json',done)
if __name__=='__main__':
    run()
