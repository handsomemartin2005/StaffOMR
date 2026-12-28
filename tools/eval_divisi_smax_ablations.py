"""Re-evaluate the frozen OLiMPiC readout and module checkpoints with Eq. (3)."""
import os
os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import time
import cv2
import torch
from acl_cohorts import O, OL, D, load, save, sha
from divisi_fixed_candidates import ARMS, weights, network, regular, SEED, rp
from eval_divisi_same_encoder import panels
from eval_divisi_sei_toggle import AttentionOff
from divisi_smax import retrieve_smax
from eventnet_module_mixed5_rests import parent, OUT as MIX
from eventnet_source_rest_fit import folder
from run_divisi_module_recheck import BUILDERS
from eventnet_dual import DualEventNet
from report_divisi_ablations import ZERO, verified, FIELDS

OUT=O/'divisi_smax_ablation'
MODULES=('no_mahs_sr','no_dpgl_sr','sei_off','no_hvsm')
def ckpt(a,k):
    if a in BUILDERS:
        d=MIX/'models'/a if k else parent(a)
        path=d/'selected.pt'
        assert sha(path)==load(d/'result.json')['checkpoint']
        return path
    if a in ('no_hvsm','sei_off'):
        a='dual'
    if k:
        return weights(a)
    return folder(a)/'selected.pt'

def make(a,k,path):
    if k and a in ARMS:
        return network(a,path)
    torch.manual_seed(SEED)
    model=(BUILDERS[a]() if a in BUILDERS else AttentionOff() if a=='sei_off' else
           DualEventNet() if a=='no_hvsm' else regular(a, SEED))
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['threshold']==.25
    model.load_state_dict(state['model'],strict=True)
    return model.cuda().eval()

@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('highest')
    start=time.monotonic()
    data=rp.Data()
    spec=load(ZERO/'protocol.json')
    assert spec['frozen']==data.man['frozen'] and spec['manifest']==sha(D/'manifest.json')
    prev={(r['panel'],int(r['shots']),r['arm']):r for r in verified(ZERO)}
    config=dict(driver=sha(Path(__file__)), smax=sha(Path(__file__).with_name('divisi_smax.py')),
                original=sha(ZERO/'protocol.json'),manifest=spec['manifest'],seed=SEED,threshold=.25,
                views=[4,1],weight='s_max',banks=spec['banks'])
    if (OUT/'protocol.json').exists():
        assert load(OUT/'protocol.json')==config
    else:
        save(OUT/'protocol.json',config)
    done={}
    for p,tab,ids,pools in panels(data):
        for k in (5,0):
            assert pools[k]==spec['banks'][str(k)]
            bank=retrieve_smax(data,pools[k],ids)
            arms=list(ARMS if k else ('dual','grammar'))+list(MODULES)
            for a in arms:
                ck=ckpt(a,k)
                h=sha(ck)
                b='direct' if a in ('dual','sei_off','no_hvsm') else a
                if (p,k,b) in prev:
                    assert h==prev[p,k,b]['checkpoint']
                d=OUT/p/str(k)/a
                target=d/'events.json'
                if a=='dual' or (k==0 and a=='no_hvsm'):
                    arm='direct' if a=='dual' else a
                    target=ZERO/p/str(k)/arm/'events.json'
                    assert sha(target)==prev[p,k,arm]['predictions']
                if not (d/'result.json').exists():
                    if target.parent==d:
                        model=make(a,k,ck)
                        bm=bank if a!='no_hvsm' else {i:(c*0,y*0) for i,(c,y) in bank.items()}
                        pred=rp.with_memory(model,data,ids,bm,k==0)[-1]
                        raw={i:[e for e in v if e[0]>=.25] for i,v in pred.items()}
                        save(target,raw)
                        del model,pred
                    else:
                        raw=load(target)
                    assert set(raw)==set(ids)
                    score,pages=rp.score(data.rows,raw,data.gold,.25)
                    if a=='dual':
                        assert all(int(prev[p,k,b][f])==score[f] for f in FIELDS)
                    save(d/'result.json',dict(panel=p,arm=a,shots=k,checkpoint=h,protocol=sha(OUT/'protocol.json'),
                        file=str(target.relative_to(O)),predictions=sha(target),score=score,pages=pages))
                r=load(d/'result.json')
                assert r['checkpoint']==h and r['protocol']==sha(OUT/'protocol.json') and sha(target)==r['predictions']
                done[f'{p}/{k}/{a}']=sha(d/'result.json')
                print(f"{time.monotonic()-start:.1f}s",p,k,a,round(r['score']['event_f1'],4),flush=True)
    save(OUT/'complete.json',done)
if __name__=='__main__':
    run()
