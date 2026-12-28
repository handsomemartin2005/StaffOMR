"""Evaluate independent reads, with a new Context for every panel and setting."""
from pathlib import Path
import importlib.util
import cv2
import torch
from acl_cohorts import D, O, OL, ROOT, load, save, sha
from eventnet_dual_panels import SPEC
from eventnet_dual import DualEventNet
from eventnet_module_mixed5_rests import parent, ARMS, OUT as MIX
from eventnet_replay_dev import rp, SEED, DEST
from eventnet_source_rest_fit import folder
from summarize_eventnet_dual import TEST, rows, write, EVENT, total

WEIGHTS = O / 'divisi_lambda_side_01a2b09b/run.py'
spec=importlib.util.spec_from_file_location('weight_choices',WEIGHTS)
weights=importlib.util.module_from_spec(spec)
spec.loader.exec_module(weights)
OUT=DEST/'module_ablation/independent_reads'
FULL={0:folder('dual'),5:DEST/'joint_rests/models/mixed5/dual'}
MODULES={a:parent(a) for a in ARMS}
ARCHIVE={0:DEST/'source_rests/evaluation',5:DEST/'joint_rests'}

def evaluate(data, panel, ids, shots, arm, directory, build, bank, lock):
    dest=OUT/panel/str(shots)/arm
    checkpoint=directory/'selected.pt'
    meta=dict(protocol=lock,checkpoint=sha(checkpoint),panel=panel,shots=shots,arm=arm)
    path=dest/'events.json'
    marker=dest/'result.json'
    if not marker.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        torch.manual_seed(SEED)
        net=build().cuda().eval()
        net.load_state_dict(state['model'])
        assert state['threshold']==.25
        pred=rp.with_memory(net,data,ids,bank,shots==0)[-1]
        raw={i:[e for e in ev if e[0]>=.25] for i,ev in pred.items()}
        assert set(raw)==set(ids)
        score,pages=rp.score(data.rows,raw,data.gold,.25)
        save(path,raw)
        save(marker,dict(**meta,predictions=sha(path),score=score,pages=pages))
    result=load(marker)
    assert all(result[k]==v for k,v in meta.items()) and sha(path)==result['predictions']
    assert len(result['pages'])==len({data.rows[i]['page'] for i in ids})
    print(panel,shots,arm,round(result['score']['event_f1'],5),flush=True)
    return result

@torch.inference_mode()
def run():
    from run_divisi_module_recheck import BUILDERS
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    data=rp.Data()
    support={0:data.man['folds'][OL]['train']['480'],5:sum(data.man['supports'][OL][str(SEED)][:5],[])}
    assert len(support[5])==14 and len(support[0])==480
    paths=[Path(__file__),WEIGHTS,ROOT/'tools/run_divisi_module_recheck.py',ROOT/'tools/evaluate_eventnet_dual.py',ROOT/'tools/staff_query_model.py',ROOT/'tools/acl_ol_memory.py',ROOT/'tools/acl_ol_shift_consensus.py']
    cfg=dict(code={p.name:sha(p) for p in paths},frozen=data.man['frozen'],manifest=sha(D/'manifest.json'),panels=sha(SPEC),
             seed=SEED,banks=support,threshold=.25,views=[4,1],mixed=sha(MIX/'protocol.json'))
    if (OUT/'protocol.json').exists(): assert cfg==load(OUT/'protocol.json')
    else: save(OUT/'protocol.json',cfg)
    lock=sha(OUT/'protocol.json')
    for a,path in MODULES.items():
        meta=load(path/'result.json')
        assert meta['train']==support[0] and meta['locations']==33834 and meta['updates']==1200
        assert meta['checkpoint']==sha(path/'selected.pt')==load(MIX/'protocol.json')['source_checkpoint'][a]
        assert meta['sample_stream']==load(FULL[0]/'result.json')['sample_stream']
    prepared=rp.prepare(data)
    result=[]
    for panel in TEST:
        group=[r for r in rp.members() if r['panel']==panel]
        ids=prepared.get(panel) or rp.cache(data,group)
        assert set(ids)=={r['id'] for r in group}
        for k in (0,5):
            banks=weights.variants(data,support[k],ids)
            orig=rp.header_memory(data,support[k],ids,False)
            assert all(torch.equal(x,y) for key in orig for x,y in zip(orig[key],banks['current'][key]))
            if k==0:
                banks['no_hvsm']={key:(x*0,y*0) for key,(x,y) in orig.items()}
            for a,b in banks.items():
                r=evaluate(data,panel,ids,k,a,FULL[k],DualEventNet,b,lock)
                if a=='current':
                    expected,=[t for t in rows(ARCHIVE[k]/'scores.csv') if t['arm']=='dual' and t['panel']==panel and t['setting']==('vsm' if k else 'vsm4')]
                    assert expected['checkpoint']==r['checkpoint']
                    print('archive count deltas',[(f,r['score'][f]-int(expected[f])) for f in EVENT],flush=True)
                result.append(r)
            if k==0:
                for a,path in MODULES.items():
                    result.append(evaluate(data,panel,ids,k,a,path,BUILDERS[a],orig,lock))
        write(OUT/'scores.csv',[dict(panel=r['panel'],shots=r['shots'],arm=r['arm'],pages=len(r['pages']),**r['score'],checkpoint=r['checkpoint'],predictions=r['predictions']) for r in result])
        for i in ids: data.cache.pop(i)
    assert len(result)==48
    save(OUT/'complete.json',dict(protocol=lock,scores=sha(OUT/'scores.csv')))
if __name__=='__main__':
    run()
