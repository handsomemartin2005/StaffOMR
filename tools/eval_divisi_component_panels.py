"""Evaluate single-part swaps under the original-label, target-only protocol."""
from pathlib import Path
import cv2
import torch
import eval_divisi_independent_reads as reads
from acl_cohorts import D,OL,ROOT,load,save,sha
from eventnet_replay_dev import rp, SEED, DEST
from run_component_ablation import ComponentModel
from run_eventnet_dual import stage
from eventnet_dual import DualEventNet
from summarize_eventnet_dual import TEST,write

OUT=DEST/'component_ablation/four_panels'
ARMS=['dual','duration_resnet_sr','duration_convnext_sr','pitch_resnet_sr','local_patch_sr','stem_patch_sr']

@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    data=rp.Data()
    reads.OUT=OUT
    support={0:data.man['folds'][OL]['train']['480'],5:sum(data.man['supports'][OL][str(SEED)][:5],[])}
    checkpoints={}
    for k in support:
        ref=load(stage('dual',k)/'result.json')
        for a in ARMS:
            p=stage(a,k)
            r=load(p/'result.json')
            for key in ['locations','updates','train','sample_stream','validation','batch','seed','lr','threshold']:
                assert ref[key]==r[key],(a,k,key)
            assert r['train']==support[k] and r['locations']==(755 if k else 32924)
            assert r['checkpoint']==sha(p/'selected.pt')
            checkpoints[f'{a}/{k}']=r['checkpoint']
    cfg=dict(evaluator=sha(Path(__file__)),reader=sha(Path(reads.__file__)),models=sha(ROOT/'tools/run_component_ablation.py'),
             frozen=data.man['frozen'],manifest=sha(D/'manifest.json'),seed=SEED,checkpoints=checkpoints,threshold=.25,
             adaptation='120 updates, 24 target tiles only',labels='original',views=[4,1])
    if (OUT/'protocol.json').exists(): assert cfg==load(OUT/'protocol.json')
    else: save(OUT/'protocol.json',cfg)
    lock=sha(OUT/'protocol.json')
    prepared=rp.prepare(data)
    result=[]
    for panel in TEST:
        group=[r for r in rp.members() if r['panel']==panel]
        ids=prepared.get(panel) or rp.cache(data,group)
        assert set(ids)=={r['id'] for r in group}
        for k in support:
            bank=rp.header_memory(data,support[k],ids,False)
            for a in ARMS:
                build=DualEventNet if a=='dual' else lambda:ComponentModel(a)
                r=reads.evaluate(data,panel,ids,k,a,stage(a,k),build,bank,lock)
                result.append(dict(panel=panel,shots=k,arm=a,pages=len(r['pages']),**r['score'],checkpoint=r['checkpoint'],predictions=r['predictions']))
                write(OUT/'scores.csv',result)
        for i in ids:data.cache.pop(i)
    assert len(result)==48
    save(OUT/'complete.json',dict(protocol=lock,scores=sha(OUT/'scores.csv')))
if __name__=='__main__':
    run()
