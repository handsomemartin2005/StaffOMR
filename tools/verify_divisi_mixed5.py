"""Verify saved mixed-five models and resume the official full-panel evaluator only if missing.
Run with the project interpreter. The training driver remains hash-locked.
"""
from pathlib import Path
import subprocess,sys
from report_divisi_ablations import R,BASE,MIX,PANELS,sha,load,verified,rows,collect
code=R/'tools'
frozen=load(MIX/'protocol.json')
assert frozen['driver']==sha(MIX/'driver_snapshot.py')
assert frozen['manifest']==sha(R/'outputs/acl_transfer/manifest.json')
assert frozen['source_rest_labels']==sha(BASE/'source_rests/training/labels.json')
assert frozen['target_rest_labels']==sha(BASE/'rest_repair/support5.json')
training=load(MIX/'trained.json')
assert training['protocol']==sha(MIX/'protocol.json')
assert set(frozen['arms'])==set(training['models'])
for arm,ck in training['models'].items():
    folder=MIX/'models'/arm
    r=load(folder/'result.json')
    assert r['protocol']==training['protocol']
    assert r['checkpoint']==sha(folder/'selected.pt')==ck
    assert r['parent']==frozen['source_checkpoint'][arm]
    assert r['updates']==120 and r['stream']==rows(BASE/'joint_rests/training.csv')[-1]['stream']
evaluator=code/'eval_eventnet_module_fulltest.py'
if not (MIX/'full_test_complete.json').exists():
    subprocess.run([sys.executable,'-u',str(evaluator)],check=True,cwd=R)
proto=load(MIX/'full_test_protocol.json')
assert proto['training']==training['protocol']
assert proto['evaluator']==sha(evaluator) and proto['score_driver']==sha(code/'score_eventnet_budgets.py')
assert proto['panels']==PANELS and proto['pages']==407
tables=verified(MIX,'full_test_')
assert len(tables)==40 and len(rows(MIX/'full_test_pages.csv'))==4070
for a in proto['arms']:
    for setting in proto['settings']:
        records=[r for r in tables if r['arm']==a and r['setting']==setting]
        scores=collect(records)
        assert records[0]['checkpoint']==proto['checkpoints'][a]
        assert scores['full']['reference']==95369
        print(a,setting,round(scores['main']['event_f1'],4),round(scores['full']['event_f1'],4))
