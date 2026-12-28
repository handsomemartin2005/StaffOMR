"""Paired page bootstrap and independent event/sequence scoring for shifted views."""
import csv
import numpy as np
import acl_rescore as sc
from acl_score_zeus_replication import score
from acl_cohorts import ROOT,D,OL,SEEDS,load,save,sha,validate
from acl_ol_shift_consensus import RESULT,OUT


def audit():
    proto=load(RESULT/'protocol.json')
    assert proto['script']==sha(ROOT/'tools/acl_ol_shift_consensus.py')
    assert sc.M['frozen']==sha(ROOT/'outputs/ten_per_dataset/manifest.json')
    ids={'main':sc.M['tests'][OL],'extra':[]}
    for r in load(D/'replication/manifest.json')['rows']:
        sc.R[r['id']]=r
        ids['extra'].append(r['id'])
        assert sha((ROOT/r['reference']).with_suffix('.lmx'))==r['lmx_sha256']
    for i in ids['main']+ids['extra']:
        validate(sc.R[i])
    pages=[]
    totals=[]
    comparisons=[]
    for panel,items in ids.items():
        keys=sorted({sc.R[i]['page'] for i in items})
        n=len(keys)
        assert n==(10 if panel=='main' else 50)
        assert len(items)==(34 if panel=='main' else 191)
        draws=np.random.default_rng(203152).integers(n,size=(10000,n))
        def stats(c):
            def f(z):return 200*z[...,0]/(z[...,1]+z[...,2])
            return f(c.sum(1)),f(c[:,draws].sum(2)).mean(0),f(c).mean(0)
        def compare(a,b,paired,ref):
            x,u,w=a
            y,v,t=b
            lo,hi=np.percentile(u-v,[2.5,97.5])
            row=dict(panel=panel,mode=paired,control=ref,f1=x.mean(),baseline=y.mean(),delta=(x-y).mean(),lo=lo,hi=hi,wins=int((w>t).sum()),ties=int((w==t).sum()),losses=int((w<t).sum()))
            comparisons.append(row)
            print(row,flush=True)
        cols=['matches','predicted','reference']
        with (OUT/'pages.csv').open(encoding='utf-8-sig') as stream:
            zeus={(int(r['seed']),r['page']):r for r in csv.DictReader(stream) if r['panel']==panel and r['name']=='Zeus720'}
        assert len(zeus)==n*3
        z=stats(np.array([[[int(zeus[s,p][k]) for k in cols] for p in keys] for s in SEEDS]))
        for arm in proto['arms']:
            stat={}
            for mode,suffix in [('single','_single'),('shift','')]:
                samples=[]
                for seed in SEEDS:
                    root=RESULT/str(seed)/arm
                    record=load(root/(panel+'_scores.json'))
                    file=root/(panel+suffix+'.json')
                    assert record['protocol']==sha(RESULT/'protocol.json')
                    assert record['single_hash' if suffix else 'hash']==sha(file)
                    pred=load(file)
                    assert set(pred)==set(items)
                    t=record['threshold']
                    rec=sc.rescore(pred,OL,threshold=t) if panel=='main' else score(pred,t)
                    assert not rec['total']['failed'] and not rec['total']['conversion_failed']
                    assert all(rec['pages'][p][k]==record['baseline_pages' if suffix else 'pages'][p][k] for p in keys for k in cols+['pitch_matches','duration_matches'])
                    info=dict(panel=panel,arm=arm,mode=mode,seed=seed)
                    totals.append({**info,**rec['total'],'single_drift':record['drift'],'sha256':sha(file)})
                    pages.extend({**info,'page':p,**rec['pages'][p]} for p in keys)
                    samples.append([[rec['pages'][p][k] for k in cols] for p in keys])
                stat[mode]=stats(np.array(samples))
                print(panel,arm,mode,'f1 pitch dur ser pred matches',np.mean([[r[k] for k in ['event_f1','pitch_f1','duration_f1','ser','predicted','matches']] for r in totals[-3:]],axis=0))
            compare(stat['shift'],stat['single'],arm,'single')
            compare(stat['shift'],z,arm,'Zeus720')
    assert len(totals)==24 and len(pages)==720
    sc.table(RESULT/'pages.csv',pages)
    sc.table(RESULT/'results.csv',totals)
    sc.table(RESULT/'paired.csv',comparisons)
    info=dict(trials=len(totals),pages=len(pages),empty=sum(r['empty'] for r in totals),failures=sum(r['conversion_failed']+r['failed'] for r in totals),max_abs_drift=max(abs(r['single_drift']) for r in totals),audit=sha(ROOT/'tools/acl_ol_shift_audit.py'))
    print(info)
    save(RESULT/'audit.json',info)

if __name__=='__main__':
    audit()
