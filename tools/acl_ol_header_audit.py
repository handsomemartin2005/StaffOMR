"""Recompute the header comparison on the fixed pages and supplemental panel."""
from pathlib import Path
from collections import defaultdict
import csv
import numpy as np
import acl_rescore as sc
from acl_score_zeus_replication import score
from acl_cohorts import D,ROOT,OL,SEEDS,load,save,sha,validate
OUT=D/'ol_adapt_v2'
P=OUT/'header_fusion'

def main():
    cfg=load(P/'protocol.json')
    for key,name in [('script','acl_ol_header_fusion'),('memory','acl_ol_memory'),('model','staff_full_header')]:
        assert cfg[key]==sha(ROOT/f'tools/{name}.py')
    assert cfg['main']==sha(D/'manifest.json') and cfg['extra']==sha(D/'replication/manifest.json')
    sc.check_data()
    ids={'main':sc.M['tests'][OL],'extra':[]}
    for r in load(D/'replication/manifest.json')['rows']:
        validate(r)
        assert sha((ROOT/r['reference']).with_suffix('.lmx'))==r['lmx_sha256']
        sc.R[r['id']]=r
        ids['extra'].append(r['id'])
    assert len({sc.R[i]['work'] for i in ids['extra']})==50
    previous={(int(r['seed']),r['panel'],r['name']):r for r in csv.DictReader((OUT/'metrics.csv').open(encoding='utf-8-sig'))}
    groups=defaultdict(list)
    totals=[]
    pages=[]
    for seed in SEEDS:
        folder=P/str(seed)
        train=load(folder/'training.json')
        for a in ['bigru','cnn']:assert sha(folder/(a+'.pt'))==train[a]['hash']
        support=sum(sc.M['supports'][OL][str(seed)][:50],[])
        assert train['support']==support and all(i in support for i,j in train['used'])
        assert not {sc.R[i]['work'] for i in support}&{sc.R[i]['work'] for i in ids['main']+ids['extra']}
        source=OUT/'720_50_480/grammar'/OL/str(seed)/'grammar/shot50'
        assert train['checkpoint']==sha(source/'selected.pt') and train['threshold']==load(source/'result.json')['threshold']
        print(seed,len(support),len(train['used']),flush=True)
        for panel,test in ids.items():
            for arm in ['vsm','base',*cfg['arms']]:
                if arm in ['base','vsm']:
                    prev=previous[seed,panel,'memory720' if arm=='vsm' else 'grammar720']
                    path=D/prev['file']
                    assert sha(path)==prev['sha256']
                else:
                    path=folder/arm/(panel+'.json')
                    expected=load(folder/arm/'result.json')[panel]
                    assert sha(path)==expected['hash']
                pred=load(path)
                assert set(pred)==set(test)
                if arm=='vsm':ref=pred
                for i,ev in pred.items():
                    assert len(ev)==len(ref[i])
                    for a,b in zip(ev,ref[i]):
                        assert a[0]==b[0] and a[2:6]==b[2:6] and a[6][:4]==b[6][:4] and a[6][6:]==b[6][6:]
                t=train['threshold']
                rec=sc.rescore(pred,OL,threshold=t) if panel=='main' else score(pred,t)
                row=rec['total']
                assert not row['failed'] and not row['conversion_failed']
                if arm in ['base','vsm']:assert abs(row['event_f1']-float(prev['event_f1']))<1e-8
                else:
                    assert all(rec['pages'][pg][k]==v[k] for pg,v in expected['pages'].items() for k in ('matches','predicted','reference','pitch_matches','duration_matches'))
                groups[panel,arm].append(rec)
                info=dict(panel=panel,arm=arm,seed=seed)
                totals.append({**info,**row,'hash':sha(path)})
                pages.extend({**info,'page':pg,**v} for pg,v in rec['pages'].items())
    assert len(totals)==48 and len(pages)==1440
    sc.table(P/'results.csv',totals)
    sc.table(P/'pages.csv',pages)
    summary=[]
    pairs=[]
    for panel in ids:
        keys=sorted(groups[panel,'vsm'][0]['pages'])
        size=len(keys)
        assert size==(10 if panel=='main' else 50)
        draws=np.random.default_rng(203152).integers(size,size=(10000,size))
        stats={}
        for arm in ['base','vsm',*cfg['arms']]:
            records=groups[panel,arm]
            a=np.array([[[r['pages'][p][k] for k in ('matches','predicted','reference')] for p in keys] for r in records])
            def f(x):return 200*x[...,0]/(x[...,1]+x[...,2])
            stats[arm]=(f(a.sum(1)),f(a[:,draws,:].sum(2)).mean(0),f(a).mean(0))
            s=dict(panel=panel,arm=arm)
            for k in ['event_f1','pitch_f1','duration_f1','ser']:
                vals=[r['total'][k] for r in records]
                s[k]=np.mean(vals);s[k+'_sd']=np.std(vals,ddof=1)
            summary.append(s)
            print(panel,arm,np.round([s[k] for k in ['event_f1','pitch_f1','duration_f1','ser']],3))
        for arm,control in [(a,'vsm') for a in cfg['arms']]+[('sum','vsm2'),('sum','cnn_sum'),('mean','cnn_mean'),('sum','reader')]:
            x,b,p=stats[arm];y,c,q=stats[control]
            lo,hi=np.percentile(b-c,[2.5,97.5])
            pairs.append(dict(panel=panel,arm=arm,control=control,delta=(x-y).mean(),lo=lo,hi=hi,wins=int((p>q).sum()),ties=int((p==q).sum()),losses=int((p<q).sum()),**{str(s):v for s,v in zip(SEEDS,x-y)}))
            print(panel,arm,control,np.round([(x-y).mean(),lo,hi],3),pairs[-1]['wins'],pairs[-1]['ties'])
    sc.table(P/'summary.csv',summary)
    sc.table(P/'paired.csv',pairs)
    save(P/'audit.json',dict(trials=len(totals),pages=len(pages),empty=sum(r['empty'] for r in totals),failures=sum(r['failed']+r['conversion_failed'] for r in totals),protocol=sha(P/'protocol.json'),script=sha(Path(__file__))))
if __name__=='__main__':main()
