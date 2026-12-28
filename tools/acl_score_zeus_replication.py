"""Check the extended OLiMPiC panel using the original event and sequence scoring code."""
import csv
from collections import Counter,defaultdict
import numpy as np
import acl_rescore as sc
from acl_cohorts import D, ROOT, OL, SEEDS, load, sha, validate, save
OUT=D/'zeus_replication'

def score(pred, threshold):
    # dev=True returns one record per system. Reaggregate all systems per page below.
    raw=sc.rescore(pred,OL,threshold=threshold,cap=700,dev=True)
    assert not raw['failures']
    by_page=defaultdict(Counter)
    for i,c in raw['pages'].items():
        p=by_page[sc.R[i]['page']]
        p.update({k:v for k,v in c.items() if k not in ('event_f1','pitch_f1','duration_f1','ser')})
        seq=pred[i].split() if threshold is None else sc.seq_from_events([e for e in pred[i] if e[0]>=threshold])
        truth=sc.truth_seq(i)
        p['edit']+=sc.distance(seq,truth)
        p['tokens']+=len(truth)
    total=sc.flatten(sum(by_page.values(),Counter()))
    assert len(by_page)==50 and total['reference']==12976 and total['inputs']==191
    return dict(total=total,pages={key:sc.flatten(value) for key,value in by_page.items()})

def main():
    panel=load(D/'replication/manifest.json')
    protocol=load(OUT/'protocol.json')
    assert protocol['panel']==sha(D/'replication/manifest.json') and panel['main']==sha(D/'manifest.json')
    ids=set()
    for r in panel['rows']:
        validate(r)
        assert sha((ROOT/r['reference']).with_suffix('.lmx'))==r['lmx_sha256']
        sc.R[r['id']]=r
        ids.add(r['id'])
    assert len(ids)==191 and len({r['work'] for r in panel['rows']})==50
    groups=defaultdict(list)
    totals=[]
    def add(group,key,path,thr=None,expect=None):
        if not path.exists():return
        dest=OUT/'scores'/(key+'.json')
        h=sha(path)+str(thr)+sha(ROOT/'tools/acl_score_zeus_replication.py')+sha(ROOT/'tools/acl_rescore.py')+protocol['panel']
        record=load(dest) if dest.exists() else {}
        if record.get('hash')!=h:
            pred=load(path)
            assert set(pred)==ids
            record=score(pred,thr)
            record['hash']=h
            save(dest,record)
        for k in ('reference','matches','predicted'):
            if expect:assert record['total'][k]==expect[k]
        totals.append(dict(group=group,key=key,**record['total']))
        groups[group].append(record)
    for key in protocol['readouts']:
        group='public' if key=='zero' else ('adapt' if key.startswith('source') else 'shot')+key.split('_')[-1]
        add('Zeus_'+group,key,OUT/(key+'.json'))
    for n,k in [(240,0),(480,0),(480,5),(480,20),(480,50)]:
        for arm in ['grammar','dense','local']:
            group=f'{arm}_{n}_{k}'
            for seed in SEEDS:
                folder=D/'replication'/OL/f'{seed}_{n}'/arm/('source' if not k else 'shot'+str(k))
                meta=load(folder/'result.json')
                add(group,group+'_'+str(seed),folder/'predictions.json',meta['threshold'],meta['total'])
    assert len(totals)==61,len(totals)
    sc.table(OUT/'results.csv',totals)
    rng=np.random.default_rng(203152)
    draw=rng.integers(50,size=(10000,50))
    stats={}
    for group,records in groups.items():
        keys=sorted(records[0]['pages'])
        assert all(sorted(r['pages'])==keys for r in records)
        a=np.array([[[r['pages'][p][k] for k in ['matches','predicted','reference']] for p in keys] for r in records])
        if stats:assert (a[:,:,2]==ref).all()
        ref=a[0,:,2]
        def f(x):return 200*x[...,0]/(x[...,1]+x[...,2])
        means=f(a.sum(axis=1))
        boots=f(a[:,draw,:].sum(axis=2)).mean(axis=0)
        stats[group]=(means,boots)
        print(group,means.round(2),round(means.mean(),2),round(np.mean([r['total']['ser'] for r in records]),2),flush=True)
    rows=[]
    for n,k in [(240,0),(480,0),(480,5),(480,20),(480,50)]:
        g=f'grammar_{n}_{k}'
        for other in [f'local_{n}_{k}',f'dense_{n}_{k}']+(['Zeus_public',f'Zeus_adapt{n}'] if not k else [f'Zeus_shot{k}']):
            x,b=stats[g]
            y,c=stats[other]
            lo,hi=np.percentile(b-c,[2.5,97.5])
            rows.append(dict(ours=g,comparison=other,our_f1=x.mean(),other_f1=y.mean(),delta=x.mean()-y.mean(),lo=lo,hi=hi))
            print(g,other,np.round([x.mean()-y.mean(),lo,hi],2))
    sc.table(OUT/'contrasts.csv',rows)

if __name__=='__main__':main()
