"""Re-export LMX from archived direct-weight predictions and verify table scores."""
from collections import Counter
from acl_cohorts import O,ROOT,load,save,sha,DO,KO,validate
from score_eventnet_budgets import fresh,sc,members
from report_divisi_ablations import ZERO,PANELS,FIELDS,add,verified
ROOT_S=O/'divisi_smax_01a2b09b'
OUT=O/'divisi_smax_ablation'
A=O/'divisi_final_audit'

def page_scores(ds,k,pred,threshold):
    refs=load(A/f'{ds}_reference_check.json')
    assert len(refs)==10 and set(sc.M['tests'][ds])==set(pred)
    details={}
    for pg,r in refs.items():
        assert r['valid'] and len(r['systems'])==(6 if ds==KO else 1)
        seq=[]; ev=Counter()
        for i in r['systems']:
            assert sc.R[i]['page']==pg and sha(ROOT/sc.R[i]['reference'])==r['reference']
            es=[e for e in pred[i] if e[0]>=threshold]
            ev.update(sc.token(e[1],e[2]) for e in es)
            seq.extend(sc.seq_from_events(es))
        c=sc.counts(ev,sc.gold(r['systems'][0]))
        c.update(tokens=len(r['tokens']),edit=sc.distance(seq,r['tokens']))
        details[pg]=c
    return add(details.values()),details

def check():
    out={}
    def pair(name,old,new):
        out[name]=dict(previous=old,direct=new)
        print(name,old['edit'],new['edit'],new['tokens'],round(old['ser'],2),round(new['ser'],2),flush=True)
    for ds in (DO,KO):
        for k in (0,5):
            d=load(ROOT_S/f'{ds}{k}.json')
            setup=(O/('acl_budget_01a2b129' if k else 'acl_cross_01a2b129/matched')/ds/str(k)/'dual')
            v,details=page_scores(ds,k,d['predictions'],load(setup/'result.json')['threshold'])
            assert all(d['total'][f]==v[f] for f in FIELDS+['tokens','edit'])
            old=load(A/'page_ser'/ds/f'Divisi{k}.json')
            pair(f'{ds}/{k}',old['total'],v)
            save(OUT/'ser'/f'{ds}{k}.json',details)
    prev=load(A/'archive.json')
    summary=load(ROOT_S/'summary.json')
    orig=verified(ZERO)
    for k in ('0','5'):
        totals=[]
        for p in PANELS:
            r,=[v for v in orig if v['shots']==k and v['panel']==p and v['arm']=='direct']
            path=ZERO/p/k/'direct/events.json'
            assert sha(path)==r['predictions']
            tab={row['id']:row for row in members() if row['panel']==p}
            raw=load(path)
            assert raw.keys()==tab.keys()
            for i,x in tab.items():
                validate(x)
                assert sha((ROOT/x['reference']).with_suffix('.lmx'))==x['lmx_sha256']
                sc.R[i]=x
            details,problems=fresh(raw,.25,tab)
            assert not problems
            save(OUT/'ser'/f'OLiMPiC{k}_{p}.json',details)
            t=add(details.values())
            assert all(int(r[f])==t[f] for f in FIELDS)
            totals.append(t)
        for name,t in [('main',totals[0]),('full',add(totals))]:
            assert all(t[f]==summary[k+('main' if name=='main' else '')][f] for f in FIELDS+['tokens','edit'])
            pair(f'OLiMPiC/{name}/{k}',prev[f'Divisi/{k}'][name],t)
    save(OUT/'ser/verified.json',out)
if __name__=='__main__':
    check()
