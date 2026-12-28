from pathlib import Path
import sys,csv,json
from collections import Counter,defaultdict
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'tools'))
from score_eventnet_budgets import fresh,sc,members
from acl_cohorts import sha,load,validate
base=root/'outputs/acl_transfer/eventnet_dual'
ind=base/'module_ablation/independent_reads'
def rows(f):
    return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def met(c):
    return dict(c,f1=200*c['matches']/(c['reference']+c['predicted']),ser=100*c['edit']/c['tokens'])
assert sha(ind/'scores.csv')==load(ind/'complete.json')['scores']
summary={}
for k in ('0','5'):
    works=defaultdict(Counter)
    for r in rows(ind/'scores.csv'):
        if r['shots']!=k or r['arm']!='direct':continue
        p=r['panel']
        path=ind/p/k/'direct/events.json'
        assert sha(path)==r['predictions']
        raw=load(path)
        tab={i['id']:i for i in members() if i['panel']==p}
        assert tab.keys()==raw.keys()
        for i,t in tab.items():
            validate(t)
            sc.R[i]=t
        by,issues=fresh(raw,.25,tab)
        assert not issues
        c=sum(by.values(),Counter())
        assert all(c[f]==int(r[f]) for f in ('matches','reference','predicted','pitch_matches','duration_matches'))
        print(k,p,met(c))
        if p=='main':summary[k+'main']=met(c)
        for i,v in by.items():works[tab[i]['work']].update(v)
    zeus={r['work']:r for r in rows(base/'supplement/scored/works.csv') if r['arm']=='zeus' and r['panel']=='test' and r['shots']==k}
    assert len(works)==100 and works.keys()==zeus.keys()
    c=met(sum(works.values(),Counter()))
    assert c['tokens']==405104 and c['reference']==95369
    z=next(r for r in rows(base/'full_test.csv') if r['arm']=='zeus' and r['shots']==k)
    c.update(wins=sum(met(v)['f1']>float(zeus[i]['event_f1']) for i,v in works.items()),rel=100*(c['f1']/float(z['event_f1'])-1))
    print(k,c)
    zz=defaultdict(Counter)
    for pg,x in load(root/f"outputs/acl_groupA_01a2b129/Zeus{'5' if k=='5' else ''}_full.json")['pages'].items():
        zz[pg.split('/')[1]].update(x)
    assert zz.keys()==works.keys()
    c['matched_wins']=sum(met(v)['f1']>200*zz[i]['matches']/(zz[i]['predicted']+zz[i]['reference']) for i,v in works.items())
    summary[k]=c
    (out/'summary.json').write_text(json.dumps(summary,indent=2))

