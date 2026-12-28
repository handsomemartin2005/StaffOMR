from pathlib import Path
import csv
from collections import defaultdict
d=Path(__file__).resolve().parent
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
scores=read(d/'scores.csv')
pages=read(d/'pages.csv')
groups=defaultdict(dict)
for r in pages:
    k=(int(r['shots']),r['weight'],float(r['alpha']),'main' if r['panel']=='main' else 'dev375')
    assert r['page'] not in groups[k]
    groups[k][r['page']]=r
old=read(d.parent/'divisi_lambda_side_01a2b09b/scores.csv')
for ref in old:
    if int(ref['shots']) not in {k[0] for k in groups}:continue
    z=next(r for r in scores if all(r[f]==ref[f] for f in ('shots','panel','weight')))
    for f in ('matches','reference','predicted','pitch_matches','duration_matches'):assert z[f]==ref[f],(f,z,ref)
rows=[]
for (s,w,a,p),pg in groups.items():
    base=groups[s,'current',.5 if s==50 else 0,p]
    assert pg.keys()==base.keys() and len(pg)==(10 if p=='main' else 375)
    assert all(pg[i]['predicted']==base[i]['predicted'] and pg[i]['reference']==base[i]['reference'] for i in pg)
    diff=[int(pg[i]['matches'])-int(base[i]['matches']) for i in pg]
    m,n,g=[sum(int(x[f]) for x in pg.values()) for f in ('matches','predicted','reference')]
    score=200*m/(n+g)
    if p=='dev375':
        prior=next(z for z in read(d/f'dev375_{s}.csv') if z['weight']==w and float(z['alpha'])==a)
        assert abs(score-float(prior['event_f1']))<1e-9
    rows.append(dict(shots=s,panel=p,weight=w,alpha=a,matches=m,predicted=n,reference=g,event_f1=score,delta=200*sum(diff)/(n+g),win=sum(x>0 for x in diff),loss=sum(x<0 for x in diff),tie=diff.count(0)))
for s in sorted({r['shots'] for r in rows}):
    for p in ['dev375','main']:
        group=[z for z in rows if z['shots']==s and z['panel']==p]
        print(s,p, ' '.join(f"{z['weight']}/{z['alpha']}={z['event_f1']:.3f}" for z in group))
        if p=='dev375':pick=max(group,key=lambda r:r['event_f1'])
        print('dev choice',next(z for z in group if z['weight']==pick['weight'] and z['alpha']==pick['alpha']))
assert len(rows)==50 and len(pages)==9625 and len(scores)==100
with (d/'comparison.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
