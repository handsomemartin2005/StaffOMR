from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
from score_folds import counts,xml_events,lmx_to_xml,read,kern_events,krn,token
import csv
m=load(D/'manifest.json')
panels=load(X/'panels.json')
review=defaultdict(Counter)
for a in csv.DictReader((O/'staff_query_ten/selective_base/reference_consistency_audit.csv').open(encoding='utf-8-sig')):
 if a['dataset']==MU:review[a['page']][token(a['reviewed'],a['duration'])]+=1
panels[GS]=[m['rows'][i] for i in m['tests'][GS]]
for d,rows in panels.items():
 for k in ([0,5] if d==GS else [0]):
  if d==GS:
   base=D/'zeus'/GS/('77142_5' if k else 'zero')
   if k:assert load(base/'result.json')['support']==sum(m['supports'][GS]['77142'][:5],[])
   outputs={i:[s] for i,s in load(base/'predictions.json').items()};cap=700
  else:
   if not (X/(d+'.json')).exists():continue
   a=load(X/(d+'.json'));outputs=a['outputs'];cap=a['cap']
  assert set(outputs)=={r['id'] for r in rows}
  pages=defaultdict(Counter);groups=defaultdict(list)
  for r in rows:groups[r['page'] if d==KO else r['id']].append(r)
  errors=[]
  for group in groups.values():
   r=group[0];ref=ROOT/r['reference'];assert len({z['reference_sha256'] for z in group})==1
   if d==MU:g=review[r['id']]
   elif r.get('format')=='ekern':g=kern_events(krn(ref.read_text(encoding='utf-8-sig')))[0]
   else:g=read(ref)[0]
   p=Counter();aux=Counter()
   for z in group:
    validate(z)
    for s in outputs[z['id']]:
     aux['inputs']+=1;aux['capped']+=int(len(s.split())>=cap)
     try:b=xml_events(lmx_to_xml(s))[0]
     except Exception as e:errors.append([z['id'],repr(e)]);b=Counter()
     aux['empty']+=int(not b);p+=b
   pages[r['page']].update(counts(p,g));pages[r['page']].update(aux)
  a=sum(pages.values(),Counter());a['event_f1']=200*a['matches']/(a['reference']+a['predicted'])
  assert len(pages)==10
  print(d,k,a,len(errors))
  save(X/'scores'/(d+str(k)+'.json'),dict(total=a,errors=errors,pages=pages))
