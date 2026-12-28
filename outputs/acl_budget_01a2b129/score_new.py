from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
C=O/'acl_cross_01a2b129'
A=D/'eventnet_dual'
m=load(D/'manifest.json');rows=m['rows']

from score_folds import counts,xml_events,lmx_to_xml,read
plan=load(X/'plan.json')
for d in [DO,KO]:
 for k in plan[d]['shots'][1:]:
  base=X/d/str(k)/'zeus';pred=load(base/'predictions.json')
  assert set(pred)==set(m['tests'][d])
  groups=defaultdict(list);errors=[];pages={}
  for i in pred:groups[rows[i]['page']].append(i)
  for page,ids in groups.items():
   assert len({rows[i]['reference_sha256'] for i in ids})==1
   p=Counter()
   for i in ids:
    try:p+=xml_events(lmx_to_xml(pred[i]))[0]
    except Exception as e:errors.append([i,repr(e)])
   pages[page]=counts(p,read(ROOT/rows[ids[0]]['reference'])[0])
  t=sum(pages.values(),Counter());t['event_f1']=200*t['matches']/(t['predicted']+t['reference'])
  t['capped']=sum(len(s.split())>=700 for s in pred.values())
  assert len(pages)==10 and t['reference']==(656 if d==DO else 4482)
  save(base/'score.json',dict(total=t,errors=errors,pages=pages));print(d,k,t['event_f1'],len(errors),t['capped'])

