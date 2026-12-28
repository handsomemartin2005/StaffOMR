from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
C=O/'acl_cross_01a2b129'
A=D/'eventnet_dual'
m=load(D/'manifest.json');rows=m['rows']

plan=load(X/'plan.json')
audit={r['id']:r for r in load(O/'acl_groupA_01a2b129/audit.json')}
full=[r for r in load(A/'supplement/manifest.json')['rows'] if r['panel']!='dev30']
print(full[0].keys())
out={}
for d,p in plan.items():
 tst=full if d==OL else [rows[i] for i in m['tests'][d]]
 for k in p['shots'][1:]:
  ids=sum(p['groups'][:k],[])
  r={key:sum(rows[i][key] in {v[key] for v in tst} for i in ids) for key in ['work','page','image_sha256','pixels','reference_sha256'] if key in tst[0]}
  if d in [KO,DO]:
   for key in ['lmx_missing','lmx_extra']:r[key]=sum(audit[i][key] for i in ids)
  print(d,k,r);out[d+str(k)]=r
save(X/'audit_budget.json',out)

