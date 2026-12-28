from pathlib import Path
import sys
X=Path(__file__).resolve().parent
sys.path.insert(0,str(X.parents[1]/'tools'))
from acl_cohorts import *
C=O/'acl_cross_01a2b129'
A=D/'eventnet_dual'
m=load(D/'manifest.json');rows=m['rows']
from check_works import signatures
plan={}
for d in [OL,GS,DO,KO]:
 seed=77142 if d in [OL,GS] else 77141
 test=m['tests'][d];src=m['folds'][d]['train']['480']
 if d in [OL,GS]:groups=m['supports'][d][str(seed)][:50]
 else:
  exclude=set().union(*(signatures(rows[i])[1] for i in test))
  pool=defaultdict(list);bad=set()
  for i,r in rows.items():
   if r['dataset']==d and r['split']=='train':
    pool[r['page']].append(i)
    if signatures(r)[1]&exclude:bad.add(r['page'])
  groups=[sorted(pool[p]) for p in sorted(pool) if p not in bad]
  random.Random(seed+29).shuffle(groups);groups=groups[:50]
  print(d,len(pool),len(bad))
 ids=sum(groups,[]);assert len(ids)==len(set(ids))
 for i in ids+test:validate(rows[i])
 for key in ['page','image_sha256','reference_sha256','pixels']:
  assert not {rows[i][key] for i in ids}&{rows[i][key] for i in test+src},(d,key)
 assert not set(ids)&set(test+src)
 assert len({rows[i]['page'] for i in ids})==len(groups)
 files=ROOT/('.local-tools/olimpic-1.0-synthetic' if d==GS else 'data/shared_training_sources')/'samples.train.txt'
 n=len(set(files.read_text().splitlines()));assert n==(15014 if d==GS else 41598)
 plan[d]=dict(seed=seed,groups=groups,shots=[0]+[k for k in SHOTS if k<=len(groups)],source=n,source_file=str(files.relative_to(ROOT)),sha256=sha(files),overlap=sorted({rows[i]['work'] for i in ids}&{rows[i]['work'] for i in test}))
 print(d,len(groups),[len(sum(groups[:k],[])) for k in plan[d]['shots']],len(plan[d]['overlap']))
save(X/'plan.json',plan)
