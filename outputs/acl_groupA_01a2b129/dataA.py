from pathlib import Path
import json,random,hashlib
D=Path(__file__).resolve().parent
R=D.parents[1]
def load(p):return json.loads(p.read_bytes())
def save(p,x):p.write_text(json.dumps(x,indent=1),encoding="utf8")
if __name__=='__main__':
 m=load(D.parent/'acl_transfer/manifest.json')
 ids=m['folds']['OLiMPiC']['train']['480']
 target=sum(m['supports']['OLiMPiC']['77142'][:5],[])
 assert target==[r['id'] for r in load(D/'support.json')]
 rows=[m['rows'][i] for i in ids+target]
 print(rows[0])
 assert len(set(ids+target))==494
 for r in rows:
  for k in ('image','reference'):assert hashlib.sha256((R/r[k]).read_bytes()).hexdigest()==r[k+'_sha256']
 assert not {r['image_sha256'] for r in rows}&{r['image_sha256'] for r in load(D/'full.json')}
 save(D/'train.json',rows)
 rng=random.Random(77142)
 def stream(pool,n):return sum([rng.sample(pool,len(pool)) for _ in range(n//len(pool)+1)],[])[:n]
 a=stream(ids,4800);b=stream(ids,360);c=stream(target,120)
 save(D/'batches.json',[a[j:j+4] for j in range(0,4800,4)]+[[v]+b[j*3:j*3+3] for j,v in enumerate(c)])

