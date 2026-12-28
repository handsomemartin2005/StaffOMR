from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
import json,sys,csv,hashlib,re
D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path.insert(0,str(D.parent/'five_domain_transfer'))
from score_folds import xml_events,lmx_to_xml,read,counts,krn,kern_events,token
def load(p):return json.loads(p.read_bytes())
dur={k:2**i if i>=0 else F(1,2**-i) for i,k in enumerate(['512th','256th','hundred_twenty_eighth','sixty_fourth','thirty_second','sixteenth','eighth','quarter','half','whole','breve','long'],-7)}
keys='Cb Gb Db Ab Eb Bb F C G D A E B F# C#'.split()
def decode(staff):
 C=Counter();K={};A={}
 for t,p,l in staff['tokens']:
  if t=='[EOS]':break
  if t=='barline':A.clear()
  elif t.startswith('keySignature-'):
   n=keys.index(t[13:-1])-7
   K={x:1 if n>0 else -1 for x in ('FCGDAEB' if n>0 else 'BEADGCF')[:abs(n)]}; A.clear()
  elif t.startswith(('note-','rest-')):
   v=t[5:];d=dur[v.rstrip('.')]*(F(3,2) if v.endswith('.') else 1)
   if t.startswith('rest-'):C['R',d]+=1
   elif p.startswith('note-'):
    if l not in ('nonote','lift_null'):A[p]=l.count('#')-l.count('b')
    C[token(p[5]+str(A.get(p,K.get(p[5],0)))+'@'+p[6:],d)]+=1
   else:C['unknown',d]+=1
  elif t.startswith('multirest-'):C['R',-1]+=int(t.split('-')[1])
 return C
def score(rows,arm):
 results=[];total=Counter();pages=defaultdict(Counter)
 for r in rows:
  p=D/'raw'/arm/r['id']
  if not p.with_suffix('.json').exists():continue
  raw=load(p.with_suffix('.json'));ref=R/r['reference']
  assert hashlib.sha256(ref.read_bytes()).hexdigest()==r['reference_sha256']
  g=read(ref)[0]
  error=None
  if arm.startswith('Zeus'):
   cap=int(raw['truncated']);num=1
   try:pred=xml_events(lmx_to_xml(raw['text']))[0]
   except Exception as exc:pred=Counter();error=repr(exc)
  elif arm.startswith('SMT'):
   assert raw['status']=='ok'
   pred=kern_events(krn(p.with_suffix('.txt').read_text(encoding='utf8')))[0]
   cap=int(raw['truncated']);num=1
  else:
   pred=sum((decode(st) for st in raw),Counter());cap=sum(st['truncated'] for st in raw);num=len(raw)
  c=counts(pred,g);c.update(dict(errors=int(error is not None),capped=cap,units=num,empty=int(not pred),systems=1));total+=c;pages[r['page']]+=c
  results.append(dict(error=error,id=r['id'],page=r['page'],**c))
 if len(results)!=len(rows):return
 for c in [total,*pages.values()]:
  for k in ['matches','pitch_matches','duration_matches']:c[k+'_F1']=200*c[k]/(c['reference']+c['predicted'])
 label=arm+('_full' if len(rows)>34 else '_fixed')
 print(label,len(pages),dict(total),flush=True)
 (D/(label+'.json')).write_text(json.dumps(dict(total=total,pages=pages,systems=results),indent=2))
 if len(results)==len(rows):assert total['reference']==(1798 if len(rows)==34 else 95369)
if __name__=='__main__':
 for arm in ['SMT','TrOMR','SMT5','TrOMR5','Zeus','Zeus5']:
  score(load(D/'manifest.json'),arm)
  if (D/'full.json').exists():score(load(D/'full.json'),arm)
