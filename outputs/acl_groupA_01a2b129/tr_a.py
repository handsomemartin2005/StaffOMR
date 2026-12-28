import json,sys,cv2,torch,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parents[1]
O=D.parent/'acl_smt_tromr_01a2b129'
T=O/'official/tromr'
sys.path[:0]=[str(O/'deps'),str(T),str(R/'tools')]
from staff_query_data import locate
from configs import getconfig
from model import TrOMR
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.56)
a=getconfig(str(T/'workspace/config.yaml'))
torch.manual_seed(77142)
net=TrOMR(a)
net.cuda().eval()
V=[{v:k for k,v in json.loads(Path(a.filepaths[x+'tokenizer']).read_bytes())['model']['vocab'].items()} for x in ('rhythm','pitch','lift')]
def crops(im):
 lines=locate(255-im)
 for j,L in enumerate(lines):
  y=int(L[2]); margin=round(6*(L[4]-L[0])/4)
  top=max(0,y-margin,(int(lines[j-1][4])+int(L[0]))//2 if j else 0)
  bot=min(len(im),y+margin,(int(lines[j+1][0])+int(L[4]))//2 if j+1<len(lines) else len(im))
  w=max(16,min(1280,16*int(128*im.shape[1]/(bot-top)/16)))
  x=cv2.resize(im[top:bot],(w,128))
  yield [top,bot,w],((torch.tensor(x,device='cuda').float()/255-.7931)/.1738)[None,None]
def infer(rows,out):
 out.mkdir(exist_ok=True,parents=True)
 for r in rows:
  path=out/(r['id']+'.json')
  if path.exists():continue
  assert hashlib.sha256((R/r['image']).read_bytes()).hexdigest()==r['image_sha256']
  torch.manual_seed(77142+int(r['id'][1:]))
  raw=[]
  for box,x in crops(cv2.imread(str(R/r['image']),0)):
   ids=net.generate(x,temperature=.2)
   tok=[[v[i] for i in t[0].tolist()] for v,t in zip(V,ids)]
   raw.append(dict(box=box,tokens=list(zip(*tok)),truncated='[EOS]' not in tok[0]))
  path.write_text(json.dumps(raw))
  print(r['id'],[len(z['tokens']) for z in raw])
from xml.etree import ElementTree as ET
from collections import Counter
from metrics import keys
from fractions import Fraction as F
maps=[{s:i for i,s in v.items()} for v in V]
def sequence(r,staff):
 seq=[('[BOS]','nonote','nonote')]
 def other(s):
  if s in maps[0]:seq.append((s,'nonote','nonote'))
 for m in ET.parse(R/r['reference']).iter('measure'):
  items=[];pos=0;on=0
  for el in m:
   d=int(el.findtext('duration',0))
   if el.tag=='attributes':
    for c in el.findall('clef'):
     if int(c.get('number',1))==staff:other('clef-'+c.findtext('sign')+c.findtext('line'))
    if el.find('key') is not None:other('keySignature-'+keys[7+int(el.findtext('key/fifths'))]+'M')
    if el.find('time') is not None:other('timeSignature-'+el.findtext('time/beats')+'/'+el.findtext('time/beat-type'))
   if el.tag=='backup':pos-=d
   if el.tag=='forward':pos+=d
   if el.tag!='note':continue
   if el.find('chord') is None:on=pos;pos+=d
   if int(el.findtext('staff','1'))!=staff or el.get('print-object')=='no':continue
   typ=el.findtext('type','whole')
   val={'16th':'sixteenth','32nd':'thirty_second','64th':'sixty_fourth'}.get(typ,typ)+'.'*min(1,len(el.findall('dot')))
   p=el.find('pitch')
   if p is None:part=('rest-'+val,'nonote','nonote');rank=-1
   else:
    n='note-'+p.findtext('step')+p.findtext('octave')
    lift={'natural':'N','sharp':'#','flat':'b','flat-flat':'bb','double-sharp':'##'}.get(el.findtext('accidental'),'null')
    part=('note-'+val,n,'lift_'+lift);rank=maps[1][n]
   items.append((on,rank,part))
  prev=None
  for on,_,part in sorted(items):
   if on==prev:other('|')
   seq.append(part);prev=on
  other('barline')
 other('[EOS]');assert len(seq)<=256,(r['id'],len(seq))
 return torch.tensor([[mp[t] for mp,t in zip(maps,row)] for row in seq],device='cuda')
