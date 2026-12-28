from tr import *
from adapt import train,load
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
   val={'16th':'sixteenth','32nd':'thirty_second','64th':'sixty_fourth'}.get(typ,typ)+'.'*len(el.findall('dot'))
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
 other('[EOS]');assert len(seq)<=256
 return torch.tensor([[mp[t] for mp,t in zip(maps,row)] for row in seq],device='cuda')
nn=net.decoder.net
heads=[nn.to_logits_rhythm,nn.to_logits_pitch,nn.to_logits_lift]
net.requires_grad_(False)
if not (D/'TrOMR5.pt').exists():
 H=[];Y=[]
 with torch.no_grad():
  for r in load(D/'support.json'):
   parts=list(crops(cv2.imread(str(R/r['image']),0)))
   assert len(parts)==2
   for i,(_,x) in enumerate(parts):
    y=sequence(r,i+1);z=nn(*(col[None,:-1] for col in y.T),context=net.encoder(x))[-1]
    H.append(z[0]);Y.append(y[1:])
 train('TrOMR5',heads,H,Y)
else:
 for h,v in zip(heads,torch.load(D/'TrOMR5.pt',weights_only=True)):h.load_state_dict(v)
infer(load(D/'manifest.json'),D/'raw/TrOMR5')
infer(load(D/'full.json'),D/'raw/TrOMR5')
