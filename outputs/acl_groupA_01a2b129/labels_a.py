from dataA import *
from metrics import *
from score import xml_events,lmx_to_xml
from xml.etree import ElementTree as ET
sys.path.insert(0,str(R/'.local-tools/olimpic-icdar24'))
from app.linearization.Linearizer import Linearizer
def kern(root):
 lines=['**kern\t**kern']
 for m in root.iter('measure'):
  slots=defaultdict(lambda:[[],[]]);pos=0
  for e in m:
   if e.find('divisions') is not None:div=int(e.findtext('divisions'))
   d=int(e.findtext('duration',0))
   if e.tag=='backup':pos-=d
   if e.tag=='forward':pos+=d
   if e.tag!='note':continue
   if e.find('chord') is None:on=pos;pos+=d
   if e.get('print-object')=='no':continue
   p=e.find('pitch');s='r'
   if p is not None:
    o=int(p.findtext('octave'));a=int(p.findtext('alter','0'));n=p.findtext('step')
    s=(n.lower()*(o-3) if o>=4 else n*(4-o))+'#'*a+'-'*(-a)
   v=F(4*div,d) if d else None
   dur='8q' if not v else str(v.numerator)+('%'+str(v.denominator) if v.denominator>1 else '')
   slots[on][2-int(e.findtext('staff','1'))].append(dur+s)
  lines+=['\t'.join(' '.join(c) or '.' for c in slots[t]) for t in sorted(slots)]+['=\t=']
 return '\n'.join(lines+['*-\t*-'])
audit=[]
for r in load(D/'train.json'):
 root=ET.parse(R/r['reference']).getroot()
 first=root.find('.//measure')
 if first.find('attributes/divisions') is None or list(first).index(first.find('attributes'))>next((j for j,e in enumerate(first) if e.tag=='note'),999):
  a=ET.Element('attributes');ET.SubElement(a,'divisions').text=root.findtext('.//divisions');ET.SubElement(a,'staves').text='2';first.insert(0,a)
 g=xml_events(root)[0]
 t=kern(root)
 assert kern_events(krn(t))[0]==g,r['id']
 (D/'labels'/(r['id']+'.simple')).write_text(t)
 path=D/'labels'/(r['id']+'.lmx')
 if not path.exists():
  w=Linearizer();w.process_part(root.find('part'));path.write_text(' '.join(w.output_tokens))
 l=path.read_text();b=xml_events(lmx_to_xml(l))[0]
 audit.append(dict(id=r['id'],kern_exact=True,lmx_missing=(g-b).total(),lmx_extra=(b-g).total(),length=len(l.split())))
save(D/'audit.json',audit)
print(len(audit),max(x['length'] for x in audit))
