from metrics import *
import subprocess
v=load(R/'.local-tools/external-comparison-models/smt-fp-grandstaff/config.json')['w2i']
def convert(r):
 t=subprocess.check_output([sys.executable,str(D.parent/'five_domain_transfer/xml_to_kern.py'),r['reference']]).decode()
 a=['<bos>'];miss=Counter()
 for line in t.splitlines():
  if line.startswith(('**','*part','*I','*staff')):continue
  if line.startswith('='):line=re.sub(r'(?<==)\d+','',line)
  for col in re.split('([ \t])',line):
   if col==' ':a.append('<s>');continue
   if col=='\t':a.append('<t>');continue
   if 'yy' in col:a.append('.');continue
   if col.startswith('*') or col.startswith('='):
    if col not in v:miss[col]+=1
    a.append(col if col in v else ('*' if col.startswith('*') else '='));continue
   col=re.sub(r'[^a-gA-Grqn0-9#%.\-\[\]_JLkK<>]','',col)
   col=col.replace('32%3','16.').replace('qq','q')
   while col:
    atom=next((col[:j] for j in range(len(col),0,-1) if col[:j] in v),None)
    if atom is None:miss[col[0]]+=1;col=col[1:];continue
    a.append(atom);col=col[len(atom):]
  a.append('<b>')
 a.append('<eos>')
 gold=read(R/r['reference'])[0];pred=kern_events(krn(''.join(a[1:-1])))[0]
 print(r['id'],len(a),miss,gold.total(),pred.total(),(gold&pred).total())
 if gold!=pred:print(gold-pred,pred-gold)
 return [v[x] for x in a]
labels=[convert(r) for r in load(D/'support.json')]
(D/'smt_labels.json').write_text(json.dumps(labels))
