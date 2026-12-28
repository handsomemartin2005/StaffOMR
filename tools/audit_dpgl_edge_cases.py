"""Classify fixed-panel pitch errors by MusicXML accidental, staff, and context changes."""
from collections import defaultdict,Counter
from xml.etree import ElementTree as ET
from pathlib import Path
from acl_cohorts import D,ROOT,load,save,sha
from score_divisi_binding import REF,match,native
from summarize_eventnet_dual import TEST
from divisi_same_encoder import rp
from run_eventnet_dual import configure
from score_folds import token

def inspect(path):
 root=ET.parse(path).getroot();out=defaultdict(set);ordn=0
 for part in root.findall("part"):
  for mi,measure in enumerate(part.findall("measure")):
   note_rows=[];explicit={}
   for el in measure:
    if el.tag=="attributes":
     after=bool(note_rows)
     if after and el.find("clef") is not None: out["midmeasure_clef"].add((mi,len(note_rows)))
     if after and el.find("key") is not None: out["midmeasure_key"].add((mi,len(note_rows)))
    if el.tag!="note":continue
    ordn+=1
    pitch=el.find("pitch")
    if pitch is None:continue
    key=(pitch.findtext("step"),pitch.findtext("octave"))
    accidental=el.findtext("accidental")
    if accidental:explicit[key]=(len(note_rows), accidental)
    note_rows.append((ordn,key,int(el.findtext("staff","1")),el.findtext("voice","1"),bool(accidental)))
   active={}
   for n,key,staff,voice,has in note_rows:
    if has:active[key]=n
    elif key in active:out["persistent_accidental"].add(n)
   voices=defaultdict(set)
   for n,key,staff,voice,has in note_rows:voices[(voice,)].add(staff)
   for n,key,staff,voice,has in note_rows:
    if len(voices[(voice,)])>1:out["cross_staff_voice"].add(n)
   for cat,idx in (("midmeasure_clef",None),("midmeasure_key",None)):
    changes=out[cat]
    if (mi,0) in changes:pass
    # Find changes after an event index in this measure and label following notes.
    for cmi,pos in list(changes):
     if cmi==mi and pos>0:
      out[cat+"_affected"].update(n for n,_,_,_,_ in note_rows[pos:])
 return out

def main():
 configure()
 panel=TEST[0];ref=load(REF/(panel+".json"));pred=native(panel,"dual")
 data=rp.Data();result={}
 for i,row in ref.items():
  path=ROOT/data.man["rows"][i]["reference"]
  groups=inspect(path)
  assignment=match([x[:3] for x in row["items"]],[[e[0],e[1],e[2]] for e in pred[i]])
  cls=defaultdict(list)
  for n,k in assignment.items():
   ordinal=row["items"][n][6]
   expected=row["items"][n][3];got=str(token(pred[i][k][3],pred[i][k][4])[0])
   for name,values in groups.items():
    if ordinal in values:cls[name].append(got==expected)
  for name,values in cls.items():result[name]=result.get(name,Counter());result[name].update(dict(n=len(values),correct=sum(values)))
 summary={k:dict(v,accuracy=100*v["correct"]/max(v["n"],1)) for k,v in result.items()}
 save(D/"eventnet_dual/binding/dpgl_edge_cases.json",dict(panel=panel,model="dual",metrics=summary,protocol=sha(D/"eventnet_dual/binding/protocol.json")))
 print(summary)
if __name__=="__main__":main()
