from freeze import *
import csv,re,sys,shutil,traceback
from fractions import Fraction as F
from collections import Counter
from xml.etree import ElementTree as ET
sys.path[:0]=[str(ROOT/"tools"),str(ROOT)]
from rebuttal_metrics import lmx_to_xml, normalized_kern
NAT=dict(zip("CDEFGAB",(0,2,4,5,7,9,11)))
def token(p,d):
    if p!="R":
        n,octave=p.split("@");p=12*(int(octave)+1)+NAT[n[0]]+F(n[1:])
    return (p,F(d))
def xml_events(root):
    out=[];hidden=0
    for part in root.findall("part"):
        div=None;meter=None
        for bar in part.findall("measure"):
            for el in bar:
                if el.tag=="attributes" and el.find("divisions") is not None:div=F(el.findtext("divisions"))
                if el.tag=="attributes" and el.find("time/beats") is not None:
                    beats=el.findtext("time/beats");unit=el.findtext("time/beat-type")
                    meter=F(4*sum(map(int,beats.split("+"))),int(unit))
                if el.tag!="note":continue
                if el.get("print-object")=="no":hidden+=1;continue
                if el.find("grace") is not None:d=0
                elif el.findtext("duration") is not None and div:d=F(el.findtext("duration"))/div
                elif el.find("rest") is not None and el.find("rest").get("measure")=="yes" and meter:d=meter
                else:d=-1
                p=el.find("pitch")
                if p is not None:
                    out.append(token(p.findtext("step")+p.findtext("alter","0")+"@"+p.findtext("octave"),d))
                elif el.find("rest") is not None:out.append(token("R",d))
                else:out.append(("unresolved",F(d)))
    return Counter(out),hidden
def kern_events(s):
    ev=[];hidden=0
    for line in s.splitlines():
        if not line.strip() or line[0] in "*!=":continue
        for col in line.split("\t"):
            if col in (".","") or col[0] in "*!=":continue
            last=None
            for atom in col.split():
                if "yy" in atom:hidden+=1;continue
                m=re.search(r"(\d+)(?:%(\d+))?(\.*)",atom)
                if m:
                    num,den,dots=m.groups()
                    last=(F(4*2**len(num)) if set(num)=={"0"} else F(4*int(den or 1),int(num)))*(2-F(1,2**len(dots)))
                grace="q" in atom.lower()
                pitch=re.search(r"([a-gA-G]+)([#n-]*)",atom)
                if atom.startswith(("*","!","=")):continue
                if not (pitch or "r" in atom) or (last is None and not grace):
                    ev.append(("unresolved",F(-1)));continue
                p="R"
                if "r" not in atom:
                    letters,acc=pitch.groups()
                    octave=3+len(letters) if letters.islower() else 4-len(letters)
                    p=letters[0].upper()+str(acc.count("#")-acc.count("-"))+"@"+str(octave)
                ev.append(token(p,0 if grace else last))
    return Counter(ev),hidden
def read(p):
    return kern_events(p.read_text(encoding="utf8")) if p.suffix==".krn" else xml_events(ET.parse(p).getroot())
def krn(s):
    s=normalized_kern(s.replace("<b>","\n").replace("<s>"," ").replace("<t>","\t")).strip()
    first=next((l for l in s.splitlines() if l.strip() and not l.startswith("!")),"")
    if first and not first.startswith("**"):s="\t".join(["**kern"]*len(first.split("\t")))+"\n"+s
    return s+"\n"
def counts(g,p):
    hit=(g&p).total()
    return dict(tp=hit,fp=p.total()-hit,fn=g.total()-hit)
def run():
    from staff_query_evaluate import score_xml
    rows=load(D/"manifest.json");result=[]
    audited=list(csv.DictReader(open(SEL/"reference_consistency_audit.csv",encoding="utf8")))
    for r in rows:
        ref=ROOT/r["reference"];goldpath=D/"scores/reference"/r["id"];goldpath.parent.mkdir(parents=True,exist_ok=True)
        if r["format"]=="muscima":
            goldpath=None;g=Counter(token(x["reviewed"],x["duration"]) for x in audited if x["dataset"]=="MUSCIMA++" and x["page"]==Path(r["image"]).stem);gh=0
        else:
            if r["format"]=="ekern":
                goldpath=goldpath.with_suffix(".krn");goldpath.write_text(krn(ref.read_text(encoding="utf8")),encoding="utf8")
            else:
                goldpath=goldpath.with_suffix(".musicxml");shutil.copyfile(ref,goldpath)
            g,gh=read(goldpath)
        assert g and all(k[0]!="unresolved" and k[1]>=0 for k in g),r
        v=load(ROOT/r["cache"])
        for model in r["models"]:
            pred=D/"scores"/model/r["id"];pred.parent.mkdir(parents=True,exist_ok=True)
            p=Counter();h=0;status="ok";error="";sec=None;limit=None
            try:
                if model in ("A","S","B1"):
                    events=v["A"] if model=="A" else [dict(e,pitch=s) for e,s in zip(v["A"],v[model],strict=True)]
                    pred=pred.with_suffix(".musicxml");score_xml(events).write(pred,encoding="utf8",xml_declaration=True)
                    p,h=read(pred);assert p==Counter(token(e["pitch"],e["duration"]) for e in events)
                    if model in v["lat"]:sec=v["lat"][model]/1000
                else:
                    base=raw(model,r)
                    if not base.with_suffix(".json").exists():continue
                    log=load(base.with_suffix(".json"));sec=log["seconds"];limit=log.get("truncated")
                    if log["status"]!="ok":raise ValueError(log["error"])
                    s=base.with_suffix(".txt").read_text(encoding="utf8")
                    if model.startswith("Zeus"):
                        pred=pred.with_suffix(".musicxml");ET.ElementTree(lmx_to_xml(s)).write(pred,encoding="utf8",xml_declaration=True)
                    else:
                        pred=pred.with_suffix(".krn");pred.write_text(krn(s),encoding="utf8")
                    p,h=read(pred)
                invalid=sum(n for (pitch,d),n in p.items() if pitch=="unresolved" or d<0)
                if invalid and invalid==p.total():p=Counter();status="failed"
                elif invalid:status="partial"
                elif not p:status="empty"
            except Exception:
                if model in ("A","B1","S"):raise
                status="failed";error=traceback.format_exc();p=Counter()
            rr=dict(id=r["id"],dataset=r["dataset"],page=r["page"],method=model,status=status,error=error,seconds=sec,truncated=limit,hidden_gold=gh,hidden_pred=h,ref=str(goldpath.relative_to(D)) if goldpath else "",pred=str(pred.relative_to(D)),**counts(g,p))
            for group,rest in (("rest",True),("note",False)):
                filt=lambda c:Counter({k:n for k,n in c.items() if (k[0]=="R")==rest})
                rr.update({group+"_"+k:n for k,n in counts(filt(g),filt(p)).items()})
            result.append(rr)
    import pandas as pd
    pd.DataFrame(result).to_csv(D/"per_image.csv",index=False)
if __name__=="__main__":run()



