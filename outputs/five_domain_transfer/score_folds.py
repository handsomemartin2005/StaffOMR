"""Score complete held-out folds. Each Koželuh page contributes a single reference."""
import contextlib
import csv
import io
import json
import sys
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(D.parent/"external_comparison_v1"))
from score import kern_events,krn,xml_events,lmx_to_xml,read,token

def load(path):
    return json.loads(path.read_bytes())

def marginal(c,j):
    v=Counter()
    for k,n in c.items():v[k[j]]+=n
    return v

def counts(p,g):
    return Counter(reference=g.total(),predicted=p.total(),matches=(p&g).total(),
                   pitch_matches=(marginal(p,0)&marginal(g,0)).total(),
                   duration_matches=(marginal(p,1)&marginal(g,1)).total())

def csv_out(name,rows):
    if rows:
        with (D/name).open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

def run():
    folds=load(D/"native_folds.json")
    records={r["id"]:r for r in load(D/"manifest.json")}
    results=[]
    pages=[]
    details=[]
    for marker in sorted((D/"runs").glob("*/*/done.json")):
        model=marker.parents[1].name
        domain=marker.parent.name
        out=load(marker.parent/"test.json")
        assert set(folds[domain]["test"])==set(out)
        groups=defaultdict(list)
        for i,v in out.items():
            row=records[i]
            group=row["page"] if domain=="Kozeluh" else i
            pred=Counter()
            status="ok"
            try:
                if model=="Zeus":
                    with contextlib.redirect_stderr(io.StringIO()):
                        pred=xml_events(lmx_to_xml(v))[0]
                elif model in ("SMT","Transcoda","page-omr-A1-kern"):
                    pred=kern_events(krn(v))[0]
                elif model=="LEGATO2-segment":
                    from xml.etree import ElementTree as ET
                    pred=xml_events(ET.fromstring(v))[0] if v else Counter()
                else:pred=Counter(token(e[1],e[2]) for e in v)
            except Exception as exc:status=type(exc).__name__
            details.append(dict(model=model,domain=domain,id=i,status=status if pred else ("empty" if status=="ok" else status),predicted=pred.total()))
            groups[group].append((row,pred))
        by_page=defaultdict(Counter)
        for group,items in groups.items():
            refs={v["reference"] for v,p in items}
            assert len(refs)==1
            g=read(ROOT/refs.pop())[0]
            p=sum((p for _,p in items),Counter())
            by_page[items[0][0]["page"]].update(counts(p,g))
        assert len(by_page)==10
        for pg,c in by_page.items():
            pages.append(dict(model=model,domain=domain,page=pg,**c,event_f1=200*c["matches"]/(c["reference"]+c["predicted"])))
        c=sum(by_page.values(),Counter())
        den=c["reference"]+c["predicted"]
        results.append(dict(model=model,held_out=domain,train=len(folds[domain]["train"]),val=len(folds[domain]["val"]),pages=len(by_page),inputs=len(out),
                            reference=c["reference"],predicted=c["predicted"],matches=c["matches"],event_f1=200*c["matches"]/den,pitch_f1=200*c["pitch_matches"]/den,duration_f1=200*c["duration_matches"]/den))
    csv_out("results.csv",results)
    csv_out("per_page.csv",pages)
    csv_out("decode_status.csv",details)
    for r in results:print(r["model"],r["held_out"],round(r["event_f1"],2))
if __name__=="__main__":run()
