"""Find potential cross-domain work overlap using catalogue names and transcribed passages."""
import json
import re
import unicodedata
from collections import defaultdict, Counter
from pathlib import Path
from xml.etree import ElementTree as ET
import yaml

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
rows={r["id"]:r for r in json.loads((D/"manifest.json").read_bytes())}
folds=json.loads((D/"native_folds.json").read_bytes())
catalog={}
for path in (ROOT/".local-tools/olimpic-icdar24/app/datasets/splits/data").glob("*_scores.yaml"):
    catalog.update(yaml.safe_load(path.read_text(encoding="utf8")))
def norm(s):
    return re.sub("[^a-z0-9]+"," ",unicodedata.normalize("NFKD",s).encode("ascii","ignore").decode().lower()).strip()
def signatures(r):
    t=ET.parse(ROOT/r["reference"])
    titles={norm(v.text) for k in ("work/work-title","movement-title") for v in t.findall(k) if v.text}
    if r["dataset"]=="OLiMPiC":
        v=catalog.get(int(r["work"]),{})
        titles.update(norm(v[k]) for k in ("path","name") if k in v)
    titles.add(norm(r["work"]))
    titles={s for s in titles if len(s)>=6 and s not in ("untitled","full score","piano score")}
    grams=set()
    for p in t.findall("part"):
        notes=[]
        div=1
        for m in p.findall("measure"):
            for e in m:
                if e.tag=="attributes":div=int(e.findtext("divisions",str(div)))
                if e.tag=="note" and e.find("pitch") is not None and e.get("print-object")!="no":
                    key=(e.findtext("pitch/step"),float(e.findtext("pitch/alter","0")),e.findtext("pitch/octave"),round(float(e.findtext("duration","0"))/div,5))
                    notes.append(key)
        for j in range(len(notes)-19):
            g=tuple(notes[j:j+20])
            if len(set(g))>=8:grams.add(g)
    return titles,grams
def main():
    sig={i:signatures(r) for i,r in rows.items()}
    out={}
    for d,f in folds.items():
        hits=[]
        for i in f["test"]:
            for j in f["train"]+f["val"]:
                a,b=sig[i]
                c,e=sig[j]
                if a&c or b&e:
                    hits.append(dict(test=i,source=j,titles=sorted(a&c),passages=len(b&e)))
        out[d]=hits
        print(d,len(hits),hits[:2])
    (D/"work_overlap_flags.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":main()
