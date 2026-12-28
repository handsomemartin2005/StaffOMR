"""Derive evaluation-only note coordinates on the frozen OLiMPiC panels."""
from collections import Counter
from fractions import Fraction as F
from xml.etree import ElementTree as ET
from pathlib import Path
import cv2
import numpy as np
from acl_cohorts import ROOT, D, OL, load, save, sha, validate
from eventnet_dual_panels import rows, SPEC
from summarize_eventnet_dual import TEST
from staff_query_data import strips, derive
from score_folds import token, read

OUT=D/"eventnet_dual/binding/reference"


def transcript(path):
    root=ET.parse(path).getroot()
    assert len(root.findall("part"))==1
    ordinal=0
    divisions=1
    for bar,measure in enumerate(root.find("part").findall("measure")):
        cursor=onset=F(0)
        for el in measure:
            if el.tag=="attributes":
                divisions=int(el.findtext("divisions",str(divisions)))
            if el.tag in ("backup","forward"):
                cursor+=(-1 if el.tag=="backup" else 1)*F(el.findtext("duration"))/divisions
            if el.tag!="note":
                continue
            ordinal+=1
            d=F(0) if el.find("grace") is not None else F(el.findtext("duration","0"))/divisions
            if el.find("chord") is None:
                onset=cursor
                cursor+=d
            p=el.find("pitch")
            if p is None or el.get("print-object")=="no":
                continue
            pitch,_=token(p.findtext("step")+p.findtext("alter","0")+"@"+p.findtext("octave"),d)
            yield ordinal,pitch,d,f"{bar}/{onset}"


def project(r,staffs):
    path=ROOT/r["reference"]
    notes={i:(p,d,t) for i,p,d,t in transcript(path)}
    gold=read(path)[0]
    assert Counter((p,d) for p,d,t in notes.values())==Counter({e:n for e,n in gold.items() if e[0]!="R"})
    ids=[]
    labels=derive(path,staffs,visible_only=True,note_indices=ids)
    aligned=[]
    for j,(lst,ordinals) in enumerate(zip(labels,ids,strict=True)):
        for lab,i in zip(lst,ordinals,strict=True):
            x,y,rest=lab[:3]
            if rest:
                continue
            pitch,d,t=notes[i]
            aligned.append([j,x,y,str(pitch),str(d),t,i])
    # Multiple notes at one projected anchor cannot be distinguished spatially.
    multiplicity=Counter(tuple(v[:3]) for v in aligned)
    valid=[v for v in aligned if multiplicity[tuple(v[:3])]==1]
    return dict(page=r["page"],work=r["work"],total=gold.total(),notes=len(notes),
                projected=len(aligned),unique=len(valid),items=valid)


def main():
    cv2.setNumThreads(1)
    man=load(D/"manifest.json")
    data=rows()
    assert sha(ROOT/"outputs/ten_per_dataset/manifest.json")==man["frozen"]
    assert {r["id"] for r in data if r["panel"]=="main"}==set(man["tests"][OL])
    summary={}
    for panel in TEST:
        tab={}
        for r in data:
            if r["panel"]!=panel:
                continue
            validate(r)
            i=r["id"]
            if panel=="main":
                item=man["rows"][i]
                for k in ("image_sha256","reference_sha256"):
                    assert item[k]==r[k]
                f=ROOT/item["cache"]
                assert sha(f)==item["cache_sha256"]
                with np.load(f) as cache:
                    staffs=[(cache[k],None) for k in sorted(cache.files) if k.startswith("im")]
            else:
                staffs=strips(ROOT/r["image"],True,False,True)
            tab[i]=project(r,staffs)
        file=OUT/(panel+".json")
        save(file,tab)
        counts={k:sum(r[k] for r in tab.values()) for k in ("total","notes","projected","unique")}
        summary[panel]=dict(**counts,systems=len(tab),sha=sha(file))
        print(panel,summary[panel],flush=True)
    assert sum(r["total"] for r in summary.values())==95369 and summary["main"]["total"]==1798
    save(OUT/"audit.json",dict(driver=sha(Path(__file__)),manifest=sha(SPEC),frozen=man["frozen"],
                               projection=sha(ROOT/"tools/staff_query_data.py"),counts=summary))


if __name__=="__main__":
    main()
