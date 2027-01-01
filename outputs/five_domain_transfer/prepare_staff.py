"""Prepare real image coordinates and independent header targets for the source-only Staff-Query fit."""
import json
import hashlib
import sys
import zipfile
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from staff_query_data import strips,derive,CLEFS,TYPES,RATIOS
from staff_full_header import native_crop,fit_canvas
from staff_query_glimpse import original_ink
from staff_query_model import CLEF_BASES

BASES=CLEF_BASES+[28,20]
def load(path):
    return json.loads(path.read_bytes())
@lru_cache(maxsize=12)
def all_nodes(work):
    with zipfile.ZipFile(ROOT/"data/external/doremi-v1/DoReMi_v1.zip") as archive:
        path="DoReMi_v1/OMR_XML/"+work+"-layout-0-muscima.xml"
        return ET.fromstring(archive.read(path)).findall("Page")

def doremi_labels(row,sections,part,info):
    groups=[[] for _ in sections]
    pg=all_nodes(row["work"])[info["page"]-1]
    assert int(pg.get("pageIndex"))==info["page"]-1
    ox,oy=info["box"][:2]
    attrs=defaultdict(set)
    div=None
    for m in part.findall("measure"):
        for el in m:
            if el.tag=="attributes":
                div=int(el.findtext("divisions",str(div or 1)))
            if el.tag!="note" or el.get("print-object")=="no":
                continue
            typ=el.findtext("type")
            if typ not in TYPES:
                continue
            p=el.find("pitch")
            alter=0 if p is None else int(float(p.findtext("alter","0")))
            midi="R" if p is None else 12*(int(p.findtext("octave"))+1)+dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)[p.findtext("step")]+alter
            duration=Fraction(el.findtext("duration","0"))/div
            ratio=(int(el.findtext("time-modification/actual-notes","1")),int(el.findtext("time-modification/normal-notes","1")))
            attrs[midi,round(float(duration),5)].add((TYPES.index(typ),min(len(el.findall("dot")),3),RATIOS.index(ratio) if ratio in RATIOS else -1,alter+2,int(el.find("grace") is not None)))
    for node in pg.findall(".//Node"):
        cls=node.findtext("ClassName","")
        if not (cls.startswith("notehead") or cls.startswith("rest")):
            continue
        data={e.get("key"):e.text for e in node.findall("Data/DataItem")}
        x=int(node.findtext("Left"))+int(node.findtext("Width"))/2-ox
        y=int(node.findtext("Top"))+int(node.findtext("Height"))/2-oy
        staff=int(data.get("staff_id","-1"))
        if not 0<=staff<len(groups):continue
        im,(left,mid,scale,_)=sections[staff]
        x=(x-left)*scale
        y=64+(y-mid)*scale
        if not (0<=x<im.shape[1] and 2<=y<125):continue
        rest=int(cls.startswith("rest"))
        midi="R" if rest else int(data.get("midi_pitch_code","-1"))
        opts=attrs[midi,round(float(data.get("duration_beats","-1")),5)]
        t,d,r,a,g=next(iter(opts)) if len(opts)==1 else (-1,-1,-1,-1,-1)
        groups[staff].append([x,y,rest,t,d,r,a,-100,0,g])
    return groups

def main():
    cv2.setNumThreads(1)
    import argparse
    from acl_cohorts import D as transfer, sha, validate
    parser = argparse.ArgumentParser(description="Rebuild the registered staff strips from the original files")
    parser.add_argument("--target", choices=["OLiMPiC", "DoReMi", "Kozeluh"], required=True)
    args = parser.parse_args()
    manifest = load(transfer / "manifest.json")
    plan = load(D.parent / "acl_budget_01a2b129/plan.json")[args.target]
    fold = manifest["folds"][args.target]
    pages = 50 if args.target == "OLiMPiC" else 5
    support = sum(plan["groups"][:pages], [])
    ids = fold["train"]["480"] + fold["val"] + support + manifest["tests"][args.target]
    dor = {r["id"]: r for r in load(D.parent / "doremi_expanded/manifest.json")}
    for i in dict.fromkeys(ids):
        r = manifest["rows"][i]
        for key in ("image", "reference"):
            r[key] = r[key].replace(chr(92), "/")
        validate(r)
        destination = ROOT / r["cache"]
        if destination.exists():
            if sha(destination) != r["cache_sha256"]:
                raise ValueError(f"Existing cache differs from the registered file: {destination}")
            continue
        destination.parent.mkdir(exist_ok=True, parents=True)
        image=ROOT/r["image"]
        sec=strips(image,True,False,True)
        ink=original_ink(cv2.imread(str(image),0))
        arr={}
        labels=[[] for _ in sec]
        targets=[(-1,-1)]*len(sec)
        if not r["test"]:
            path=ROOT/r["reference"]
            part=ET.parse(path).find("part")
            a=part.find("measure/attributes")
            n=int(a.findtext("staves","1")) if a is not None else 0
            if n==len(sec):
                for j in range(n):
                    clef=next((c for c in a.findall("clef") if int(c.get("number","1"))==j+1),None)
                    key=a.findtext("key/fifths")
                    base=-100
                    if clef is not None and clef.findtext("sign") in CLEFS and clef.find("line") is not None:
                        base=CLEFS[clef.findtext("sign")]-2*(int(clef.findtext("line"))-1)+7*int(clef.findtext("clef-octave-change","0"))
                    targets[j]=(int(key)+7 if key is not None and abs(int(key))<=7 else -1,BASES.index(base) if base in BASES else -1)
                if r["dataset"]=="DoReMi":
                    labels=doremi_labels(r,sec,part,dor[Path(r["reference"]).stem])
                else:
                    labels=derive(path,sec,visible_only=True) or labels
        for j,(im,g) in enumerate(sec):
            hdr,width=fit_canvas(native_crop(ink,im,g)[0],96,512)
            arr["im"+str(j)]=im
            arr["header"+str(j)]=hdr
            arr["width"+str(j)]=np.int32(width)
            arr["targets"+str(j)]=np.asarray(targets[j],dtype=np.int32)
            arr["labels"+str(j)]=np.asarray(labels[j],dtype=np.float32).reshape(-1,10)
        if i.startswith("support_"):
            arr = {key: data for key, data in arr.items() if key.startswith(("im", "labels"))}
        from io import BytesIO
        buffer = BytesIO()
        np.savez_compressed(buffer, **arr)
        payload = buffer.getvalue()
        if hashlib.sha256(payload).hexdigest() != r["cache_sha256"]:
            raise ValueError(f"Generated cache differs from the registered file: {i}")
        with destination.open("xb") as handle:
            handle.write(payload)
    print(f"Verified {len(set(ids))} registered systems for {args.target}")


if __name__=="__main__": main()
