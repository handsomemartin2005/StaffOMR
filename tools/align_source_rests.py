"""Recover missing rest labels from visually matched, event-identified glyphs on the original image."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET
import cv2
import numpy as np
import pymupdf

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/staff_query_ten"
DEST=OUT/"repair_v1"
TYPES=["64th","32nd","16th","eighth","quarter","half","whole","breve"]
RATIOS=[(1,1),(3,2),(5,4),(6,4),(7,4),(9,8),(17,16),(2,3),(4,3),(7,8),(5,6)]


def page(name):
    base=name.replace("/","_")
    pdf=DEST/"render"/(base+".pdf")
    source=ROOT/".local-tools/olimpic-1.0-synthetic"/(name+".musicxml")
    tree=ET.parse(source)
    notes=tree.findall(".//part/measure/note")
    props={}
    origin=0
    divisions=1
    for m in tree.findall(".//part/measure"):
        divisions=int(m.findtext("attributes/divisions",str(divisions)))
        for n in m.findall("note"):
            props[id(n)]=(origin,divisions)
        origin+=float(m.get("width",0))
    audit={i:dict(sample=name,id=i,status="hidden" if n.get("print-object")=="no" else "unlocated") for i,n in enumerate(notes,1) if n.find("rest") is not None}
    if not audit:return []
    with np.load(OUT/"sources"/(base+".npz")) as src:
        arrays={k:src[k] for k in src.files}
    if not pdf.exists() or not arrays:return list(audit.values())
    claimed=defaultdict(set)
    with pymupdf.open(pdf) as doc:
        for pg in doc:
            ink=None
            boxes=pg.get_bboxlog()
            lines=sorted({round(item[1].y,2) for d in pg.get_drawings() for item in d['items'] if item[0]=='l' and abs(item[1].y-item[2].y)<.02 and abs(item[1].x-item[2].x)>28})
            groups=[]
            for j in range(len(lines)-4):
                dif=np.diff(lines[j:j+5])
                if 2<np.mean(dif)<12 and np.ptp(dif)<.10:
                    groups.append((lines[j+2],np.mean(dif)))
            if not groups:continue
            anchors=defaultdict(list)
            rests=[]
            for s in pg.get_texttrace():
                if not isinstance(s["color"],tuple) or len(s["color"])!=3:continue
                rgb=[round(255*v) for v in s["color"]]
                idx=rgb[0]*65536+rgb[1]*256+rgb[2]
                if not 1<=idx<=len(notes):continue
                n=notes[idx-1]
                staff=int(n.findtext("staff","1"))-1
                im=arrays.get("im"+str(staff))
                if im is None:continue
                for ch in s["chars"]:
                    code=ch[0]
                    xx,yy=ch[2]
                    mid,sp=min(groups,key=lambda g:abs(g[0]-yy))
                    if code in (0xe0a2,0xe0a3,0xe0a4) and n.get("default-x") is not None:
                        expected=(props[id(n)][0]+float(n.get("default-x")))/origin*(im.shape[1]-1)+4.48
                        anchors[staff,mid].append((xx+(ch[3][2]-ch[3][0])/2,expected))
                    if 0xe4e2<=code<=0xe4ea and idx in audit and audit[idx]["status"]!="hidden" and len(s["chars"])==1:
                        rests.append((idx,staff,mid,sp,boxes[s["seqno"]][1],code))
            for idx,staff,mid,sp,box,code in rests:
                n=notes[idx-1];im=arrays["im"+str(staff)]
                aa=sorted(anchors[staff,mid])
                if not aa:continue
                cx=(box[0]+box[2])/2;cy=(box[1]+box[3])/2
                near=min(aa,key=lambda v:abs(v[0]-cx))
                expected=near[1]+(cx-near[0])*8/sp
                if aa[0][0]<cx<aa[-1][0]:
                    expected=np.interp(cx,*zip(*aa))
                # The render supplies the glyph shape. Only an independent image match supplies the training center.
                if ink is None:
                    pix=pg.get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False)
                    ink=255-np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,3)[:,:,0]
                width=max(7,round((box[2]-box[0])*8/sp)+4)
                height=max(7,round((box[3]-box[1])*8/sp)+4)
                xgrid,ygrid=np.meshgrid(np.arange(width)-(width-1)/2,np.arange(height)-(height-1)/2)
                template=cv2.remap(ink,(2*cx+xgrid*sp/4).astype('f'),(2*cy+ygrid*sp/4).astype('f'),cv2.INTER_LINEAR)
                yy=64+(cy-mid)*8/sp
                left=max(0,round(expected-width/2-30)); right=min(im.shape[1],round(expected+width/2+30))
                top=max(0,round(yy-height/2-16));bottom=min(128,round(yy+height/2+16))
                if right-left<width or bottom-top<height:continue
                corr=cv2.matchTemplate(im[top:bottom,left:right],template,cv2.TM_CCOEFF_NORMED)
                _,peak,_,(ix,iy)=cv2.minMaxLoc(corr)
                corr[max(0,iy-3):iy+4,max(0,ix-4):ix+5]=-1
                if peak<.64 or peak-corr.max()<.05:continue
                x=left+ix+(width-1)/2;y=top+iy+(height-1)/2
                cell=round(x/4),round(y/4)
                if cell in claimed[staff] or not 2<=y<125:continue
                typ=n.findtext("type")
                ratio=(int(n.findtext("time-modification/actual-notes","1")),int(n.findtext("time-modification/normal-notes","1")))
                dur=Fraction(int(n.findtext("duration","0")),props[id(n)][1])
                if typ not in TYPES and n.find("rest").get("measure")=="yes":
                    typ=next((t for j,t in enumerate(TYPES) if Fraction(2)**(j-4)==dur),None)
                dots=len(n.findall("dot"))
                if typ not in TYPES or ratio not in RATIOS or dots>3:continue
                if Fraction(2)**(TYPES.index(typ)-4)*(2-Fraction(1,2**dots))*Fraction(ratio[1],ratio[0])!=dur:continue
                claimed[staff].add(cell)
                audit[idx].update(status="aligned",staff=staff,x=x,y=y,score=round(peak,4),typ=TYPES.index(typ),dots=dots,ratio=RATIOS.index(ratio))
    return list(audit.values())


if __name__=="__main__":
    # PyMuPDF objects stay isolated between processes.
    from concurrent.futures import ProcessPoolExecutor
    s=json.loads((OUT/"development.json").read_bytes())
    names=s["train"]+s["validation"]
    with ProcessPoolExecutor(6) as pool:
        rows=[r for group in pool.map(page,names,chunksize=5) for r in group]
    with (DEST/"rest_labels.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,["sample","id","status","staff","x","y","score","typ","dots","ratio"])
        w.writeheader();w.writerows(rows)
    print(Counter(r["status"] for r in rows),flush=True)
