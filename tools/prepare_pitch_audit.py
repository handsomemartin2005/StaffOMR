"""Prepare blinded scan readouts and independent image-space geometry for fixed weak peaks."""
import csv
import json
from collections import defaultdict
import cv2
import numpy as np
from pathlib import Path
from staff_query_data import ROOT,OUT
from PIL import Image,ImageDraw

DEST=OUT/"pitch_audit"
RAW=OUT/"coverage_audit/raw"
FIXED=OUT/"weak_peak/fixed_232.csv"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (DEST/name).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def local_lines(ink,x,mid,space):
    x=round(x)
    patch=ink[:,max(0,round(x-2.3*space)):round(x+2.3*space)+1]
    # Require extended horizontal evidence rather than dark vertical stems.
    prof=np.quantile(patch,.40,axis=1)
    pos=np.arange(len(prof))
    centers=np.arange(mid-.65*space,mid+.65*space,.4)
    spaces=np.arange(.88*space,1.12*space,.18)
    ys=centers[:,None,None]+spaces[None,:,None]*np.arange(-2,3)
    val=np.interp(ys,pos,prof)
    scores=val.mean(2)+.35*val.min(2)-.025*abs(centers[:,None]-mid)-.1*abs(spaces-space)
    a,b=np.unravel_index(scores.argmax(),scores.shape)
    return centers[a],spaces[b]


def prepare():
    DEST.mkdir(exist_ok=True)
    rows=read(FIXED)
    manifest=json.loads((ROOT/"outputs/score_cycle_ten/split.json").read_text())["test"]
    meta=[];tiles=[]
    for page in manifest:
        name=page["name"]
        if not any(r["image"]==name for r in rows):continue
        gray=cv2.imread(str(ROOT/page["image"]),0)
        bg=cv2.GaussianBlur(gray,(0,0),9)
        ink=np.maximum(bg.astype(float)-gray,0)
        norm=np.uint8(np.clip(255-ink*255/max(15,np.percentile(ink,97)),0,255))
        lines_view=cv2.cvtColor(norm,cv2.COLOR_GRAY2BGR)
        for idx,r in enumerate(rows,1):
            if r["image"]!=name:continue
            s,t,rr,cc=map(int,r["weak_cell"].split("."))
            with np.load(RAW/name/f"staff_{s:02}.npz") as d:
                x=int(d["starts"][t])+4*cc-32
                y=rr*4
                scale=float(d["scale"]);mid=float(d["mid"]);left=float(d["left"])
                warp=d["vertical"].copy()
            cx=left+x/scale;cy=mid+(y+warp[x]-64)/scale
            # Four display pixels per normalized strip pixel, dot at panel (60,44) is old grid center.
            xx,yy=np.meshgrid(cx+(np.arange(121)-60)/(4*scale),cy+(np.arange(89)-44)/(4*scale))
            patch=cv2.remap(norm,xx.astype('f'),yy.astype('f'),cv2.INTER_LINEAR,borderValue=255)
            smooth=cv2.GaussianBlur(255-patch,(0,0),5.3,3)
            sy,sx=np.mgrid[-20:21,-27:28]
            weight=smooth[24:65,33:88].astype(float)-.055*(sx*sx+sy*sy)
            iy,ix=np.unravel_index(weight.argmax(),weight.shape)
            dx=(ix-27)/4;dy=(iy-20)/4
            hx=cx+dx/scale;hy=cy+dy/scale
            lm,sp=local_lines(ink,hx,mid+np.interp(x+dx,np.arange(len(warp)),warp)/scale,8/scale)
            for line in range(-2,3):
                sy0=round(lm+line*sp)
                cv2.line(lines_view,(round(hx)-13,sy0),(round(hx)-5,sy0),(0,70,255),2)
            tile=Image.fromarray(patch).convert('RGB')
            draw=ImageDraw.Draw(tile)
            px,py=60+4*dx,44+4*dy
            draw.line((px-13,py,px-7,py),fill='cyan',width=2)
            draw.line((px+7,py,px+13,py),fill='cyan',width=2)
            draw.line((px,py-12,px,py-7),fill='cyan',width=2)
            draw.line((0,44,5,44),fill='red');draw.line((60,0,60,6),fill='red')
            # Each tick is one normalized pixel; one line/space step is four ticks.
            for j in range(-5,6):
                draw.line((117,44+4*j,120,44+4*j),fill='red')
            panel=Image.new('RGB',(127,108),'white');panel.paste(tile,(1,17))
            ImageDraw.Draw(panel).text((2,1),str(idx),fill='black')
            tiles.append((idx,panel))
            meta.append(dict(idx=idx,image=name,ref=r["ref"],cell=r["weak_cell"],strip=s,x=x,y=y,scale=scale,
                       cx=cx,cy=cy,dx=dx,dy=dy,local_mid=lm,local_space=sp,model_mid=mid+warp[x]/scale,left=left))
        out=cv2.resize(lines_view,None,fx=.48,fy=.48,interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(DEST/(name+"_lines.jpg")),out)
    write("geometry_proposals.csv",sorted(meta,key=lambda r:r["idx"]))
    tiles.sort(key=lambda v:v[0])
    for start in range(0,len(tiles),40):
        sheet=Image.new("RGB",(127*8,108*5),"white")
        for n,(_,tile) in enumerate(tiles[start:start+40]):
            sheet.paste(tile,(n%8*127,n//8*108))
        sheet.save(DEST/f"heads_{start+1:03}.png")


if __name__=="__main__":prepare()
