"""Plot paired OLiMPiC work-level differences with editable labels.

Run with Python and Matplotlib after both portable recount scripts. Put
audit_panel_alignment.py on PYTHONPATH for an independent layout audit.
The publication exports were made with the independent audit enabled.
"""
from collections import Counter,defaultdict
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
        "font.size":7.7,"axes.spines.right":False,"axes.spines.top":False,
        "axes.spines.left":False,"axes.spines.bottom":True,"axes.linewidth":.65,
        "axes.edgecolor":"#86919c","axes.labelcolor":"#253345","axes.labelsize":8,
        "axes.labelpad":5,"xtick.labelsize":7,"xtick.color":"#39495C","ytick.color":"#273B50",
        "legend.frameon":False,"pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"eventnet-rests"})
SLATE="#53657C"
TEAL="#006A68"
RUST="#AD592C"
MUTED="#D2DBE2"
INK="#162B42"
ARMS=("grammar","dual")
STUDIES=(("source","vsm4","original","0 pages","Original"),
         ("source","vsm4","repaired","0 pages","Source"),
         ("mixed5","vsm","original","5 pages","Original"),
         ("mixed5","vsm","repaired","5 pages","Target"),
         ("mixed5","vsm","joint","5 pages","Both"))


def read(name):
    return json.loads(gzip.decompress((ROOT/name).read_bytes()))


def score(row):
    return 200*row["matches"]/(row["reference"]+row["predicted"])


def source_data():
    old,extra=read("page_counts.json.gz"),read("rest_counts.json.gz")
    refs=old["references"]
    fields=json.loads((ROOT/"rest_protocol.json").read_bytes())["columns"]
    runs={}
    for cell in old["cells"]:
        if cell["split"]!="test":
            continue
        m=cell["meta"]
        if m["arm"] not in ARMS or m["correction"]!="none" or m["source_systems"]!=480:
            continue
        if (m["shots"],m["training"],m["setting"]) not in ((0,"source","vsm4"),(5,"source_replay","vsm")):
            continue
        recipe="source" if not m["shots"] else "mixed5"
        key=(recipe,m["setting"],"original",m["arm"])
        assert key not in runs
        runs[key]={p:Counter(reference=r,predicted=x,matches=y) for p,_,r,x,y,*rest in cell["pages"]}
    for cell in extra["cells"]:
        split,method,arm,view=cell["key"]
        if split!="test" or arm not in ARMS:
            continue
        if (method,view) not in (("source","vsm4"),("mixed5","vsm"),("joint5","vsm")):
            continue
        key=("mixed5" if method=="joint5" else method,view,"joint" if method=="joint5" else "repaired",arm)
        assert key not in runs
        runs[key]={p:Counter({k:values[fields.index(k)] for k in ("matches","reference","predicted")})
                   for p,*values in cell["pages"]}
    assert len(runs)==10
    with (ROOT/"rest_repair.csv").open(encoding="utf-8-sig",newline="") as f:
        table={(r["panel"],r["recipe"],r["setting"],r["labels"],r["arm"]):r for r in csv.DictReader(f)}
    return runs,refs,table


def aggregate(runs,refs,table,panel):
    result,source=[],[]
    for recipe,view,policy,shots,labels in STUDIES:
        works=defaultdict(lambda:defaultdict(Counter))
        values=[]
        for a in ARMS:
            counts=runs[recipe,view,policy,a]
            assert len(counts)==407
            for p,c in counts.items():
                if panel=="test" or refs[p][0]=="main":
                    works[refs[p][1]][a].update(c)
            total=sum((v[a] for v in works.values()),Counter())
            assert total["reference"]==(95369 if panel=="test" else 1798)
            f=score(total)
            if table:
                assert abs(f-float(table[panel,recipe,view,policy,a]["event_f1"]))<1e-9
            values.append(f)
        assert len(works)==(100 if panel=="test" else 8)
        differences=[]
        for name,w in sorted(works.items()):
            x,y=[score(w[a]) for a in ARMS]
            differences.append(y-x)
            source.append(dict(panel=panel,recipe=recipe,view=view,labels=policy,work=name,
                               cnn=x,dual=y,delta=y-x,**{a+"_"+k:w[a][k] for a in ARMS
                                for k in ("reference","predicted","matches")}))
        result.append((shots,labels,*values,differences))
    return result,source


def stack(values,xrange,ptwidth):
    # Keep each horizontal coordinate exact. Separate neighbors vertically.
    occupied=[]
    placed=[]
    step=xrange*2.15/ptwidth
    for v in sorted(values):
        for n in range(100):
            lane=((n+1)//2)*(1 if n%2 else -1)
            if all(abs(other-v)>step or lane!=y for other,y in occupied):
                placed.append((v,lane))
                occupied.append((v,lane))
                break
        else:
            raise ValueError("Crowded plot")
    return placed


def layout(fig,axes,target,strict):
    fig.canvas.draw()
    rectangles=[a.get_window_extent().transformed(fig.dpi_scale_trans.inverted()).bounds for a in axes]
    assert all(abs(rectangles[0][j]-rectangles[1][j])*72<.1 for j in (1,2,3))
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    except ImportError:
        if strict:
            raise
        print("External layout audit unavailable. Checked equal widths, heights and baselines locally.")
        return
    require_matplotlib_panel_alignment(fig,json_out=str(target)+".alignment.json",strict=True,
                                       tolerance_pt=1.5,gutter_tolerance_pt=1.5)


def draw(data,panel,strict=False):
    n=100 if panel=="test" else 8
    name="OLiMPiC_407" if panel=="test" else "OLiMPiC_10"
    dest=HERE/name
    width,height=160/25.4,85/25.4
    fig,(a,b)=plt.subplots(1,2,figsize=(width,height))
    fig.subplots_adjust(left=.215,right=.903,bottom=.172,top=.78,wspace=.266)
    ticks=[4.45,3.45,2.12,1.12,.12]
    for axis,letter,title in ((a,"a","Event recognition"),(b,"b","Paired differences by work")):
        axis.set_ylim(-.39,4.97)
        axis.set_yticks([])
        axis.tick_params(axis="x",length=2.6,width=.6,pad=3)
        axis.axhline(2.785,color=MUTED,lw=.7,zorder=0)
        axis.text(0,1.235,letter,va="baseline",ha="left",fontsize=10,color=INK,weight="bold",
                  transform=axis.transAxes)
        axis.text(.085,1.235,title,va="baseline",ha="left",fontsize=8.4,color=INK,weight="bold",
                  transform=axis.transAxes)
    handles=[Line2D([],[],marker="s",mec=SLATE,mew=1.05,mfc="white",ms=4.5,ls="none"),
             Line2D([],[],marker="o",mec=TEAL,mfc=TEAL,ms=5,ls="none")]
    a.legend(handles,["CNN","Dual readout"],loc="center left",bbox_to_anchor=(-.01,1.106),
             ncol=2,borderaxespad=0,columnspacing=1.2,handletextpad=.35,handlelength=1.2,fontsize=7.4)
    b.text(0,1.10,f"Each dot is one of {n} works",transform=b.transAxes,ha="left",va="center",
           fontsize=7.3,color=SLATE)
    for x,title in [(.013,"Target"),(.11,"Rest labels")]:
        fig.text(x,.842,title,va="center",ha="left",color=SLATE,weight="bold",fontsize=7.2)
    fig.text(.954,.842,"W / T / L",va="center",ha="center",color=SLATE,weight="bold",fontsize=7.2)
    a.set_xlim((51,69) if panel=="test" else (56,75))
    a.set_xticks([52,56,60,64,68] if panel=="test" else [56,60,64,68,72])
    a.set_xlabel("Event F1")
    b.set_xlabel("Event F1 difference (dual − CNN)")
    limits=[v for *_,items in data for v in items]
    low=math.floor((min(limits)-.5)/5)*5
    high=math.ceil((max(limits)+.5)/5)*5
    b.set_xlim(low,high)
    b.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True,steps=[1,2,2.5,5,10]))
    b.axvline(0,color="#8A9BAA",lw=.75,ls=(0,(2,2)),zorder=0)
    layers=[stack(values,high-low,b.get_position().width*fig.get_figwidth()*72) for *_,values in data]
    max_lane=max(abs(y) for group in layers for _,y in group)
    spacing=min(.092,.405/max(1,max_lane))
    size=min(2.18,spacing*146/5.36*.95) if panel=="test" else 3.35
    print(name,"axis",low,high,"marker diameter",round(size,3),"lanes",max_lane)
    for row,yy,placed in zip(data,ticks,layers,strict=True):
        shots,labels,cnn,dual,values=row
        ypos=a.get_position().y0+(yy+.39)/5.36*a.get_position().height
        fig.text(.013,ypos,shots,ha="left",va="center",fontsize=7.5,color=INK)
        fig.text(.11,ypos,labels,ha="left",va="center",fontsize=7.5,color=INK)
        stagger=.096 if abs(cnn-dual)<.95 else 0
        a.plot([cnn,dual],[yy-stagger,yy+stagger],lw=1.3,color="#92B6BC",zorder=1)
        a.plot(cnn,yy-stagger,marker="s",mec=SLATE,mew=1,mfc="white",ms=4.4,zorder=2)
        a.plot(dual,yy+stagger,marker="o",mec=TEAL,mfc=TEAL,ms=4.6,zorder=3)
        left=cnn<=dual
        for val,side,color in ((cnn,-1 if left else 1,SLATE),(dual,1 if left else -1,TEAL)):
            offset=stagger if color==TEAL else -stagger
            a.annotate(f"{val:.2f}",(val,yy+offset),xytext=(side*5,0),textcoords="offset points",
                       ha="left" if side>0 else "right",va="center",fontsize=7.3,color=color,
                       weight="bold" if color==TEAL else "normal")
        b.scatter([x for x,lane in placed],[yy+spacing*lane for x,lane in placed],
                  c=[TEAL if x>0 else RUST if x<0 else SLATE for x,lane in placed],
                  s=size**2,linewidths=0,clip_on=False)
        w=sum(x>0 for x in values)
        t=sum(x==0 for x in values)
        fig.text(.954,ypos,f"{w} / {t} / {n-w-t}",ha="center",va="center",fontsize=7.1,color=INK)
    layout(fig,[a,b],dest,strict)
    fig.savefig(dest.with_suffix(".pdf"),metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(dest.with_suffix(".svg"),metadata={"Date":None})
    fig.savefig(dest.with_suffix(".png"),dpi=600)
    plt.close(fig)


def main(strict=False):
    datasets=source_data()
    all_work=[]
    for panel in ("main","test"):
        data,raw=aggregate(*datasets,panel)
        draw(data,panel,strict)
        all_work.extend(raw)
    assert len(all_work)==540
    with (HERE/"work_differences.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=all_work[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_work)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strict",action="store_true",help="Require the independent render-time alignment auditor")
    main(p.parse_args().strict)
