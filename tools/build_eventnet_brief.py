"""Build the local one-page English result sheet and an ACL-width table.

Release mode only accepts complete, recounted evidence. --layout-proof renders
a visibly marked proof in the output scratch directory before controls finish.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"acl_release/results/eventnet_improvement"
SCRATCH = ROOT/"outputs/acl_transfer/eventnet_dual/display_check"
ARMS = {"grammar":"Original CNN", "grammar_modern":"ConvNeXt-lite",
        "shared":"Mean before attention", "late_mean":"Mean after attention",
        "swap":"Reversed roles", "dual":"Pitch / duration split"}
WIDTH,HEIGHT = A4
INK="#112942"
TEAL="#00665E"
RUST="#A34B27"
BLUE="#314E91"
RULE="#C9D8DF"
GRAY="#486079"


def read(name):
    with (BASE/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def choose(name,**match):
    return [r for r in read(name) if all(r[k]==str(v) for k,v in match.items())]


def one(name,**match):
    record, = choose(name,**match)
    return record


def fmt(r,field="event_f1"):
    return f"{float(r[field]):.2f}" if r else "-"


def records(proof):
    if not proof:
        sys.path.insert(0,str(BASE))
        import recount_routing
        recount_routing.run()
    table={}
    for a in ARMS:
        for p in ("main","test","dev"):
            for k in ((5,) if p=="dev" else (0,5)):
                view = "vsm" if k else "vsm4"
                if proof:
                    if a in ("late_mean","swap"):
                        table[a,k,p] = None
                        continue
                    r=one("rest_repair",recipe="mixed5" if k else "source",setting=view,
                          panel=p,labels="joint" if k else "repaired",arm=a)
                else:
                    r=one("routing",recipe="joint5" if k else "source",setting=view,panel=p,arm=a)
                table[a,k,p]=r
    return table


def latex(table):
    header=r"""% Insert in a two-column document with \usepackage{booktabs}.
% One single run per model. The fixed pages are included in the full test.
\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrr rrrrr@{}}
\toprule
 & \multicolumn{2}{c}{No target labels}
 & \multicolumn{5}{c}{Five labeled target pages}\\
\cmidrule(lr){2-3}\cmidrule(l){4-8}
Readout & Fixed & Full & Fixed & Full & Dev & Notes & Rests\\
\midrule"""
    parts=[header]
    for a,name in ARMS.items():
        if a=="late_mean":
            parts.append(r"\addlinespace[2pt]")
        if a=="dual":
            name=r"\textit{"+name+"}"
        values=[fmt(table[a,k,p]) for k,p in ((0,"main"),(0,"test"),(5,"main"),(5,"test"),(5,"dev"))]
        values += [fmt(table[a,5,"test"],f) for f in ("note_f1","rest_f1")]
        parts.append(" & ".join([name,*values])+r" \\")
    parts.append(r"""\bottomrule
\end{tabular*}
\caption{Event F1 on synthetic OLiMPiC scores. Fixed denotes ten pages from eight works.
The full test contains these pages and totals 407 pages from 100 works. Dev covers
375 pages from 100 other works. Notes and Rests give full-test F1 for the two event types.
All models use 480 source examples and recovered training positions for rests.
Zero-target models use four shifted views. Five-page adaptation uses 14 target systems,
source replay and one view. The final three rows use the same 393,050 trainable parameters
and two calls to the same event attention module. Each condition uses one trained model.}
\label{tab:eventnet-readout}
\end{table*}""")
    return "\n".join(parts)+"\n"


def fonts():
    font_dir = Path("C:/Windows/Fonts")
    for name,filename in (("Body","calibri.ttf"),("Bold","calibrib.ttf"),("Title","georgiab.ttf")):
        pdfmetrics.registerFont(TTFont(name,str(font_dir/filename)))


def report(table, dest, proof):
    fonts()
    c=canvas.Canvas(str(dest),pagesize=A4,invariant=1,pageCompression=1)
    c.setTitle("Reading pitch and duration separately")
    c.setAuthor("EventNet experiments")
    c.setSubject("Matched readout comparisons on synthetic OLiMPiC scores")
    left,right=37,WIDTH-37
    def txt(x,y,s,size=10,font="Body",color=INK,align="left"):
        w=pdfmetrics.stringWidth(s,font,size)
        start=x-{"right":w,"center":w/2,"left":0}[align]
        assert left-1<=start and start+w<=right+1, (s,start,w)
        c.setFillColor(colors.HexColor(color))
        c.setFont(font,size)
        c.drawString(start,HEIGHT-y,s)
        return start+w
    def para(x,y,s,w,stop,size=10.2,leading=13.0,color=GRAY):
        lines=simpleSplit(s,"Body",size,w)
        assert (y+leading*(len(lines)-1))<=stop, (s,lines,stop)
        for i,v in enumerate(lines):
            txt(x,y+i*leading,v,size,"Body",color)
    def line(top,col=RULE,lw=.65,start=left,end=right):
        c.setStrokeColor(colors.HexColor(col))
        c.setLineWidth(lw)
        c.line(start,HEIGHT-top,end,HEIGHT-top)
    def rect(x,top,w,h,color):
        c.setFillColor(colors.HexColor(color))
        c.rect(x,HEIGHT-top-h,w,h,stroke=0,fill=1)
    def number(y,num,title):
        txt(left,y,num,10,"Bold",TEAL)
        txt(left+24,y,title,13.8,"Bold")
    def label(x,y,t,align="left"):
        txt(x,y,t,8.6,"Bold",GRAY,align)

    stats = one("rest_paired",arm="dual",panel="test",labels="joint",recipe="mixed5",
                baseline_arm="grammar",setting="vsm")
    five = table["dual",5,"test"]
    baseline = table["grammar",5,"test"]
    assert int(five["matches"])-int(baseline["matches"])==int(stats["delta_matches"])
    left_score,right_score=fmt(baseline),fmt(five)
    gap=fmt(stats,"delta_event_f1")
    line(29,TEAL,2.4,left,left+80)
    line(29,INK,2.4,left+80,right)
    txt(left,46,"EVENTNET    /    EXPERIMENT NOTE",9.4,"Bold",TEAL)
    txt(right,46,"LAYOUT PROOF   /   INCOMPLETE" if proof else "OLiMPiC    /    SYNTHETIC SCORES",9.4,"Bold",GRAY,"right")
    txt(left,82,"Reading pitch and duration separately",22.8,"Title")
    para(left,106,f"With five labeled target pages, the split readout raised full-test Event F1 from {left_score} to {right_score} "
         f"(+{gap} points). It beat the original CNN on {stats['work_wins']} of 100 works. Both used the same training images and rest labels.",
         right-left,124,11.8,15,INK)

    number(158,"01","Which readout works best with five target pages?")
    para(left,177,"One ConvNeXt-style branch locates events and reads pitch and rest status. A CNN reads duration attributes at the "
         "same positions. The last three variants share the same initial weights and apply attention twice, once per branch.",
         right-left,193)
    rect(left,205,right-left,25,"#EAF1F6")
    columns=[left+8,233,284,337,393,450,502,right-8]
    for i,(x,t) in enumerate(zip(columns,["Readout","Params","Fixed","Full","Dev","Notes","Rests","SER"],strict=True)):
        label(x,221,t,"left" if i==0 else "right")
    for n,(a,name) in enumerate(ARMS.items()):
        y=230+n*21
        if a=="dual":
            rect(left,y,right-left,21,"#E3F3EE")
        if n==3:
            line(y,"#8DA6B0",.9)
        full=table[a,5,"test"]
        values=[name,{"grammar":"357,442","grammar_modern":"380,794"}.get(a,"393,050"),
                fmt(table[a,5,"main"]),fmt(full),fmt(table[a,5,"dev"]),
                fmt(full,"note_f1"),fmt(full,"rest_f1"),fmt(full,"ser")]
        end=0
        for i,(x,t) in enumerate(zip(columns,values,strict=True)):
            font="Bold" if a=="dual" else "Body"
            align="left" if i==0 else "right"
            if i>0:
                assert x-pdfmetrics.stringWidth(t,font,10.1)>end+5,(x,t)
            end=txt(x,y+14,t,10.1,font,TEAL if a=="dual" else INK,align)
    line(356)
    para(left,371,"Fixed, Full and Dev report pooled Event F1 on 10, 407 and 375 pages. Full includes Fixed. Notes, Rests and "
         "LMX sequence error rate (SER) use the full test. Higher F1 and lower SER are better. Parameter counts exclude frozen DINOv2.",
         right-left,386,9.15,11.6)

    number(416,"02","How consistent is the gain over the CNN?")
    values=sorted(float(x["delta"]) for x in read("figure/work_differences")
                  if x["panel"]=="test" and x["labels"]=="joint" and x["view"]=="vsm")
    assert len(values)==100 and sum(x>0 for x in values)==int(stats["work_wins"])
    assert min(values)>-4 and max(values)<12.1
    step=(right-left-32)/100
    label(left,435,"Event F1 difference per work, sorted from lowest to highest")
    txt(right,435,f"{sum(x>0 for x in values)} wins   /   {sum(x<0 for x in values)} losses",9.4,"Bold",TEAL,"right")
    for tick in (-4,0,4,8,12):
        top=501-tick*4.55
        line(top,"#94AAB6" if tick==0 else "#DDE7EA",.7 if tick==0 else .4,left+28,right)
        txt(left+21,top+2.6,str(tick),8.5,"Body",GRAY,"right")
    for i,v in enumerate(values):
        rect(left+30+step*i,501-max(v,0)*4.55,step*.77,abs(v)*4.55,TEAL if v>0 else RUST)
    fp=-int(stats["delta_predicted"])+int(stats["delta_matches"])
    n=int(stats["delta_matches_note"])
    r=-int(stats["delta_matches_rest"])
    m=int(stats["delta_matches"])
    assert m==n-r
    para(left,540,f"The split readout matched {n:,} more pitched notes and {r:,} fewer rests, for a net gain of {m:,} correct events. "
         f"It made {fp:,} fewer unmatched predictions. The fixed sample contains eight works, all of which improved.",
         right-left,555)

    number(589,"03","Where does the advantage end?")
    other=one("rest_zeus",recipe="mixed5",setting="vsm",labels="joint",rule="all")
    assert fmt(other,"dual_f1")==right_score and fmt(other,"dual_ser")==fmt(five,"ser")
    para(left,608,"On the same 407 test pages, the split readout scored "
         f"{right_score} in Event F1 versus {fmt(other,'zeus_f1')} for Zeus-GrandStaff after output-layer tuning on the same 14 systems. "
         f"Zeus had lower sequence error ({fmt(other,'zeus_ser')}% vs. {fmt(five,'ser')}%). "
         "Event F1 ignores order, voices and barlines.",
         right-left,637)
    fifty=[one("rest_repair",arm=a,panel="test",labels="repaired",recipe="target50",setting=v)
           for v in ("hvsm4","context") for a in ("dual","grammar")]
    para(left,657,f"With 50 target pages and four views, the split readout trailed the CNN ({fmt(fifty[0])} vs. {fmt(fifty[1])}). "
         f"Applying the same rhythm correction to both reversed their order ({fmt(fifty[2])} vs. {fmt(fifty[3])}). "
         "This separate protocol recovered rest labels only on the target pages.",right-left,686)

    line(702,INK,.9)
    txt(left,720,"Protocol and scope",10.3,"Bold",INK)
    para(left,736,"The five-page comparison used 480 source examples, 1,200 source updates and 120 adaptation updates with 18 source "
         "and six target tiles per batch. We recovered 910 source and 46 target rest positions from existing training material. "
         "All six models used one view, the same target header bank and one training run per condition.",right-left,764,9.55,12)
    para(left,779,"The full test comprises 1,493 systems from 100 works with 95,369 events. Matching requires the same pitch or rest and exact "
         "duration within a system. These exploratory comparisons use previously examined panels. The development works are disjoint from test works.",
         right-left,805,9.55,12)
    line(813,RULE,.65)
    label(left,827,"EVIDENCE    /    routing.csv     rest_paired.csv     rest_zeus.csv     figure/work_differences.csv")
    label(right,827,"1  /  1","right")
    c.showPage()
    c.save()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layout-proof",action="store_true")
    mode=p.parse_args().layout_proof
    table=records(mode)
    dest=SCRATCH if mode else BASE
    dest.mkdir(parents=True,exist_ok=True)
    report(table,dest/"EventNet_brief.pdf",mode)
    (dest/"eventnet_table.tex").write_text(latex(table),encoding="utf-8",newline="\n")
    print("Proof" if mode else "Final brief",dest)


if __name__=="__main__":
    main()
