"""Test relative staff position on geometrically annotated heads, holding matches fixed."""
import json
import re
from collections import Counter,defaultdict
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.distance import cdist
from evaluate_all_local import ROOT,DEST
from score_cycle_evaluate import write_csv
from staff_query_data import strips
from staff_query_hand import read_page
from staff_query_model import attrs_to_event,CLEF_BASES

LETTERS="CDEFGAB"


def annotated_heads(row):
    path=ROOT/row["reference"]
    if row["format"]=="symbols":
        objects=json.loads(path.read_bytes())
        heads=[]
        for j,obj in enumerate(objects):
            if obj["label"].startswith("notehead"):
                val=re.search(r"rel_position:(-?\d+);",obj["comments"])
                if val:
                    x,y,X,Y=obj["bbox"]
                    heads.append((j,(x+X)/2,(y+Y)/2,4+int(val[1]),None))
        return heads
    heads=[]
    for _,_,im,labels,(x0,ym,scale,_) in read_page(path,with_geometry=True):
        for x,y,r,t,d,q,a,base,key,grace in labels:
            if r:continue
            p,dur=attrs_to_event([r,t,d,q,a,CLEF_BASES.index(base),grace],y)
            heads.append((len(heads),float(x/scale+x0),float((y-64)/scale+ym),round((80-y)/4),
                          (p,str(dur),int(key))))
    return heads


def run():
    rows=json.loads((DEST/"manifest.json").read_bytes())
    pairs=[]
    allheads=Counter()
    for r in rows:
        if r["format"] not in ("symbols","muscima"):continue
        group=r["dataset"],r["split"]
        data=json.loads((DEST/"predictions"/r["dataset"]/(r["sample"]+".json")).read_bytes())
        path=ROOT/r["image"]
        scan=np.percentile(cv2.imread(str(path),0),75)<245
        sections=strips(path,True,scan,True)
        heads=annotated_heads(r)
        allheads[group]+=len(heads)
        if not sections:continue
        bystaff=defaultdict(list)
        for idx,x,y,g,gold in heads:
            s=min(range(len(sections)),key=lambda k:abs(y-sections[k][1][1]))
            left,mid,scale,warp=sections[s][1]
            xx=(x-left)*scale
            yy=(y-mid)*scale+64-(0 if warp is None else np.interp(xx,np.arange(len(warp)),warp))
            bystaff[s+1].append((idx,xx,yy,g,gold))
        for staff,hs in bystaff.items():
            ev=[(i,e) for i,e in enumerate(data["events"]) if e[0]==staff]
            if not ev:continue
            d=cdist([(e[1],e[2]) for _,e in ev],[(h[1],h[2]) for h in hs])
            for i,j in enumerate(d.argmin(1)):
                v=d[i,j]
                if v>6 or d[:,j].argmin()!=i:continue
                if np.min(np.delete(d[i],j),initial=np.inf)-v<.5 or np.min(np.delete(d[:,j],i),initial=np.inf)-v<.5:continue
                ci,e=ev[i];idx,x,y,g,gold=hs[j]
                current=round((80-e[2])/4)
                p=e[4]
                rec=dict(dataset=group[0],split=group[1],sample=r["sample"],candidate=ci,reference=idx,
                         dist=round(float(v),5),pred_grid=current,center_grid=round((80-y)/4),reference_grid=g,pred_pitch=p)
                if gold:
                    gp,dur,key=gold
                    if p=="R":
                        by_grid=by_alter=both=p
                    else:
                        dia=int(p.split("@")[1])*7+LETTERS.index(p[0])+g-current
                        by_grid=f"{LETTERS[dia%7]}{p[1:p.index('@')]}@{dia//7}"
                        by_alter=p[0]+gp[1:gp.index("@")]+p[p.index("@"):]
                        both=by_grid[0]+gp[1:gp.index("@")]+by_grid[by_grid.index("@"):]
                    rec.update(gold_pitch=gp,gold_duration=dur,pred_duration=e[6],key_ok=int(key==data["headers"][staff-1]),
                               B=by_grid,C_effective=by_alter,E_effective=both)
                pairs.append(rec)
    fields=dict.fromkeys(k for r in pairs for k in r)
    write_csv(DEST/"geometric_pairs.csv",[{k:r.get(k,"") for k in fields} for r in pairs])
    summary=[]
    for group,n in allheads.items():
        s=[r for r in pairs if (r["dataset"],r["split"])==group]
        for cond,group_rows in [("all_pairs",s),("tight",[r for r in s if r["dist"]<=4])]+([("key_correct",[r for r in s if r["key_ok"]])] if group[0]=="MUSCIMA++" else []):
            summary.append(dict(dataset=group[0],split=group[1],scope=cond,reference_heads=n,paired=len(group_rows),
                        grid_correct=sum(r["pred_grid"]==r["reference_grid"] for r in group_rows),
                        center_grid_correct=sum(r["center_grid"]==r["reference_grid"] for r in group_rows),
                        **({m+"_pitch_gain":sum(r[m]==r["gold_pitch"] and r["pred_pitch"]!=r["gold_pitch"] for r in group_rows)
                            for m in ("B","C_effective","E_effective")} if group[0]=="MUSCIMA++" else {}),
                        **({m+"_pitch_loss":sum(r[m]!=r["gold_pitch"] and r["pred_pitch"]==r["gold_pitch"] for r in group_rows)
                            for m in ("B","C_effective","E_effective")} if group[0]=="MUSCIMA++" else {}),
                        D_joint_gain=sum(r["pred_pitch"]==r["gold_pitch"] and r["pred_duration"]!=r["gold_duration"] for r in group_rows) if group[0]=="MUSCIMA++" else ""))
    fields=dict.fromkeys(k for r in summary for k in r)
    write_csv(DEST/"geometric_summary.csv",[{k:r.get(k,"") for k in fields} for r in summary])
    print(summary,flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    run()
