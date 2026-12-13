"""Counterfactual pitch decoding with fixed weak-peak/instance pairs and fixed duration."""
from collections import defaultdict,Counter
from itertools import product
from fractions import Fraction
import json
import cv2
import numpy as np
from prepare_pitch_audit import DEST,RAW,FIXED,read,write,local_lines
from staff_query_data import ROOT,OUT,CLEFS,LETTERS
from staff_query_model import DIM,CLEF_BASES,attrs_to_event
from rebuttal_metrics import xml_root


def xml_notes(path):
    root=xml_root(path)
    notes=[]
    for part in root.findall("part"):
        active={}
        key=0;divisions=1
        for measure in part.findall("measure"):
            pos=Fraction(0);last=pos
            changes=[];keys=[];batch=[]
            for order,el in enumerate(measure):
                if el.tag=="attributes":
                    divisions=int(el.findtext("divisions",divisions))
                    if el.find("key/fifths") is not None:keys.append((pos,order,int(el.findtext("key/fifths"))))
                    for c in el.findall("clef"):
                        sign=c.findtext("sign");line=int(c.findtext("line","2"));octave=int(c.findtext("clef-octave-change","0"))
                        changes.append((pos,order,int(c.get("number","1")),(sign,line,octave)))
                if el.tag in ("backup","forward"):
                    pos+=Fraction(int(el.findtext("duration","0")),divisions)*(1 if el.tag=="forward" else -1)
                if el.tag=="note":
                    onset=last if el.find("chord") is not None else pos
                    if el.find("chord") is None:
                        last=onset
                        pos+=Fraction(int(el.findtext("duration","0")),divisions)
                    if el.find("pitch") is not None or el.find("rest") is not None:
                        batch.append((order,onset,int(el.findtext("staff","1")),el))
            for order,onset,staff,el in batch:
                # Attributes at a musical time apply across voices, including a later serialized voice.
                opts=sorted((p,i,c) for p,i,s,c in changes if s==staff and p<=onset)
                c=opts[-1][2] if opts else active.get(staff)
                ks=sorted(k for k in keys if k[0]<=onset)
                fifths=ks[-1][2] if ks else key
                base=CLEFS[c[0]]-2*(c[1]-1)+7*c[2] if c and c[0] in CLEFS else None
                a=int(el.findtext("pitch/alter","0"))
                p=el.find("pitch")
                pitch="R" if p is None else f"{p.findtext('step')}{a}@{p.findtext('octave')}"
                notes.append(dict(gold_base=base,gold_alter=a,xml_pitch=pitch,clef=str(c),key=fifths,
                                  accidental=el.findtext("accidental",""),measure=measure.get("number")))
            for _,_,staff,c in sorted(changes):active[staff]=c
            if keys:key=sorted(keys)[-1][2]
    return notes


def spell(g,c,a):
    d=c+g
    expected=f"{LETTERS[d%7]}{a}@{d//7}"
    value,_=attrs_to_event([0,4,0,0,a+2,CLEF_BASES.index(c),0],80-4*g)
    assert value==expected
    return value


def factors(rows,domain):
    allrows=[];stats=[]
    for scope,subset in [("reviewed_notes",[r for r in rows if r["gold_pitch"]!="R" and r["g1"] is not None]),
                         ("all_notes_context_only",[r for r in rows if r["gold_pitch"]!="R"])]:
        for g,c,a in product(range(2),repeat=3):
            if scope=="all_notes_context_only" and g:continue
            configs=[("local" if g else "peak",g)]
            if g and not (c or a):configs.append(("center",2))
            for geom,gi in configs:
                counts=Counter()
                for r in subset:
                    pos=[r["g0"],r["g1"],r["g_center"]][gi]
                    val="R" if r["pred_rest"] else spell(pos,r["gold_base"] if c else r["pred_base"],r["gold_alter"] if a else r["pred_alter"])
                    old=r["old_pitch"]==r["gold_pitch"]; new=val==r["gold_pitch"]
                    dur=r["old_duration"]==r["gold_duration"]
                    for k,v in dict(pitch=int(new),complete=int(new and dur),pitch_gain=int(new and not old),pitch_loss=int(old and not new),
                                    joint_gain=int(dur and new and not old),joint_loss=int(dur and old and not new)).items():counts[k]+=v
                    allrows.append(dict(domain=domain,scope=scope,id=r["id"],geometry=geom,C=c,A=a,pitch=val,pitch_correct=int(new),complete=int(new and dur)))
                stats.append(dict(domain=domain,scope=scope,n=len(subset),geometry=geom,C=c,A=a,**counts))
    return stats,allrows


def target():
    fixed=read(FIXED); meta=read(DEST/"geometry_proposals.csv")
    review=(DEST/"visual_review.txt").read_text().splitlines()
    unclear={int(i) for l in review if l.startswith("unclear") for i in l.split()[1:]}
    adjusts={int(i):[float(x),float(y)] for l in review if l.startswith("adjust") for _,i,x,y in [l.split()]}
    result=[]; independent=[]
    for page in json.loads((ROOT/"outputs/score_cycle_ten/split.json").read_text())["test"][5:]:
        name=page["name"];notes=xml_notes(ROOT/page["reference"])
        gray=cv2.imread(str(ROOT/page["image"]),0)
        ink=np.maximum(cv2.GaussianBlur(gray,(0,0),9).astype(float)-gray,0)
        for r,m in zip(fixed,meta):
            if r["image"]!=name:continue
            idx=int(m["idx"]);s,t,rr,cc=map(int,r["weak_cell"].split("."))
            assert r["weak_cell"]==m["cell"] and r["ref"]==m["ref"]
            with np.load(RAW/name/f"staff_{s:02}.npz") as d:
                attrs=[int(d[k+"_logits"][t,:,rr,cc].argmax()) for k in DIM]
                x=int(m["x"]);y=4*rr
                assert int(d["starts"][t])+cc*4-32==x
                left,mid,scale=(float(d[k]) for k in ("left","mid","scale"))
                warp=d["vertical"]
                dx,dy=adjusts.get(idx,(0,0))
                hx=float(m["cx"])+(float(m["dx"])+dx)/scale
                hy=float(m["cy"])+(float(m["dy"])+dy)/scale
                nx=(hx-left)*scale
                model_mid=mid+np.interp(nx,np.arange(len(warp)),warp)/scale
                lm,sp=local_lines(ink,hx,model_mid,8/scale)
                assert abs((float(m["cy"])-mid)*scale+64-warp[x]-y)<1e-4
            old,dur=attrs_to_event(attrs,y)
            assert (old,str(dur))==(r["old_pitch"],r["old_duration"])
            note=notes[int(r["ref"])-1]
            assert note["xml_pitch"]==r["gold_pitch"]
            valid=idx not in unclear and r["gold_pitch"]!="R"
            g1=round(4+2*(lm-hy)/sp) if valid else None
            result.append(dict(id=idx,**r,**note,pred_rest=attrs[0],pred_alter=attrs[4]-2,pred_base=CLEF_BASES[attrs[5]],g0=round((80-y)/4),
                               g_center=round(4+(model_mid-hy)*scale/4) if valid else None,g1=g1,
                               center_x=hx if valid else None,center_y=hy if valid else None,local_mid=lm,local_space=sp,
                               staff=s,center_delta_spaces=(hy-float(m["cy"]))*scale/8 if valid else None))
            if name=="test_0017" and s==1 and valid:
                # Visible treble on line 2, five flats, no local accidental at the audited upper-staff notes.
                letter=LETTERS[(30+g1)%7]
                v=spell(g1,30,-int(letter in "BEADG"))
                independent.append(dict(id=idx,image=name,ref=r["ref"],visual_pitch=v,xml_pitch=r["gold_pitch"],agrees=v==r["gold_pitch"]))
    write("independent_conversion.csv",independent)
    return result


def source():
    from train_staff_weak import load,take,old_rows,joint
    from staff_query_weak import tokens
    d=load("hand","dev")
    w=take(d,(d["kind"]==0)&(d["state"]==2))
    t=w["target"].cpu().numpy();xy=w["xy"].cpu().numpy();old=old_rows(w).cpu().numpy()
    assert len(t)==31
    rows=[]
    for i,((x,y),a,b,v,o) in enumerate(zip(xy,t,old,tokens(t,xy),tokens(old,xy))):
        g0=int((80-int(y))/4);g1=g0-int(a[7])+2
        rows.append(dict(id=i+1,gold_pitch=v[0],gold_duration=v[1],old_pitch=o[0],old_duration=o[1],
                         pred_rest=int(b[0]),pred_alter=int(b[4])-2,pred_base=CLEF_BASES[b[5]],gold_base=CLEF_BASES[a[5]],
                         gold_alter=int(a[4])-2,g0=g0,g_center=g1,g1=g1,page=int(w["page"][i]),x=int(x),y=int(y)))
    return rows


if __name__=="__main__":
    target_rows=target(); source_rows=source()
    write("target_factors.csv",target_rows);write("source_factors.csv",source_rows)
    summary=[];pairs=[]
    for name,rows in [("target",target_rows),("source",source_rows)]:
        s,p=factors(rows,name)
        summary+=s;pairs+=p
    write("factorial.csv",summary);write("factorial_pairs.csv",pairs)
    for r in summary:
        if r["domain"]=="target":print(r)
