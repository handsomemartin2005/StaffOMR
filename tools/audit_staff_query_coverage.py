"""Replay and audit the frozen staff-query on the ten original images only."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from rebuttal_metrics import xml_root, musicxml_element_events
from staff_query_data import ROOT, OUT, CLEFS, LETTERS, strips
from staff_query_evaluate import Transcriber
from staff_query_model import DIM, attrs_to_event


DEST = OUT / "coverage_audit"
STAGES = ("kept", "high_nonpeak", "low_peak", "low_nonpeak")
INPUTS = ROOT / "outputs/score_cycle_ten/split.json"


def write_table(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (DEST / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def replay(rows):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = Transcriber()
    for row in rows:
        image = ROOT / row["image"]
        assert hashlib.sha256(image.read_bytes()).hexdigest() == row["image_sha256"]
        result = model.predict(image, trace_dir=DEST/"raw"/row["name"])
        saved = OUT/"final/predictions/ten"/(row["name"]+".json")
        if result != json.loads(saved.read_text()):
            raise ValueError(f"Baseline replay changed on {image}")


def manual_groups():
    output = {}
    for line in (DEST/"scan_anchors.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            image, part, measure, staff, voice, strip, *coords = line.split()
            output["test_"+image, part, measure, staff, voice] = int(strip), coords
    return output


def references(row, views, manual):
    root = xml_root(ROOT/row["reference"])
    refs = []
    grouped = defaultdict(list)
    for part in root.findall("part"):
        widths = [float(m.get("width", 0)) for m in part.findall("measure")]
        origin = 0
        clefs = {}
        divisions = 1
        for measure, width in zip(part.findall("measure"), widths):
            for el in measure:
                if el.tag == "attributes":
                    divisions = int(el.findtext("divisions", divisions))
                    for c in el.findall("clef"):
                        if c.findtext("sign") in CLEFS:
                            clefs[c.get("number","1")] = CLEFS[c.findtext("sign")]-2*(int(c.findtext("line","2"))-1)+7*int(c.findtext("clef-octave-change","0"))
                if el.tag != "note":
                    continue
                p = el.find("pitch")
                if p is None and el.find("rest") is None:
                    continue
                staff = el.findtext("staff","1")
                voice = el.findtext("voice","1")
                pitch = "R" if p is None else f"{p.findtext('step')}{p.findtext('alter','0')}@{p.findtext('octave')}"
                y = None if p is None or staff not in clefs else 80-4*(int(p.findtext("octave"))*7+LETTERS.index(p.findtext("step"))-clefs[staff])
                r = dict(image=row["name"],domain=row["domain"],ref_id=len(refs)+1,part=part.get("id"),
                         measure=measure.get("number"),xml_staff=staff,voice=voice,pitch=pitch,
                         duration=str(Fraction(int(el.findtext("duration","0")),divisions)),strip=None,x=None,y=None,
                         provenance="hidden" if el.get("print-object")=="no" else "unlocated")
                refs.append(r)
                if r["provenance"]=="hidden":
                    continue
                if row["domain"]=="olimpic" and el.get("default-x") is not None and sum(widths)>0 and y is not None:
                    s=int(staff)
                    x=(origin+float(el.get("default-x")))/sum(widths)*(views[s-1][0].shape[1]-1)+4.48
                    r.update(strip=s,x=round(x,3),y=y,provenance="xml_layout")
                key=row["name"],part.get("id"),measure.get("number"),staff,voice
                if key in manual:
                    if el.find("chord") is None:
                        grouped[key].append([])
                    grouped[key][-1].append((r,y))
            origin += width
    for key, chords in grouped.items():
        strip, coords = manual[key]
        if len(coords)!=len(chords):
            raise ValueError((key,len(coords),len(chords)))
        for chord, pos in zip(chords,coords):
            if pos=="-":
                continue
            x, *override = pos.split(":")
            for r,y in chord:
                center_y = int(override[0]) if override else y
                assert center_y is not None
                r.update(strip=strip,x=int(x),y=center_y,provenance="scan_ruler")
    for r in refs:
        if r["strip"] is None:
            continue
        _,(left,mid,scale,vertical)=views[r["strip"]-1]
        shift=0 if vertical is None else np.interp(r["x"],np.arange(len(vertical)),vertical)
        r.update(source_x=r["x"]/scale+left,source_y=(r["y"]+shift-64)/scale+mid,scale=float(scale))
    scored=musicxml_element_events(root,implicit_rest=False)
    assert [(r["pitch"],r["duration"]) for r in refs] == [(e.pitch,str(e.duration)) for e in scored]
    return refs


def read_cells(row):
    cells=[]
    counts=Counter()
    for path in sorted((DEST/"raw"/row["name"]).glob("staff_*.npz")):
        with np.load(path) as d:
            conf=d["confidence"]
            peak=d["local_peak"]
            threshold=float(d["threshold"])
            t,y,c=np.indices(conf.shape)
            x=d["starts"][t]+4*c-32
            valid=(c>=8)&(c<conf.shape[2]-8)&(x>=0)&(x<int(d["width"]))
            counts["tile_cells"]+=conf.size
            counts["valid_cells"]+=int(valid.sum())
            counts["peaks"]+=int((valid&peak).sum())
            counts["peaks_over_floor"]+=int((valid&peak&(conf>.06)).sum())
            counts["over_floor"]+=int((valid&(conf>.06)).sum())
            decoded=np.stack([d[k+"_logits"].argmax(1) for k in DIM],axis=-1)
            strip=int(d["staff"])
            for i,j,k in zip(*np.where(valid&(conf>.06))):
                xx,yy=int(x[i,j,k]),4*int(j)
                is_peak=bool(peak[i,j,k])
                high=conf[i,j,k]>=threshold
                stage=("kept" if high else "low_peak") if is_peak else ("high_nonpeak" if high else "low_nonpeak")
                pp,dd=attrs_to_event(decoded[i,j,k],yy)
                cells.append(dict(cell=f"{strip}.{i}.{j}.{k}",strip=strip,x=xx,y=yy,score=float(conf[i,j,k]),
                                  source_x=xx/float(d["scale"])+float(d["left"]),
                                  source_y=(yy+float(d["vertical"][xx])-64)/float(d["scale"])+float(d["mid"]),
                                  pitch=pp,duration=str(dd),stage=stage))
    return cells,counts,threshold


def match(refs,cells,dx,dy):
    # Preserve higher-stage matches. Within a stage maximize cardinality, then minimize scaled distance.
    # Exact pitch and duration are checked only after assignment.
    located=[r for r in refs if r["x"] is not None]
    outcomes={}; owners={}; near=defaultdict(list)
    for stage in STAGES:
        for staff in {r["strip"] for r in located}:
            rr=[r for r in located if r["strip"]==staff and r["ref_id"] not in outcomes]
            cc=[c for c in cells if c["strip"]==staff and c["stage"]==stage]
            if not rr or not cc:
                continue
            gx,gy=np.array([(r["x"],r["y"]) for r in rr]).T
            px,py=np.array([(c["x"],c["y"]) for c in cc]).T
            ax=np.abs(gx[:,None]-px)/dx
            ay=np.abs(gy[:,None]-py)/dy
            allowed=(ax<=1)&(ay<=1)
            valid=np.flatnonzero(allowed.any(axis=0))
            if not len(valid):
                continue
            for i,r in enumerate(rr):
                near[r["ref_id"]].extend(cc[j]["cell"] for j in np.flatnonzero(allowed[i]))
            dist=np.where(allowed[:,valid],np.hypot(ax[:,valid],ay[:,valid]),1.e6)
            large=10*(len(rr)+1)
            cost=np.column_stack((dist,np.full((len(rr),len(rr)),large)))
            for i,j in zip(*linear_sum_assignment(cost)):
                if j>=len(valid):
                    continue
                r,c=rr[i],cc[valid[j]]
                assert allowed[i,valid[j]]
                same=(r["pitch"],r["duration"])==(c["pitch"],c["duration"])
                label=("correct" if same else "C_decode") if stage=="kept" else "B_"+stage
                outcomes[r["ref_id"]]=(label,c)
                owners[c["cell"]]=r["ref_id"]
        if stage=="kept":
            rr=[r for r in located if r["ref_id"] not in outcomes]
            cc=[c for c in cells if c["stage"]=="kept" and c["cell"] not in owners]
            if rr and cc:
                ax=np.array([[abs(c["source_x"]-r["source_x"])*r["scale"]/dx for c in cc] for r in rr])
                ay=np.array([[abs(c["source_y"]-r["source_y"])*r["scale"]/dy for c in cc] for r in rr])
                other=np.array([[c["strip"]!=r["strip"] for c in cc] for r in rr])
                cost=np.where((ax<=1)&(ay<=1)&other,np.hypot(ax,ay),1.e6)
                padded=np.column_stack((cost,np.full((len(rr),len(rr)),10*(len(rr)+1))))
                for i,j in zip(*linear_sum_assignment(padded)):
                    if j<len(cc):
                        outcomes[rr[i]["ref_id"]]=("C_other_strip",cc[j])
                        owners[cc[j]["cell"]]=rr[i]["ref_id"]
    for r in refs:
        k=r["ref_id"]
        if k not in outcomes:
            if r["x"] is None:
                label=r["provenance"]
            else:
                label="D_competition" if near[k] else "A_no_response_above_floor"
            outcomes[k]=(label,None)
    return outcomes,owners


def audit():
    rows=json.loads(INPUTS.read_text())["test"]
    manual=manual_groups()
    all_refs=[]; all_cands=[]; pages=[]; sensitivity=[]; csv_stages=[]; controls=[]
    for row in rows:
        scan=row["domain"]=="debussy"
        views=strips(ROOT/row["image"],True,scan,with_warp=True)
        refs=references(row,views,manual)
        cells,counts,threshold=read_cells(row)
        kept=[c for c in cells if c["stage"]=="kept"]
        frozen=json.loads((OUT/"final/predictions/ten"/(row["name"]+".json")).read_text())
        columns=["x","y","pitch","duration"]
        assert [(c["strip"],c["score"],*[c[k] for k in columns]) for c in kept]==[(e["staff"],e["confidence"],*[e[k] for k in columns]) for e in frozen]
        gold=Counter((r["pitch"],r["duration"]) for r in refs)
        for name,stages in [("baseline",{"kept"}),("peaks_above_0.06",{"kept","low_peak"}),("no_peak_filter_at_baseline_threshold",{"kept","high_nonpeak"})]:
            p=Counter((c["pitch"],c["duration"]) for c in cells if c["stage"] in stages)
            n=(p&gold).total()
            csv_stages.append(dict(image=row["name"],domain=row["domain"],setting=name,gold=gold.total(),pred=p.total(),correct=n,f1=200*n/(gold.total()+p.total())))
        canvas=[]
        for im,_ in views:
            canvas.append(cv2.cvtColor(255-im,cv2.COLOR_GRAY2BGR))
        for r in refs:
            if r["x"] is not None:
                cv2.circle(canvas[r["strip"]-1],(round(r["x"]),round(r["y"])),4,(255,80,10),1,cv2.LINE_AA)
        width=max(c.shape[1] for c in canvas)
        img=np.vstack([cv2.copyMakeBorder(c,0,5,0,width-c.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)) for c in canvas])
        dest=DEST/"overlays"
        dest.mkdir(exist_ok=True)
        cv2.imwrite(str(dest/(row["name"]+".png")),img)
        for dx,dy in [(4,2),(8,4),(12,6)]:
            outcomes,owners=match(refs,cells,dx,dy)
            labels=Counter(label for label,_ in outcomes.values())
            sensitivity.append(dict(image=row["name"],domain=row["domain"],dx=dx,dy=dy,**labels))
            if (dx,dy)!=(8,4):
                continue
            if scan:
                residual=[r for r in refs if r["strip"] is not None and outcomes[r["ref_id"]][0] not in
                          ("correct","C_decode","C_other_strip","B_high_nonpeak")]
                weak=[c for c in cells if c["stage"]=="low_peak"]
                for shift in (0,.2,.4,.6,.8):
                    shifted=[dict(c,x=(c["x"]+round(views[c["strip"]-1][0].shape[1]*shift))%
                                  views[c["strip"]-1][0].shape[1]) for c in weak]
                    hits,_=match(residual,shifted,dx,dy)
                    located=[(r,hits[r["ref_id"]][1]) for r in residual if hits[r["ref_id"]][1] is not None]
                    controls.append(dict(image=row["name"],width_shift=shift,residual=len(residual),
                                         weak_peak_matches=len(located),complete_matches=sum(
                                             (r["pitch"],r["duration"])==(c["pitch"],c["duration"]) for r,c in located)))
            pages.append(dict(image=row["name"],domain=row["domain"],threshold=threshold,gold=len(refs),kept=len(kept),
                              count_gap=len(refs)-len(kept),located=sum(r["x"] is not None for r in refs),**counts,**labels))
            for r in refs:
                label,c=outcomes[r["ref_id"]]
                all_refs.append(dict(**r,outcome=label,matched_cell=c["cell"] if c else None,
                                     matched_pitch=c["pitch"] if c else None,matched_duration=c["duration"] if c else None,
                                     matched_score=c["score"] if c else None))
            for i,c in enumerate(kept):
                close=[r["ref_id"] for r in refs if r["strip"]==c["strip"] and abs(r["x"]-c["x"])<=dx and abs(r["y"]-c["y"])<=dy]
                all_cands.append(dict(image=row["name"],candidate=i+1,**c,matched_ref=owners.get(c["cell"]),
                                      nearby_located_refs=" ".join(map(str,close))))
    assert len(all_refs)==842 and len(all_cands)==611
    write_table("reference_events.csv",all_refs)
    write_table("retained_candidates.csv",all_cands)
    write_table("per_image.csv",pages)
    write_table("tolerance.csv",sensitivity)
    write_table("filter_comparison.csv",csv_stages)
    write_table("shift_control.csv",controls)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",action="store_true",help="Recompute tile logits from the original checkpoints before auditing")
    args=parser.parse_args()
    if args.replay:
        replay(json.loads(INPUTS.read_text())["test"])
    audit()
