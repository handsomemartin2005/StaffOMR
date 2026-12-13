"""Fixed geometric pairing and factor oracles on the two digital editions."""
import csv
import json
import ast
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pymupdf
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/staff_query_ten/local_song_pairs"
OUT = BASE / "position_oracle"
LETTERS = "CDEFGAB"
CLEFS = [30,18,24,22,37,11,23,25,26]
HEADS = {"Maestro": {339, 729, 119}, "Leland": {0xe0a2,0xe0a3,0xe0a4}}


def save(name, rows):
    with (OUT/name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def spelling(dia, alter):
    return f"{LETTERS[dia%7]}{alter}@{dia//7}"


def xml_events(path):
    part = ET.parse(path).find(".//part")
    rows = []
    system = 0
    offset = 0
    divisions = 1
    clefs = {1:30,2:18}
    for mi,m in enumerate(part.findall("measure")):
        if mi and m.find("print[@new-system='yes']") is not None:
            system += 1
            offset = 0
        divisions = int(m.findtext("attributes/divisions",str(divisions)))
        time = Fraction(0)
        onset = Fraction(0)
        initial_clefs = clefs.copy()
        changes = []
        measure_start = len(rows)
        for obj in m:
            if obj.tag == "attributes":
                for c in obj.findall("clef"):
                    clefs[int(c.get("number","1"))] = {"G":32,"F":24,"C":28}[c.findtext("sign")] - 2*(int(c.findtext("line"))-1) + 7*int(c.findtext("clef-octave-change","0"))
                    changes.append((time,int(c.get("number","1")),clefs[int(c.get("number","1"))]))
            dur = Fraction(int(obj.findtext("duration","0")),divisions)
            if obj.tag in ("backup","forward"):
                time += dur if obj.tag == "forward" else -dur
            if obj.tag != "note":
                continue
            if obj.find("chord") is None:
                onset = time
                time += dur
            st = int(obj.findtext("staff","1"))
            p = obj.find("pitch")
            dia = int(p.findtext("octave"))*7+LETTERS.index(p.findtext("step")) if p is not None else None
            alter = int(obj.findtext("pitch/alter","0"))
            pitch = "R" if dia is None else spelling(dia,alter)
            if dia is None and obj.find("rest") is None:
                continue
            rows.append(dict(ref=len(rows)+1, measure=mi+1, onset=str(onset), staff=st,
                             system=system, strip=2*system+st, duration=str(dur), gold=pitch,
                             dia=dia, alter=alter, clef=clefs[st], explicit=obj.findtext("accidental",""),
                             tie_stop=any(x.get("type")=="stop" for x in obj.findall("tie")),
                             layout_x=offset+float(obj.get("default-x")) if obj.get("default-x") else None))
        offset += float(m.get("width","0"))
        for n in rows[measure_start:]:
            n["clef"] = initial_clefs[n["staff"]]
            for t,staff,base in sorted(changes,key=lambda change:change[0]):
                if staff==n["staff"] and t<=Fraction(n["onset"]):
                    n["clef"]=base
    return rows


def mark_states(refs):
    symbols={"double-flat":-2,"flat":-1,"natural":0,"sharp":1,"double-sharp":2}
    active={}
    groups=defaultdict(list)
    for n in refs:
        if n["dia"] is not None:
            groups[n["measure"],Fraction(n["onset"]),n["staff"],n["dia"]].append(n)
    for (m,t,staff,dia),ns in sorted(groups.items()):
        changes={symbols[n["explicit"]] for n in ns if n["explicit"]}
        assert len(changes)<=1
        key=m,staff,dia
        if changes:
            active[key]=changes.pop()
        for n in ns:
            n["local_state"]=active.get(key)
            n["state_source"]="printed" if n["explicit"] else ("carried" if key in active else "default")


def signature_alter(letter,key):
    return int(key>0 and letter in "FCGDAEB"[:key])-int(key<0 and letter in "BEADGCF"[:-key])


def identity(r):
    return tuple(r[k] for k in ("measure","onset","staff","gold","duration"))


def visual_geometry(pdf, index, trans):
    with pymupdf.open(pdf) as doc:
        page = doc[index]
        lines = []
        for obj in page.get_drawings():
            for item in obj["items"]:
                if item[0] == "l":
                    _,p,q = item
                    if abs(p.y-q.y)<.015 and abs(p.x-q.x)>28:
                        lines.append((p.y, min(p.x,q.x)))
        glyphs = [(c[2][0], c[2][1], (c[3][0]+c[3][2])/2) for span in page.get_texttrace()
                  for c in span["chars"] if c[0] in HEADS.get(span["font"],set())]
    staves = []
    for left, mid, scale in trans:
        line_y = []
        for j in range(-2,3):
            target = (mid + j*8/scale)/2.5
            line_y.append(min(lines,key=lambda l:abs(l[0]-target))[0])
        space = (line_y[-1]-line_y[0])/4
        assert min(np.diff(line_y))>0 and np.ptp(np.diff(line_y))<.1
        x0 = min(x for y,x in lines if abs(y-line_y[2])<.03)
        staves.append((x0,line_y[2],space))
    heads = []
    for origin_x,y,cx in glyphs:
        s = min(range(len(staves)),key=lambda j:abs(staves[j][1]-y))
        start,mid,space=staves[s]
        if abs(mid-y)>6*space:
            continue
        left,model_mid,scale=trans[s]
        heads.append(dict(head=len(heads),strip=s+1,left_x=origin_x,center_x=cx,center_y=y,
                          grid=round(4+2*(mid-y)/space),x=(cx*2.5-left)*scale,
                          y=64+(y*2.5-model_mid)*scale))
    return staves,heads


def bind_layout(layout, refs, staves, heads):
    # Column identity uses printed x and within-chord vertical order, never a predicted attribute.
    lut = defaultdict(list)
    for r in refs:
        lut[identity(r)].append(r)
    groups = defaultdict(list)
    for n in layout:
        if n["dia"] is not None and n["layout_x"] is not None:
            groups[n["strip"],round(n["layout_x"],2)].append(n)
    proposals = []
    for (s,x), group in groups.items():
        start,_,space=staves[s-1]
        target=start+x*space/10
        nearby=[h for h in heads if h["strip"]==s and abs(h["left_x"]-target)<space*.42]
        if len(nearby)!=len(group) or len({n["dia"] for n in group})!=len(group):
            continue
        for n,h in zip(sorted(group,key=lambda n:-n["dia"]), sorted(nearby,key=lambda h:h["center_y"])):
            linked=lut[identity(n)]
            if len(linked)==1:
                proposals.append((h["head"],linked[0]["ref"]))
    hc,rc=map(Counter,zip(*proposals)) if proposals else ({},{})
    return {h:r for h,r in proposals if hc[h]==rc[r]==1}


def bind_candidates(events, heads):
    pairs={}
    for s in {h["strip"] for h in heads}:
        hs=[h for h in heads if h["strip"]==s]
        es=[(i,e) for i,e in enumerate(events) if e["staff"]==s]
        if not es:
            continue
        distances=cdist([(e["x"],e["y"]) for _,e in es],[(h["x"],h["y"]) for h in hs])
        for a,b in enumerate(distances.argmin(1)):
            d=distances[a,b]
            if d>6 or distances[:,b].argmin()!=a:
                continue
            alternatives=list(np.delete(distances[a],b))+list(np.delete(distances[:,b],a))
            if alternatives and min(alternatives)-d<.5:
                continue
            pairs[hs[b]["head"]]=(es[a][0],float(d))
    return pairs


def run():
    accepted=json.loads((OUT/"accepted.json").read_text())
    counts={(r["page"],r["view"]):r for r in read(BASE/"page_counts.csv") if r["method"]=="C"}
    header={(r["page"],r["view"],int(r["staff"])):r for r in read(BASE/"headers.csv")}
    pairs=[]
    register=[]
    pilot=read(BASE/"localization_pairs.csv")
    pilot_results=[]
    controls=[]
    for rec in json.loads((BASE/"source.json").read_text()):
        name=rec["page"]
        folder=BASE/name
        refs=xml_events(folder/"reference.musicxml")
        mark_states(refs)
        for view in ("pdf","rendered"):
            r=counts[name,view]
            pred=accepted[name+"/"+view]
            events=pred["events"]
            assert (len(refs),len(events))==(int(r["gold"]),int(r["pred"]))
            for field,k in [("pitch","pitch"),("joint","joint")]:
                pc=Counter(e["pitch"] if k=="pitch" else (e["pitch"],e["duration"]) for e in events)
                gc=Counter(n["gold"] if k=="pitch" else (n["gold"],n["duration"]) for n in refs)
                assert (pc & gc).total()==int(r[field])
            original=view=="pdf"
            pdf=ROOT/"data/musicxml_examples/xmlsamples"/(rec["work"]+".pdf") if original else folder/"musescore.pdf"
            index=int(name.rsplit("_p",1)[1])-1 if original else 0
            staves,heads=visual_geometry(pdf,index,pred["transforms"])
            # Preserve the preliminary ledger verbatim for a second fixed-identity grid check.
            for old in (o for o in pilot if o["page"]==name and o["view"]==view):
                s=(int(old["system"])-1)*2+int(old["staff"])
                attrs=ast.literal_eval(old["event"])["attributes"]
                _,model_mid,scale=pred["transforms"][s-1]
                center=(model_mid+(float(old["head_y"])-64)/scale)/2.5
                _,line_mid,space=staves[s-1]
                g=round(4+2*(line_mid-center)/space)
                pitch="R" if attrs[0] else spelling(CLEFS[attrs[5]]+g,attrs[4]-2)
                pilot_results.append(dict(page=name,view=view,x=old["x"],y=old["y"],staff=s,
                    gold=old["gold"],before=old["pred"],after=pitch,
                    key_ok=pred["keys"][s-1]==int(header[name,view,s]["reference"])))
            # Compare default signature decoding on exactly the original accepted outputs.
            changed=[]
            for e in events:
                if e["pitch"]=="R":
                    changed.append(("R",e["duration"]))
                else:
                    dia=CLEFS[e["attributes"][5]]+round((80-e["y"])/4)
                    a=signature_alter(LETTERS[dia%7],pred["keys"][e["staff"]-1])
                    changed.append((spelling(dia,a),e["duration"]))
            gold=Counter((n["gold"],n["duration"]) for n in refs)
            controls.append(dict(page=name,view=view,gold=len(refs),pred=len(events),
                baseline_joint=int(r["joint"]),key_only_joint=(gold&Counter(changed)).total(),
                baseline_pitch=int(r["pitch"]),key_only_pitch=(Counter(n["gold"] for n in refs)&Counter(p for p,d in changed)).total()))
            layout=refs if original else xml_events(OUT/(name+".musicxml"))
            links=bind_layout(layout,refs,staves,heads)
            candidates=bind_candidates(events,heads)
            assigned={}
            for h in heads:
                hid=h["head"]
                if hid not in links:
                    continue
                rid=links[hid]
                assigned[rid]="glyph_only"
                if hid not in candidates:
                    continue
                i,dist=candidates[hid]
                e=events[i]
                n=refs[rid-1]
                assigned[rid]="paired"
                keyrow=header[name,view,e["staff"]]
                key=int(keyrow["reference"])
                assert pred["keys"][e["staff"]-1]==int(keyrow["full_header"])
                key_ok=key==int(keyrow["full_header"])
                rest,_,_,_,a,c,_=e["attributes"]
                pred_grid=round((80-e["y"])/4)
                grid_A=round((80-h["y"])/4)
                def decode(grid,alter):
                    return "R" if rest else spelling(CLEFS[c]+grid,alter)
                assert decode(pred_grid,a-2)==e["pitch"]
                letter=LETTERS[n["dia"]%7]
                key_alter=signature_alter(letter,key)
                local=n["local_state"]
                local_only=local if local is not None and n["dia"]==CLEFS[c]+pred_grid else a-2
                local_joint=local if local is not None and n["dia"]==CLEFS[c]+h["grid"] else a-2
                pitches={"base":e["pitch"],"A":decode(grid_A,a-2),"B":decode(h["grid"],a-2),
                         "C":decode(pred_grid,local_only),"D":e["pitch"],"E":decode(h["grid"],local_joint),
                         "key_only":changed[i][0],
                         "effective_alter":decode(pred_grid,n["alter"]),
                         "B_effective_alter":decode(h["grid"],n["alter"])}
                row=dict(page=name,view=view,ref=rid,candidate=i,staff=e["staff"],key_ok=key_ok,dist=dist,
                         grid_pred=pred_grid,grid_center=grid_A,grid_visual=h["grid"],head_x=h["center_x"],head_y=h["center_y"],
                         key_alter=key_alter,explicit=n["explicit"],tie_stop=n["tie_stop"],gold_alter=n["alter"],
                         local_state=local,state_source=n["state_source"],
                         pred_alter=a-2,xml_clef=n["clef"],pred_clef=CLEFS[c],pred_rest=rest,
                         visual_xml_agree=n["clef"]+h["grid"]==n["dia"],gold=n["gold"],
                         duration=n["duration"],pred_duration=e["duration"],**pitches)
                pairs.append(row)
            for n in refs:
                register.append(dict(view=view,page=name,ref=n["ref"],measure=n["measure"],staff=n["staff"],
                                     gold=n["gold"],duration=n["duration"],status=assigned.get(n["ref"],"rest" if n["dia"] is None else "unlinked")))
    save("signature_control.csv",controls)
    save("preliminary_pairs_check.csv",pilot_results)
    save("fixed_pairs.csv",pairs)
    save("reference_coverage.csv",register)
    return pairs,register


def summarize(rows,regs):
    result=[]
    for view in ("pdf","rendered"):
        pop=[r for r in rows if r["view"]==view]
        for scope,sub in [("all",pop),("key_correct",[r for r in pop if r["key_ok"]]),
                          ("key_correct_tight",[r for r in pop if r["key_ok"] and r["dist"]<=4])]:
            for method in ("base","A","B","C","D","E","effective_alter","B_effective_alter","key_only"):
                flags=[(r["base"]==r["gold"],r[method]==r["gold"],r["duration"]==r["pred_duration"]) for r in sub]
                p=sum(y for _,y,_ in flags)
                result.append(dict(view=view,scope=scope,method=method,pairs=len(sub),pitch=p,
                    joint=sum(y and (d or method=="D") for x,y,d in flags),
                    pitch_gain=sum(y and not x for x,y,d in flags),pitch_loss=sum(x and not y for x,y,d in flags),
                    joint_gain=sum(y and (d or method=="D") and not(x and d) for x,y,d in flags),
                    joint_loss=sum(x and d and not(y and (d or method=="D")) for x,y,d in flags),
                    pitch_f1=100*p/len(sub)))
        print(view,Counter(r["status"] for r in regs if r["view"]==view),
              "visual-XML discrepancies",sum(not r["visual_xml_agree"] for r in pop))
    save("oracle_summary.csv",result)


if __name__=="__main__":
    summarize(*run())
