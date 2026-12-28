"""Build supervised, staff-normalized tiles from the official OLiMPiC training split."""
import json
import random
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from scipy.signal import find_peaks

from score_cycle_data import ROOT, save

OUT = ROOT / "outputs/staff_query_ten"
CORPUS = ROOT / ".local-tools/olimpic-1.0-synthetic"
LETTERS = "CDEFGAB"
TYPES = ["64th","32nd","16th","eighth","quarter","half","whole","breve"]
CLEFS = {"G":32,"F":24,"C":28}  # G4, F3, C4 at the clef's reference line
RATIOS = [(1,1),(3,2),(5,4),(6,4),(7,4),(9,8),(17,16),(2,3),(4,3),(7,8),(5,6)]
SPACE, MID, HEIGHT = 8, 64, 128


def split():
    dest = OUT/"development.json"
    if dest.exists():
        return json.loads(dest.read_text())
    rng = random.Random(77141)
    used = json.loads((ROOT/"outputs/score_cycle_ten/split.json").read_text())["test"]
    forbidden = {r["group"] for r in used}
    train = (CORPUS/"samples.train.txt").read_text().split()
    dev = (CORPUS/"samples.dev.txt").read_text().split()
    test = (CORPUS/"samples.test.txt").read_text().split()
    out = {k:rng.sample([s for s in ids if s.split("/")[1] not in forbidden],n)
           for k,ids,n in [("train",train,1024),("validation",dev,48),("holdout",test,40)]}
    save(dest,out)
    return out


def locate(ink):
    # Integrate horizontal line evidence and fit five nearly equidistant maxima.
    profile = np.mean(ink,axis=1)/255.
    peaks = find_peaks(profile,height=max(.035,min(.25,profile.max()*.22)),distance=3)[0]
    groups=[]
    for top in peaks:
        for end in peaks[(peaks>top+18)&(peaks<top+180)]:
            sp=(end-top)/4
            grid=top+np.arange(5)*sp
            ii=peaks[abs(peaks[:,None]-grid).argmin(0)]
            residual=np.max(abs(ii-grid))/sp
            if residual>.22 or len(set(ii))<5:
                continue
            strength=np.min(profile[ii])+.5*np.mean(profile[ii])-.65*residual
            groups.append((strength,ii,sp))
    selected=[]
    max_strength=max((g[0] for g in groups),default=0)
    for strength,lines,sp in sorted(groups,key=lambda z:-z[0]):
        if selected and strength<max(.075,max_strength*.17):
            break
        if all(lines[-1]+sp < other[0] or lines[0]-sp > other[-1] for other in selected):
            selected.append(lines)
    return sorted(selected,key=lambda v:v[0])


def line_bounds(ink,lines):
    prof=ink[lines].mean(0).astype(np.float32)
    prof=cv2.blur(prof[None],(41,1))[0]
    hits=np.flatnonzero(prof>max(35,.50*prof.max()))
    return (int(hits[0]),int(hits[-1])) if len(hits) else (0,ink.shape[1]-1)


def strips(image,normalize_paper=False,track_lines=False,with_warp=False,*,expand_bounds=False):
    gray=cv2.imread(str(image),cv2.IMREAD_GRAYSCALE)
    if normalize_paper and np.percentile(gray,75)<245:
        # Normalize local paper tone to keep dark scan texture out of line evidence.
        mean=cv2.GaussianBlur(gray,(0,0),8).astype(np.float32)
        ink=np.uint8(np.clip((mean-gray.astype(np.float32)-6)*3.6,0,255))
    else:
        ink=255-gray
    out=[]
    for lines in locate(ink):
        left,right=line_bounds(ink,lines)
        vertical=None
        if track_lines or expand_bounds:
            # Faint manuscript lines can disappear partway across the image.
            left=min(left,round(ink.shape[1]*.02))
            right=max(right,round(ink.shape[1]*.98))
        middle=float(lines.mean())
        scale=SPACE/((lines[-1]-lines[0])/4)
        width=max(32,round((right-left)*scale)+1)
        matrix=np.float32([[scale,0,-left*scale],[0,scale,MID-middle*scale]])
        im=cv2.warpAffine(ink,matrix,(width,HEIGHT),flags=cv2.INTER_AREA)
        if track_lines:
            centers=np.arange(0,width,32)
            shifts=np.arange(-7,8)
            levels=MID+SPACE*np.arange(-2,3)
            offsets=[]
            for x in centers:
                profile=im[:,max(0,x-28):min(width,x+29)].mean(1)
                strength=profile[levels[:,None]+shifts].sum(0)-2*np.abs(shifts)
                offsets.append(shifts[strength.argmax()])
            vertical=np.interp(np.arange(width),centers,offsets).astype(np.float32)
            xx,yy=np.meshgrid(np.arange(width,dtype=np.float32),np.arange(HEIGHT,dtype=np.float32))
            im=cv2.remap(im,xx,yy+vertical,cv2.INTER_LINEAR)
        geometry=(left,middle,scale,vertical) if with_warp else (left,middle,scale)
        out.append((im,geometry))
    return out


def native_staff_image(ink, shape, geometry):
    """Map original pixels onto the staff lattice at twice the event input resolution."""
    height, width = shape
    left, middle, scale, warp = geometry
    x = np.arange(2 * width, dtype=np.float32) / 2
    y = np.arange(2 * height, dtype=np.float32)[:, None] / 2
    shift = 0 if warp is None else np.interp(x, np.arange(len(warp)), warp)
    map_x = np.broadcast_to(left + x / scale, (len(y), len(x))).astype(np.float32)
    map_y = np.broadcast_to(middle + (y + shift - MID) / scale, map_x.shape).astype(np.float32)
    return cv2.remap(ink, map_x, map_y, cv2.INTER_LINEAR)


def note_clef_bases(part):
    """Resolve clefs on each staff in musical time, including rewound voices."""
    inherited = {1: 30, 2: 18}
    divisions = 1
    bases = {}
    for measure in part.findall("measure"):
        cursor = chord_onset = Fraction(0)
        changes = {}
        notes = []
        for element in measure:
            if element.tag == "attributes":
                divisions = int(element.findtext("divisions", str(divisions)))
                for clef in element.findall("clef"):
                    sign = clef.findtext("sign")
                    if sign not in CLEFS:
                        continue
                    staff = int(clef.get("number", "1"))
                    line = int(clef.findtext("line", "2"))
                    octave = int(clef.findtext("clef-octave-change", "0"))
                    base = CLEFS[sign] - 2 * (line - 1) + 7 * octave
                    changes.setdefault(staff, []).append((cursor, base))
            elif element.tag in ("backup", "forward"):
                step = Fraction(element.findtext("duration")) / divisions
                cursor += -step if element.tag == "backup" else step
            elif element.tag == "note":
                if element.find("chord") is None:
                    chord_onset = cursor
                    if element.find("grace") is None:
                        cursor += Fraction(element.findtext("duration", "0")) / divisions
                notes.append((element, chord_onset, int(element.findtext("staff", "1"))))
        for timeline in changes.values():
            timeline.sort(key=lambda change: change[0])
        for note, onset, staff in notes:
            base = inherited.get(staff, 30)
            for when, value in changes.get(staff, ()):
                if when > onset:
                    break
                base = value
            bases[note] = base
        inherited.update({staff: timeline[-1][1] for staff, timeline in changes.items()})
    return bases


def derive(xml,staffs,visible_only=False, note_indices=None):
    part=ET.parse(xml).getroot().find("part")
    measures=part.findall("measure")
    widths=[float(m.get("width") or 0) for m in measures]
    if sum(widths)<=0:
        return []
    xml_n=max([int(n.text) for n in part.findall(".//staves")] or [2])
    if len(staffs)!=xml_n:
        return []
    labels=[[] for _ in staffs]
    if note_indices is not None:
        note_indices.extend([] for _ in staffs)
    bases=note_clef_bases(part)
    key=0
    left=0
    note_index=0
    for m,w in zip(measures,widths):
        for el in m:
            if el.tag=="attributes":
                if el.find("key/fifths") is not None:
                    key=int(el.findtext("key/fifths"))
            if el.tag!="note":
                continue
            note_index+=1
            if el.get("default-x") is None:
                continue
            if visible_only and el.get("print-object")=="no":
                continue
            staff=int(el.findtext("staff","1"))
            p=el.find("pitch")
            if not 1<=staff<=len(labels) or (p is None and el.find("rest") is None):
                continue
            im,_=staffs[staff-1]
            x=(left+float(el.get("default-x")))/sum(widths)*(im.shape[1]-1)+.56*SPACE
            base=bases[el]
            if p is None:
                rest=el.find("rest")
                line=rest.findtext("display-step")
                pitch=int(rest.findtext("display-octave","4"))*7+LETTERS.index(line) if line in list(LETTERS) else base+4
            else:
                pitch=int(p.findtext("octave"))*7+LETTERS.index(p.findtext("step"))
            y=MID+2*SPACE-(pitch-base)*SPACE/2
            typ=el.findtext("type")
            if typ not in TYPES or not (2<=y<HEIGHT-2 and 0<=x<im.shape[1]):
                continue
            alter=0 if p is None else int(float(p.findtext("alter","0")))
            ratio=(int(el.findtext("time-modification/actual-notes","1")),int(el.findtext("time-modification/normal-notes","1")))
            labels[staff-1].append([x,y,int(p is None),TYPES.index(typ),min(3,len(el.findall("dot"))),
                                     RATIOS.index(ratio) if ratio in RATIOS else -1,np.clip(alter+2,0,4),
                                     base,key,int(el.find("grace") is not None)])
            if note_indices is not None:
                note_indices[staff-1].append(note_index)
        left+=w
    return labels


def cached(sample):
    return OUT/"sources_clef_time"/(sample.replace("/","_")+".npz")


def prepare(s):
    dst=cached(s)
    if dst.exists():
        return
    dst.parent.mkdir(parents=True,exist_ok=True)
    staffs=strips(CORPUS/(s+".png"))
    labels=derive(CORPUS/(s+".musicxml"),staffs)
    arrays={}
    for i,events in enumerate(labels):
        if events:
            arrays["im"+str(i)]=staffs[i][0]
            arrays["y"+str(i)]=np.array(events,dtype=np.float32)
    with tempfile.NamedTemporaryFile(dir=dst.parent, suffix=".npz", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(dst)
    finally:
        temporary.unlink(missing_ok=True)


if __name__=="__main__":
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1)
    for group,ids in split().items():
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(prepare,ids))
        print(group,len(ids),flush=True)
