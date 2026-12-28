"""Image-only event proposals and MusicXML supervision for a single score system."""
import json
from fractions import Fraction
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial.distance import cdist

from score_cycle_data import OUT, ROOT, load, manifest

LETTERS = "CDEFGAB"
DURS = [Fraction(v) for v in ("0", "1/16", "1/12", "1/8", "1/6", "3/16", "1/4",
        "1/3", "3/8", "1/2", "2/3", "3/4", "1", "4/3", "3/2", "2", "3", "4", "6", "8")]
CLASSES = ["filled_notehead", "open_notehead", "rest", "stem", "beam", "barline", "sharp",
           "flat", "natural", "treble_clef", "bass_clef", "ledger_line"]


def detect_staves(ink):
    profile = (ink > 100).mean(1)
    peaks = find_peaks(profile, height=max(.07, np.percentile(profile, 99) * .48), distance=3)[0]
    groups = []
    for start in peaks:
        for second in peaks[(peaks > start + 5) & (peaks < start + 40)]:
            spacing = second - start
            expected = start + np.arange(5) * spacing
            actual = peaks[np.abs(peaks[:, None] - expected).argmin(0)]
            if np.max(abs(actual - expected)) <= max(2, spacing * .16):
                groups.append((profile[actual].sum(), actual))
    selected = []
    for _, lines in sorted(groups, key=lambda pair: -pair[0]):
        if all(lines[-1] < other[0] or lines[0] > other[-1] for other in selected):
            selected.append(lines)
    return sorted(selected, key=lambda lines: lines[0])


def cutout(ink, x, y, spacing):
    # Pixel centers are in staff spaces; this same grid is used by the renderer.
    step_x, step_y = 5 * spacing / 24, 9 * spacing / 32
    transform = np.float32([[step_x, 0, x - 11.5 * step_x], [0, step_y, y - 15.5 * step_y]])
    return cv2.warpAffine(ink, transform, (24, 32), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def inputs(row):
    ink = 255 - cv2.imread(str(ROOT / row["image"]), cv2.IMREAD_GRAYSCALE)
    h, w = ink.shape
    if "shapes" in row:
        cache = json.loads(load(ROOT / row["shapes"]))
        symbols = cache["symbols"]
    else:
        symbols = json.loads(load(OUT / "detections" / (row["name"] + ".json")))
    lines = detect_staves(ink)
    if not lines and "shapes" in row:
        lines = [np.array(s["lines"]) for s in cache["staves"] if len(s["lines"]) == 5]
    if not lines:
        lines = [np.linspace(.35 * h, .55 * h, 5)]
    centers = np.array([np.mean(s) for s in lines])
    spaces = np.array([(s[-1] - s[0]) / 4 for s in lines])
    spacing = float(np.median(spaces))
    points = []
    for sym in symbols:
        kind = sym["class"]
        if kind not in CLASSES:
            continue
        left, top, right, bottom = sym["bbox"]
        points.append([(left+right)/2, (top+bottom)/2, right-left, bottom-top,
                       CLASSES.index(kind), sym.get("confidence", 0) or 0])
    points = np.array(points, dtype=np.float32).reshape(-1, 6)
    primary = points[points[:, 4] < 3]
    # Independent ink proposals allow the set decoder to recover events missed by DEIM.
    hh, ww = max(5, round(spacing * 1.2)), max(7, round(spacing * 1.7))
    proto = np.zeros((hh, ww), np.uint8)
    cv2.ellipse(proto, (ww//2, hh//2), (max(2, round(.59*spacing)), max(1, round(.35*spacing))),
                -18, 0, 360, 255, -1)
    response = cv2.matchTemplate(ink, proto, cv2.TM_CCOEFF_NORMED)
    yy, xx = np.where((response > .48) & (response >= cv2.dilate(response, np.ones((hh, ww), np.uint8))))
    candidates = np.stack((xx + ww//2, yy + hh//2), 1)
    order = np.argsort(-response[yy, xx], kind="stable")
    secondary = []
    if len(candidates):
        distance = cdist(candidates, primary[:, :2]).min(1) if len(primary) else np.full(len(candidates), np.inf)
        for j in order:
            x, y = candidates[j]
            if distance[j] > spacing*.55 and min(abs(centers-y)) < 7*spacing:
                secondary.append([x,y,ww,hh,0,float(response[yy[j],xx[j]])*.65])
                if len(secondary) == 110:
                    break
    primary = primary[np.argsort(-primary[:, 5], kind="stable")[:280]]
    anchors = np.vstack([primary, np.array(secondary).reshape(-1,6)])
    if not len(anchors):
        anchors = np.array([[w/2,h/2,spacing,spacing,0,0]])
    anchors = anchors[np.argsort(anchors[:,0], kind="stable")]
    features, patches, priors = [], [], []
    left, right = np.percentile(np.where((ink > 110).mean(0) > .005)[0], [0, 100])
    for x,y,bw,bh,kind,conf in anchors:
        staff = int(np.argmin(abs(centers-y)))
        sp = spaces[staff]
        step = (lines[staff][-1] - y) * 2 / sp
        # A grand-staff prior; the network can override staff position, clef and octave.
        base = 30 if staff % 2 == 0 else 18  # E4 / G2, counted from C0
        priors.append(round(base+step))
        feat = [(x-left)/max(1,right-left), y/h, min(staff,4)/3, step/12,
                bw/sp, bh/sp, conf, float(kind==0), float(kind==1), float(kind==2), sp/h]
        for cls in range(3,len(CLASSES)):
            neighborhood = points[points[:,4]==cls]
            if len(neighborhood):
                delta = (neighborhood[:,:2] - [x,y])/sp
                best = np.argmin((delta**2).sum(1))
                dx,dy = np.clip(delta[best],-10,10)/10
                feat.extend([dx,dy,float(neighborhood[best,5])])
            else:
                feat.extend([1,1,0])
        features.append(feat)
        patches.append(cutout(ink,x,y,sp))
    return dict(features=np.float32(features), patches=np.stack(patches), priors=np.clip(priors,0,62),
                xy=anchors[:,:2].astype(np.float32), image_size=np.array([w,h]))


def targets(path):
    part = ET.parse(path).getroot().find("part")
    measures = part.findall("measure")
    widths = [float(m.get("width") or 200) for m in measures]
    total = sum(widths)
    records = []
    divisions = 1
    for bar,(measure,width) in enumerate(zip(measures,widths)):
        at = last = Fraction(0)
        for element in measure:
            if element.tag == "attributes":
                divisions = int(element.findtext("divisions", str(divisions)))
            dur = Fraction(int(element.findtext("duration","0")),divisions)
            if element.tag in ("backup","forward"):
                at += dur if element.tag=="forward" else -dur
            if element.tag != "note":
                continue
            chord = element.find("chord") is not None
            onset = last if chord else at
            if not chord:
                last, at = at, at+dur
            p = element.find("pitch")
            diatonic = 63 if p is None else int(p.findtext("octave"))*7 + LETTERS.index(p.findtext("step"))
            alter = 0 if p is None else int(float(p.findtext("alter","0")))
            stem = {"up":1,"down":2}.get(element.findtext("stem"),0)
            pos = float(element.get("default-x", str(float(onset)*width/4)))
            x = (sum(widths[:bar])+pos)/total
            voice = int(element.findtext("voice","1"))
            records.append([x, int(element.findtext("staff","1"))-1, diatonic, np.clip(alter+2,0,4),
                            min(range(len(DURS)),key=lambda i:abs(dur-DURS[i])), stem,
                            min(3,len(element.findall("beam"))),min(15,bar),
                            np.clip(round(onset*12),0,127),min(8,max(0,voice-1))])
    return np.array(records,dtype=np.float32).reshape(-1,10)


if __name__ == "__main__":
    for split, rows in manifest().items():
        for row in rows:
            dest = OUT / "features" / (row["name"] + ".npz")
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = inputs(row)
            if split != "test":
                data["target"] = targets(ROOT / row["reference"])
            np.savez_compressed(dest, **data)
        print(split, len(rows), flush=True)
