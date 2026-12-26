"""Build Figure 3 from OLiMPiC images, MusicXML and two frozen runs.

Run trace_eventnet.py first to refresh the CUDA response cache if necessary.
No scores are inferred from the crops. Source locations and per-cell scores
are stored in EventNet_figures.json for an independent check of the overlays.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from scipy.ndimage import label, find_objects

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "outputs/acl_transfer"
RUN = DATA / "eventnet_dual/joint_rests/predictions/main/mixed5"
TABLE = ROOT / "acl_release/results/eventnet_improvement/routing.csv"
MAPS = HERE / "EventNet_responses.npz"
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "outputs/five_domain_transfer")]
from staff_query_data import strips, derive
from score_folds import counts, read, token

# Each case specifies a normalized view window, one-based indices of <note>
# elements (including rests) and their display order. None is an empty slot
# used to align an extra detection. No pitch, duration, box or score is set here.
CASES = [
    ("Dotted chord", 2, 0, 5, (178, 20, 250, 99), [6, 5, 4, 3]),
    ("Notes and rest", 31, 1, 21, (516, 26, 635, 106), [44, 45, 46, 47]),
    ("Extra detection", 8, 1, 82, (59, 22, 154, 105), [8, None, 10, 9]),
    ("Mixed durations", 27, 0, 24, (168, 34, 284, 112), [4, 6, 7, 8]),
]
ARMS = ("grammar", "dual")
THRESHOLD = .25
TEAL, NAVY, RUST, SLATE, LIGHT = "#006A68", "#142E43", "#B5430C", "#465E73", "#BFCFD8"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.2, "text.color": NAVY, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "image.composite_image": False, "axes.linewidth": .7})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def sources(maps):
    """Check the full-test table, image hashes and fixed-panel events independently."""
    freeze = ROOT / "outputs/ten_per_dataset/manifest.json"
    manifest = load(DATA / "manifest.json")
    assert manifest["frozen"] == sha(freeze)
    fixed = {it["image_sha256"]: it for p in load(freeze)["pages"]
             if p["dataset"] == "OLiMPiC" for it in p["items"]}
    rows = {k: manifest["rows"][k] for k in manifest["tests"]["OLiMPiC"]}
    assert len(rows) == len(fixed) == 34
    for r in rows.values():
        it = fixed[r["image_sha256"]]
        for k in ("image", "reference"):
            assert sha(ROOT / r[k]) == it[k+"_sha256"] == r[k+"_sha256"]
    evidence = dict(panel_sha256=sha(freeze), table_sha256=sha(TABLE), maps_sha256=sha(MAPS),
                    setting="joint5, VSM, one view", threshold=THRESHOLD, duration_unit="quarter",
                    coordinate_system="zero-based staff and detector grid; original image pixels, xyxy",
                    display="Hand-selected windows. All retained events from that staff inside each crop. "
                            "Ordered by x, then by height for chords. Empty slots align an extra response.",
                    regions="Tight bounds of four-connected cells with sigmoid >= 0.25 containing each "
                            "retained peak. Grid stride 4. These are response regions, not symbol extents.",
                    models={}, cases=[])
    with TABLE.open(encoding="utf-8-sig") as f:
        metrics = {v["arm"]: v for v in csv.DictReader(f) if
                   (v["recipe"], v["setting"], v["panel"]) == ("joint5", "vsm", "test")}
    for arm in ("grammar", "late_mean", "swap", "dual"):
        m = metrics[arm]
        assert (int(m["reference"]), int(m["pages"])) == (95369, 407)
        record = {"checkpoint": m["checkpoint"]}
        for field, numerator in [("event_f1", "matches"), ("pitch_f1", "pitch_matches"),
                                 ("duration_f1", "duration_matches")]:
            record[field] = float(m[field])
            assert abs(record[field] - 200*int(m[numerator]) /
                       (int(m["reference"])+int(m["predicted"]))) < 1e-9
        evidence["models"][arm] = record
    predictions = {}
    for arm in ARMS:
        path = RUN / arm
        spec = load(path/"read.json")
        record = evidence["models"][arm]
        assert spec["checkpoint"] == record["checkpoint"] == str(maps[arm+"_checkpoint"])
        digest = sha(path / "vsm.json")
        assert spec["reads"]["vsm"]["sha"] == digest == str(maps[arm+"_predictions"])
        record["prediction_sha256"] = digest
        record["trace_max_score_difference"] = float(maps[arm+"_max_score_difference"])
        pred = predictions[arm] = load(path/"vsm.json")
        assert pred.keys() == rows.keys()
        by_page, totals = {}, Counter()
        for key, row in rows.items():
            gold = read(ROOT / row["reference"])[0]
            c = counts(Counter(token(e[1],e[2]) for e in pred[key] if e[0]>=THRESHOLD), gold)
            page = row["page"].replace("_", "/")
            by_page.setdefault(page, Counter()).update(c)
            totals.update(c)
            fields = {j: maps[f"{arm}_{key}_{j}"] for j in {p[3] for p in pred[key]}}
            for conf, _, _, j, x, y, _ in pred[key]:
                assert x%4 == y%4 == 0 and conf >= THRESHOLD
                assert abs(float(fields[j][y//4, x//4]) - conf) < 1e-5
        for page, c in by_page.items():
            assert all(spec["reads"]["vsm"]["counts"][page][k] == v for k,v in c.items())
        assert totals["reference"] == 1798 and len(by_page) == 10
        record["fixed_counts"] = dict(totals)
        record["fixed_f1"] = 200*totals["matches"]/(totals["predicted"]+totals["reference"])
    return rows, predictions, evidence


def targets(xml, staves, staff, measure, indices, window):
    """Use the actual XML attributes. Rests lack default-x; never invent a location."""
    ids = []
    labels = derive(xml, staves, True, ids)
    coords = {idx: [float(x), float(y)] for idx, (x,y,*_) in zip(ids[staff],labels[staff],strict=True)}
    u,v,w,z = window
    assert {i for i,(x,y) in coords.items() if u<=x<w and v<=y<z} == {i for i in indices if i in coords}
    found = {}
    number, divisions = 0, None
    for bar in ET.parse(xml).findall("part/measure"):
        divisions = int(bar.findtext("attributes/divisions", divisions))
        for note in bar.findall("note"):
            number += 1
            if number not in indices:
                continue
            assert int(bar.get("number")) == measure and int(note.findtext("staff","1")) == staff+1
            assert note.get("print-object") != "no"
            if note.find("rest") is not None:
                pitch = "R"
            else:
                pitch = (note.findtext("pitch/step")+note.findtext("pitch/alter","0")
                         +"@"+note.findtext("pitch/octave"))
                assert number in coords
            length = int(note.findtext("duration"))
            found[number] = dict(xml_note=number, pitch=pitch, divisions=divisions, ticks=length,
                                 duration=str(Fraction(length,divisions)), xy=coords.get(number))
    return [None if i is None else found[i] for i in indices]


def example(case, rows, predictions, maps):
    name, index, j, bar, window, indices = case
    key = f"OLiMPiC_test_{index:03d}"
    r = rows[key]
    image = ROOT/r["image"]
    staves = strips(image, True, False, True)
    im, (left,middle,scale,warp) = staves[j]
    assert warp is None and sha(ROOT/r["cache"]) == r["cache_sha256"]
    with np.load(ROOT/r["cache"]) as cached:
        assert np.abs(im.astype(float)-cached[f"im{j}"]).mean() < .1

    def native(x,y):
        return [float(left+x/scale), float(middle+(y-64)/scale)]

    u,v,w,z = window
    roi = [round(x) for x in native(u,v)+native(w,z)]
    reference = targets(ROOT/r["reference"], staves, j, bar, indices, window)
    result = dict(name=name, system=key, staff=j, measure=bar, window=window, crop_xyxy=roi,
                  geometry=[float(left),float(middle),float(scale)], reference=reference,
                  source={k:r[k] for k in ("image","reference","image_sha256","reference_sha256")})
    for arm in ARMS:
        field = maps[f"{arm}_{key}_{j}"]
        components, _ = label(field >= THRESHOLD)
        slices = find_objects(components)
        hits = []
        for idx, (score,p,t,s,x,y,_) in enumerate(predictions[arm][key]):
            if s != j or not (u<=x<w and v<=y<z):
                continue
            seg = int(components[y//4, x//4])
            assert seg > 0 and abs(float(field[y//4,x//4])-score) < 1e-5
            sy,sx = slices[seg-1]
            box = native(sx.start*4-2, sy.start*4-2)+native(sx.stop*4-2, sy.stop*4-2)
            assert roi[0]<box[0]<box[2]<roi[2] and roi[1]<box[1]<box[3]<roi[3]
            cells = [[int(a),int(b),float(field[b,a])] for b,a in zip(*np.where(components==seg))]
            hits.append(dict(index=idx, pitch=p, duration=t, score=score, xy=[x,y],
                             center=native(x,y), cells=cells, response_xyxy=box))
        assert len({tuple(h["response_xyxy"]) for h in hits}) == len(hits)
        groups = []
        for hit in sorted(hits,key=lambda h:h["xy"][0]):
            if not groups or hit["xy"][0] - groups[-1][0]["xy"][0] > 4:
                groups.append([])
            groups[-1].append(hit)
        ordered = [e for g in groups for e in sorted(g,key=lambda h:h["xy"][1])]
        if len(ordered) == len(reference)-1 and None in reference:
            ordered.insert(reference.index(None),None)
        for e,g in zip(ordered,reference,strict=True):
            if g and g["xy"]:
                assert e and abs(g["xy"][0]-e["xy"][0]) <= 5 and g["xy"][1] == e["xy"][1]
            elif g:
                assert e and e["pitch"] == g["pitch"] == "R"
        result[arm] = ordered
    with Image.open(image) as source:
        crop = np.asarray(source.convert("L").crop(roi))
    result["crop_pixels_sha256"] = hashlib.sha256(crop.tobytes()).hexdigest()
    return crop, result


def display_pitch(p):
    if p == "R":
        return p
    note, octave = p.split("@")
    return note[0]+{"0":"", "-1":"♭", "1":"♯"}[note[1:]]+octave


def draw_image(ax, crop, case, arm):
    # Map original pixel edges directly. All three rows use exactly the same crop.
    x0,y0,x1,y1 = case["crop_xyxy"]
    factor = min(96/(x1-x0), 65/(y1-y0))
    dx,dy = 48-factor*(x1-x0)/2, 32.5-factor*(y1-y0)/2
    ax.imshow(crop, extent=(dx,96-dx,65-dy,dy), aspect="auto",
              cmap="gray", vmin=0,vmax=255,interpolation="none")
    if arm == "reference":
        return
    for e,truth in zip(case[arm],case["reference"],strict=True):
        if not e:
            continue
        bad = not truth or any(e[f]!=truth[f] for f in ("pitch","duration"))
        ink = "#FF6A1C" if bad else "#00B8B2"
        u,v,w,z = e["response_xyxy"]
        rect = ((dx+(u-x0)*factor,dy+(v-y0)*factor), (w-u)*factor, (z-v)*factor)
        # White keyline for contrast on black ink. Both strokes share the same bounds.
        ax.add_patch(Rectangle(*rect, facecolor="none", edgecolor="white", lw=1.9, zorder=2))
        ax.add_patch(Rectangle(*rect, facecolor=mpl.colors.to_rgba(ink,.27),
                               edgecolor=ink, lw=1.12, zorder=3))


def plate(crops, cases, audit):
    width,height = 454,320
    fig = plt.figure(figsize=(width/72,height/72))
    gs = fig.add_gridspec(3,4,left=45/width,right=453/width,top=1-17/height,bottom=2/height,
                          wspace=8/96,hspace=7/96,height_ratios=[89,99,99])
    for i,(arm,name) in enumerate([("reference","Input\n+ XML"),("grammar","Original\nCNN"),
                                    ("dual","Dual\nreadout")]):
        ht = 89 if i==0 else 99
        for j,(case,crop) in enumerate(zip(cases,crops,strict=True)):
            ax = fig.add_subplot(gs[i,j],label=arm+" "+case["name"])
            ax.set(xlim=(0,96),ylim=(ht,0))
            ax.axis("off")
            if not i:
                ax.text(48,-10,chr(97+j)+"   "+case["name"],weight="bold",
                        va="center",ha="center",fontsize=8.55)
            ax.plot([0,96],[-2,-2],lw=.7,clip_on=False,color=LIGHT)
            if not j:
                ax.text(-6,32,name,va="center",ha="right",weight="bold",fontsize=8.2,
                        color=TEAL if i==2 else NAVY)
                for k,lab in enumerate(["Pitch","Duration","Score"][:2+int(i>0)]):
                    ax.text(-6,72+10*k,lab,va="center",ha="right",color=SLATE,fontsize=7.7)
            draw_image(ax,crop,case,arm)
            for slot,(e,g) in enumerate(zip(case[arm],case["reference"],strict=True)):
                x = 12+slot*24
                for t,field in enumerate(("pitch","duration","score")[:2+int(i>0)]):
                    bad = bool(i and e and field!="score" and (not g or e[field]!=g[field]))
                    value = "–" if e is None else (display_pitch(e["pitch"]) if t==0 else
                            e["duration"] if t==1 else f'{e["score"]:.2f}')
                    color = RUST if bad else SLATE if not e or t==2 else TEAL if i==2 else NAVY
                    ax.text(x,72+10*t,value,color=color,weight="bold" if bad else "normal",
                            fontsize=7.5 if t==2 else 8.35,ha="center",va="center")
    export(fig,"EventNet_cases",audit)


def export(fig, name, audit):
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=audit/(name+".alignment.json"),
            overlay_svg=audit/(name+".alignment.svg"), tolerance_pt=1.5,
            gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(HERE/(name+".pdf"), dpi=600, facecolor="white")
    fig.savefig(HERE/(name+".svg"), dpi=600, facecolor="white")
    fig.savefig(HERE/(name+".png"), dpi=600, facecolor="white")
    if audit:
        fig.savefig(audit/(name+".tiff"),dpi=600,facecolor="white",pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required for verification.")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir",type=Path)
    audit = parser.parse_args().audit_dir
    if audit:
        audit.mkdir(parents=True,exist_ok=True)
        sys.path.insert(0,str(Path.home()/".codex/skills/nature-figure/scripts"))
    crops = []
    with np.load(MAPS, allow_pickle=False) as cache:
        rows, predictions, evidence = sources(cache)
        for case in CASES:
            crop, item = example(case,rows,predictions,cache)
            crops.append(crop)
            evidence["cases"].append(item)
            print(item["system"],item["name"],item["crop_xyxy"])
    plate(crops,evidence["cases"],audit)
    (HERE/"EventNet_figures.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
