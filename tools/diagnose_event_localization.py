"""Fixed-pair localization and attribute oracles for local score-page pairs."""
import csv
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pypdfium2 as pdfium
import torch
from scipy.optimize import linear_sum_assignment

from evaluate_lieder_pairs import DEST, freeze
from score_cycle_evaluate import write_csv
from staff_query_data import CLEFS, LETTERS, OUT, SPACE, strips
from staff_query_evaluate import Transcriber
from staff_header_reader import HeaderReader

DEST = OUT/"local_song_pairs"

VIEWS = {"pdf": "pdf.png", "rendered": "rendered.png"}
NOTEHEADS = {"Maestro": {ord("œ")}, "Leland": {0xE0A4}}


def xml_page(path):
    root = ET.parse(path).getroot()
    part = root.find("part")
    clefs = {1: 30, 2: 18}
    keys = {1: 0, 2: 0}
    system = 1
    position = 0.0
    seen_measure = False
    notes = []
    for measure in part.findall("measure"):
        if seen_measure and measure.find("print[@new-system='yes']") is not None:
            system += 1
            position = 0.0
        elif not seen_measure:
            position = 0.0
        for el in measure:
            if el.tag == "attributes":
                for item in el.findall("clef"):
                    staff = int(item.get("number", "1"))
                    sign, line = item.findtext("sign"), int(item.findtext("line", "2"))
                    if sign in CLEFS:
                        clefs[staff] = CLEFS[sign] - 2 * (line - 1) + 7 * int(item.findtext("clef-octave-change", "0"))
                for item in el.findall("key"):
                    keys[int(item.get("number", "1"))] = int(item.findtext("fifths", "0"))
            if el.tag != "note":
                continue
            pitch = el.find("pitch")
            if pitch is None:
                continue
            staff = int(el.findtext("staff", "1"))
            if el.get("default-x") is None:
                continue
            step = pitch.findtext("step")
            octave = int(pitch.findtext("octave", "4"))
            alter = int(float(pitch.findtext("alter", "0")))
            token = f"{step}{alter}@{octave}"
            duration = Fraction(int(el.findtext("duration", "0")), max(1, int(part.findtext("measure/attributes/divisions", "1"))))
            notes.append(dict(system=system, staff=staff, x=position + float(el.get("default-x")),
                              y=80 - ((octave * 7 + LETTERS.index(step)) - clefs[staff]) * 4,
                              step=step, octave=octave, alter=alter, pitch=token, duration=duration,
                              key=keys[staff], clef=clefs[staff], measure=measure.get("number")))
        position += float(measure.get("width") or 0)
        seen_measure = True
    return notes


def native_heads(pdf_path, view, pdf_page_number, im_path):
    sections = strips(im_path, True, False, with_warp=True)
    page = pdfium.PdfDocument(pdf_path)[pdf_page_number]
    page_h = page.get_size()[1]
    text = page.get_textpage()
    heads = []
    for i in range(text.count_chars()):
        obj = text.get_textobj(i)
        if obj is None:
            continue
        font = obj.get_font().get_base_name()
        char = text.get_text_range(i, 1)
        if not char or ord(char) not in NOTEHEADS.get(font, set()):
            continue
        x0, y0, x1, y1 = obj.get_bounds()
        xp, yp = (x0 + x1) * 1.25, (page_h - (y0 + y1) * 0.5) * 2.5
        row = min(range(len(sections)), key=lambda k: abs(yp - sections[k][1][1]))
        _, (left, middle, scale, _) = sections[row]
        y_normalized=(yp-middle)*scale+64
        if abs(y_normalized-64)>36:
            continue
        heads.append(dict(system=row//2+1, staff=row%2+1, x=(xp-left)*scale,
                          y=y_normalized, width=(x1-x0)*2.5*scale,
                          height=(y1-y0)*2.5*scale, glyph=ord(char), pdf_x=xp, pdf_y=yp))
    return heads, sections


def fit_system_x(notes, heads):
    x_ref = np.array(sorted(n["x"] for n in notes), dtype=float)
    x_pdf = np.array(sorted(h["x"] for h in heads), dtype=float)
    if len(x_ref) < 2 or len(x_pdf) < 2:
        return None
    q = np.linspace(0, 1, min(len(x_ref), len(x_pdf)))
    ref = np.quantile(x_ref, q)
    obs = np.quantile(x_pdf, q)
    slope, intercept = np.polyfit(ref, obs, 1)
    residual = np.abs(obs - (slope*ref+intercept))
    return float(slope), float(intercept), float(np.median(residual)), float(np.quantile(residual,.9))


def assign_reference_heads(notes, heads):
    if len(notes) < 2 or len(heads) < 2:
        return [], None
    x_ref = np.array(sorted(n["x"] for n in notes), dtype=float)
    x_pdf = np.array(sorted(h["x"] for h in heads), dtype=float)
    q = np.linspace(0, 1, min(len(x_ref), len(x_pdf)))
    slope, intercept = np.polyfit(np.quantile(x_ref,q), np.quantile(x_pdf,q), 1)
    for n in notes:
        n["x_aligned"] = slope*n["x"]+intercept
        n["grid"] = round((80-n["y"])/4)
    d = np.array([[(n["x_aligned"]-h["x"])**2 + .5*(n["y"]-h["y"])**2
                   for h in heads] for n in notes])
    ni, hi = linear_sum_assignment(d)
    distances = np.sqrt((np.array([[n["x_aligned"]-h["x"] for h in heads] for n in notes])[ni,hi])**2+
                        (np.array([[n["y"]-h["y"] for h in heads] for n in notes])[ni,hi])**2)
    matched = []
    for a,b,dist in zip(ni,hi,distances):
        if dist <= 4.0:
            heads[b]["ref"] = notes[a]
            heads[b]["geometry_error"] = float(dist)
            matched.append((notes[a],heads[b]))
    return matched, (float(slope),float(intercept),float(np.median(distances)),float(np.quantile(distances,.9)))


def match_candidates(events, heads):
    if not events or not heads:
        return []
    d = np.array([[(e["x"]-h["x"])**2+(e["y"]-h["y"])**2 for h in heads] for e in events])
    ei,hi=linear_sum_assignment(d)
    return [(events[a],heads[b],float(np.sqrt(d[a,b]))) for a,b in zip(ei,hi)
            if np.sqrt(d[a,b])<=6.0 and "ref" in heads[b]]


def audit_page(reader, row):
    folder = DEST/row["page"]
    xml_notes = xml_page(folder/"reference.musicxml")
    output = []
    for view, image_name in VIEWS.items():
        image_path = folder/image_name
        source_pdf = (Path("data/musicxml_examples/xmlsamples")/(row["work"]+".pdf") if view=="pdf"
                      else folder/"musescore.pdf")
        heads, sections = native_heads(source_pdf, view, int(row["page"].rsplit("_p",1)[1])-1 if view=="pdf" else 0, image_path)
        events, headers = reader.image(image_path)
        for system in sorted({n["system"] for n in xml_notes}):
            for staff in (1,2):
                h=[dict(x) for x in heads if x["system"]==system and x["staff"]==staff]
                n=[dict(x) for x in xml_notes if x["system"]==system and x["staff"]==staff]
                fixed,fit=assign_reference_heads(n,h)
                assigned=[head for _,head in fixed]
                cand=[e for e in events["C"] if e["kept"] and e["staff"]==(system-1)*2+staff]
                matched=match_candidates(cand,assigned)
                if fit:
                    print(row["page"],view,system,staff,"ref",len(n),"glyph",len(h),"aligned",len(fixed),
                        "candidate",len(cand),"pairs",len(matched),"fit",tuple(round(v,2) for v in fit),flush=True)
                for ev,head,loc_error in matched:
                    gold=head["ref"]
                    output.append(dict(page=row["page"],work=row["work"],view=view,system=system,staff=staff,
                        x=ev["x"],y=ev["y"],gold=gold["pitch"],pred=ev["pitch"],gold_duration=str(gold["duration"]),
                        pred_duration=ev["duration"],key_gold=gold["key"],key_pred=int(headers[(system-1)*2+staff-1]["C"]),
                        loc_error=loc_error,geometry_error=head["geometry_error"],
                        predicted_grid=round((80-ev["y"])/4),predicted_alter=ev["attributes"][4]-2,
                        gold_grid=gold["grid"],head_y=head["y"],
                        duration_ok=ev["duration"]==str(gold["duration"]),
                        pitch_ok=ev["pitch"]==gold["pitch"],key_ok=int(headers[(system-1)*2+staff-1]["C"])==gold["key"],
                        event=ev))
    return output


def main():
    freeze(DEST)
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high");cv2.setNumThreads(1)
    reader=HeaderReader(Transcriber())
    records=json.loads((DEST/"source.json").read_text(encoding="utf-8"))
    rows=[]
    for r in records:
        rows.extend(audit_page(reader,r))
    write_csv(DEST/"localization_pairs.csv",rows)
    print("fixed pairs",len(rows),flush=True)


if __name__=="__main__":
    main()
