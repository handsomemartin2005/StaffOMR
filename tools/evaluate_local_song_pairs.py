"""Compare two digital editions of the ten local voice-and-piano example pages."""
import argparse
import copy
import json
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pypdfium2 as pdfium
import torch
from PIL import Image, ImageDraw, ImageOps

from evaluate_lieder_pairs import digest, freeze, key_report, report, score_page
from score_cycle_evaluate import write_csv
from staff_header_reader import HeaderReader
from staff_query_data import OUT, ROOT, locate
from staff_query_evaluate import Transcriber

SOURCE = ROOT/"data/musicxml_examples/xmlsamples"
DEST = OUT/"local_song_pairs"
MSCORE = Path("C:/Program Files/MuseScore 4/bin/MuseScore4.exe")


def piano_page(root, part_id, start, end):
    page = copy.deepcopy(root)
    for parts, tag in [(page,"part"), (page.find("part-list"),"score-part")]:
        for part in parts.findall(tag):
            if part.get("id") != part_id:
                parts.remove(part)
    part = page.find("part")
    measures = part.findall("measure")
    # Carry active clefs, key, meter, staff count and divisions across a page break.
    inherited = {}
    for m in measures[:start]:
        for a in m.findall("attributes/*"):
            inherited[a.tag,a.get("number")] = copy.deepcopy(a)
    if start:
        first = measures[start]
        attrs = first.find("attributes")
        if attrs is None:
            attrs = ET.Element("attributes")
            first.insert(0,attrs)
        present = {(a.tag,a.get("number")) for a in attrs}
        for k, a in reversed(list(inherited.items())):
            if k not in present:
                attrs.insert(0,a)
        for marker in first.findall("print"):
            marker.attrib.pop("new-page",None)
    for m in measures[:start]+measures[end:]:
        part.remove(m)
    return page


def prep():
    DEST.mkdir(parents=True,exist_ok=True)
    batch, rows = [], []
    for src in sorted(SOURCE.glob("*.pdf")):
        xml = src.with_suffix(".musicxml")
        if not xml.exists():
            continue
        root = ET.parse(xml).getroot()
        parts = root.findall("part-list/score-part")
        if [p.findtext("part-name") for p in parts] != ["Voice","Piano"]:
            continue
        part_id = parts[1].get("id")
        measures = root.find(f"part[@id='{part_id}']").findall("measure")
        starts = [0]+[i for i,m in enumerate(measures) if i and m.find("print[@new-page='yes']") is not None]
        with pdfium.PdfDocument(src) as doc:
            assert len(doc)==len(starts)
            for i,(a,b) in enumerate(zip(starts,starts[1:]+[len(measures)])):
                folder=DEST/f"{src.stem}_p{i+1}"
                folder.mkdir(exist_ok=True)
                ref=folder/"reference.musicxml"
                ET.ElementTree(piano_page(root,part_id,a,b)).write(ref,encoding="utf-8",xml_declaration=True)
                page=doc[i]
                page.render(scale=2.5).to_pil().convert("L").save(folder/"original.png")
                batch.append({"in":str(ref),"out":str(folder/"musescore.pdf")})
                rows.append(dict(page=folder.name,work=src.stem,piano_parts=part_id,first=measures[a].get("number"),
                    last=measures[b-1].get("number"),systems=1+sum(m.find("print[@new-system='yes']") is not None for m in measures[a+1:b]),
                    source_pdf_sha256=digest(src),source_xml_sha256=digest(xml),
                    pdf_image_objects=sum(o.type==3 for o in page.get_objects())))
    assert len(rows)==10
    jobs=DEST/"render_jobs.json"
    jobs.write_text(json.dumps(batch),encoding="utf-8")
    subprocess.run([str(MSCORE),"-j",str(jobs)],check=True,timeout=180)
    for row in rows:
        folder=DEST/row["page"]
        with pdfium.PdfDocument(folder/"musescore.pdf") as doc:
            assert len(doc)==1,folder
            doc[0].render(scale=2.5).to_pil().convert("L").save(folder/"rendered.png")
        row["reference_sha256"]=digest(folder/"reference.musicxml")
    (DEST/"source.json").write_text(json.dumps(rows,indent=2))


def mask(rows):
    montage = Image.new("RGB",(5*360,4*455),"white")
    drawer = ImageDraw.Draw(montage)
    for i,r in enumerate(rows):
        folder=DEST/r["page"]
        img=np.array(Image.open(folder/"original.png"))
        lines=locate(255-img)
        systems=r["systems"]
        print(folder.name,"systems",systems,"detected",len(lines),"centres",[round(g.mean()) for g in lines],flush=True)
        # See the visual audit for source layouts with a piano-only introduction.
        sizes=SYSTEM_SIZES.get(folder.name,[3]*systems)
        assert len(lines)==sum(sizes),folder
        start=0
        for size in sizes:
            if size==3:
                g=lines[start]
                top=0 if start==0 else round((lines[start-1][-1]+g[0])/2)
                bottom=round((g[-1]+lines[start+1][0])/2)
                img[top:bottom]=255
            start+=size
        Image.fromarray(img).save(folder/"pdf.png")
        for j,view in enumerate(["pdf","rendered"]):
            with Image.open(folder/(view+".png")) as im:
                thumb=ImageOps.contain(im,(355,435)).convert("RGB")
            x=(i%5)*360
            y=(2*(i//5)+j)*455
            montage.paste(thumb,(x,y+15))
            drawer.text((x,y),folder.name+" "+view,fill="black")
        for name in ("pdf","rendered"):
            r[name+"_sha256"]=digest(folder/(name+".png"))
    montage.save(DEST/"page_pairs.jpg",quality=92)
    write_csv(DEST/"manifest.csv",rows)


SYSTEM_SIZES = {work+"_p1":[2,3,3,3] for work in ("MozaChloSample","MozaVeilSample","SchbAvMaSample")}


def evaluate(rows):
    freeze(DEST)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    model=HeaderReader(Transcriber())
    pages,headers=[],[]
    for r in rows:
        scores,hs=score_page(model,DEST/r["page"],r)
        pages.extend(scores)
        headers.extend(hs)
    write_csv(DEST/"page_counts.csv",pages)
    write_csv(DEST/"headers.csv",headers)
    write_csv(DEST/"key_metrics.csv",key_report(headers))
    report(pages,DEST)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare",action="store_true")
    args=cli.parse_args()
    if args.prepare:
        prep()
    rows=json.loads((DEST/"source.json").read_text())
    mask(rows)
    evaluate(rows)
