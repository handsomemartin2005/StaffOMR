"""Score all local benchmark test images with frozen weights and matched decoder controls."""
import copy
import io
import json
from collections import Counter
from xml.etree import ElementTree as ET

import cv2
import pyarrow.parquet as pq
import pypdfium2 as pdfium
import torch
from PIL import Image, ImageOps

from evaluate_full_header import reference, symbol_keys
from rebuttal_metrics import xml_root
from evaluate_lieder_pairs import digest, freeze
from staff_header_reader import HeaderReader
from staff_query_data import ROOT, OUT, CORPUS
from staff_query_evaluate import Transcriber

DEST = OUT / "all_local_test"
SOURCE = DEST / "source"
FLAT = ROOT / "data/ijcv_samples"


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def inventory():
    rows = []
    def add(ds, image, ref, fmt, unit, split="test"):
        rows.append(dict(dataset=ds, sample=image.stem, unit=unit, split=split,
                         image=str(image.relative_to(ROOT)), reference=str(ref.relative_to(ROOT)), format=fmt,
                         image_sha256=digest(image), reference_sha256=digest(ref)))
    for im in sorted((FLAT/"grandstaff-lmx-test200-flat").glob("*.jpg")):
        add("GrandStaff-LMX",im,im.with_suffix(".musicxml"),"xml",im.stem)
    for ds,sub in [("FP-GrandStaff","fp-grandstaff"),("Polish Scores","polish-scores"),("Debussy","external/debussy_omr")]:
        folder=SOURCE/ds
        folder.mkdir(parents=True,exist_ok=True)
        par=pq.ParquetFile(next((ROOT/"data"/sub/"data").glob("test*.parquet")))
        idx=0
        for batch in par.iter_batches(batch_size=8):
            for r in batch.to_pylist():
                name=r.get("filename",f"test_{idx:04d}")
                image=folder/(name+".png")
                src=Image.open(io.BytesIO(r["image"]["bytes"]))
                if ds=="Debussy":
                    src=ImageOps.autocontrast(src.convert("L"),cutoff=1).point([round(255*(v/255)**3) for v in range(256)])
                src.save(image,compress_level=1)
                is_xml="musicxml" in r
                ref=image.with_suffix(".musicxml" if is_xml else ".ekern.txt")
                ref.write_text(r["musicxml"] if is_xml else r["transcription"],encoding="utf-8")
                add(ds,image,ref,"xml" if is_xml else "ekern",name.rsplit("_system_",1)[0] if is_xml else name)
                idx+=1
        assert idx==par.metadata.num_rows
    split=json.loads((OUT/"development.json").read_bytes())
    seen={n.split("/")[1] for k in ("train","validation") for n in split[k]}
    for name in (CORPUS/"samples.test.txt").read_text().split():
        work=name.split("/")[1]
        add("OLiMPiC",CORPUS/(name+".png"),CORPUS/(name+".musicxml"),"xml",name.rsplit("-s",1)[0],
            "development_work" if work in seen else "unseen_work")
        rows[-1]["sample"]=name.replace("/","_")
    folder=SOURCE/"MUSCIMA++"
    folder.mkdir(parents=True,exist_ok=True)
    base=ROOT/"data/muscima_pp"
    split=json.loads((OUT/"hand_split.json").read_bytes())
    for ref in sorted((base/"MUSCIMA-pp_v2.0/v2.0/data/annotations").glob("*.xml")):
        image=folder/(ref.stem+".png")
        ImageOps.invert(Image.open(base/"CVC_MUSCIMA_PP_Annotated-Images/fulls"/image.name).convert("L")).save(image,compress_level=1)
        add("MUSCIMA++",image,ref,"muscima",ref.stem,next((k for k,v in split.items() if ref.stem in v),"unused"))
    base=ROOT/"ds2_dense/ds2_dense"
    data=json.loads((base/"deepscores_test.json").read_bytes())
    for r in data["images"]:
        image=base/"images"/r["filename"]
        annotations=[data["annotations"][j] for j in r["ann_ids"]]
        ref=SOURCE/"DeepScoresV2"/(image.stem+".json")
        save(ref,[dict(label=data["categories"][a["cat_id"][0]]["name"],bbox=a["a_bbox"],comments=a["comments"]) for a in annotations])
        add("DeepScoresV2",image,ref,"symbols",image.stem)
    for rec in json.loads((OUT/"local_song_pairs/source.json").read_bytes()):
        folder=OUT/"local_song_pairs"/rec["page"]
        for view in ("pdf","rendered"):
            add("Song-"+view,folder/(view+".png"),folder/"reference.musicxml","xml",folder.name,"diagnostic")
            rows[-1]["sample"]=folder.name
    rows.extend(example_pages())
    assert len({(r["dataset"],r["sample"]) for r in rows})==len(rows)
    save(DEST/"manifest.json",rows)
    return rows


def example_pages():
    rows=[]
    folder=SOURCE/"MusicXML-examples"
    folder.mkdir(parents=True,exist_ok=True)
    for ref in sorted((ROOT/"data/musicxml_examples/xmlsamples").glob("*.musicxml")):
        root=xml_root(ref)
        pdf=ref.with_suffix(".pdf")
        images=[]
        if pdf.exists():
            with pdfium.PdfDocument(pdf) as doc:
                for i,page in enumerate(doc):
                    image=folder/f"{ref.stem}_p{i+1}.png"
                    page.render(scale=2.5).to_pil().convert("L").save(image)
                    images.append(image)
        else:
            images.append(ref.with_suffix(".png"))
        for i,image in enumerate(images):
            excerpt=copy.deepcopy(root)
            for part in excerpt.findall("part"):
                measures=part.findall("measure")
                bounds=[0]+[j for j,m in enumerate(measures) if j and m.find("print[@new-page='yes']") is not None]+[len(measures)]
                assert len(bounds)==len(images)+1,(ref,bounds)
                selected=measures[bounds[i]:bounds[i+1]]
                if i and selected[0].find("attributes/divisions") is None:
                    previous=[m.findtext("attributes/divisions") for m in measures[:bounds[i]] if m.find("attributes/divisions") is not None]
                    if previous:
                        attrs=selected[0].find("attributes")
                        if attrs is None:
                            attrs=ET.Element("attributes")
                            selected[0].insert(0,attrs)
                        ET.SubElement(attrs,"divisions").text=previous[-1]
                for m in measures[:bounds[i]]+measures[bounds[i+1]:]:
                    part.remove(m)
            name=f"{ref.stem}_p{i+1}"
            out=folder/(name+".musicxml")
            ET.ElementTree(excerpt).write(out,encoding="utf-8",xml_declaration=True)
            rows.append(dict(dataset="MusicXML-examples",sample=name,unit=name,split="all_score_parts",
                             image=str(image.relative_to(ROOT)),reference=str(out.relative_to(ROOT)),format="xml",
                             image_sha256=digest(image),reference_sha256=digest(out)))
    return rows


def projected(counter, idx):
    out=Counter()
    for pair,n in counter.items():
        out[pair[idx]]+=n
    return out


def score(gold, tokens):
    pred=Counter(tokens)
    p,g=projected(pred,0),projected(gold,0)
    return dict(gold=gold.total(),pred=pred.total(),joint=(gold&pred).total(),pitch=(g&p).total(),
                duration=(projected(pred,1)&projected(gold,1)).total(),gold_rest=g["R"],pred_rest=p["R"],
                joint_rest=sum(n for (pitch,d),n in (gold&pred).items() if pitch=="R"))


def predict(reader,row):
    events,headers=reader.image(ROOT/row["image"])
    before=[e for e in events["base"] if e["kept"]]
    current=[e for e in events["C"] if e["kept"]]
    assert [(e["staff"],e["x"],e["y"],e["duration"]) for e in before]==[(e["staff"],e["x"],e["y"],e["duration"]) for e in current]
    values=[]
    for b,e in zip(before,current):
        p=e["pitch"]
        only=p
        if p!="R":
            k=headers[e["staff"]-1]["C"]
            alter=int(p[0] in "FCGDAEB"[:max(0,k)])-int(p[0] in "BEADGCF"[:max(0,-k)])
            only=p[0]+str(alter)+"@"+p.split("@")[1]
        values.append([e["staff"],e["x"],e["y"],b["pitch"],p,only,e["duration"]])
    return dict(events=values,headers=[h["C"] for h in headers])


def run():
    DEST.mkdir(parents=True,exist_ok=True)
    freeze(DEST)
    assert json.loads((DEST/"frozen.json").read_bytes())==json.loads((OUT/"local_song_pairs/frozen.json").read_bytes())
    rows=json.loads((DEST/"manifest.json").read_bytes()) if (DEST/"manifest.json").exists() else inventory()
    print(Counter(r["dataset"] for r in rows),flush=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    reader=HeaderReader(Transcriber())
    errors=[]
    for i,r in enumerate(rows,1):
        path=DEST/"predictions"/r["dataset"]/(r["sample"]+".json")
        try:
            if not path.exists():
                save(path,predict(reader,r))
        except Exception as exc:
            errors.append((r["dataset"],r["sample"],repr(exc)))
            print("error",errors[-1],flush=True)
        if i%100==0 or i==len(rows):
            print(i,len(rows),r["dataset"],flush=True)
    save(DEST/"inference_errors.json",errors)
    if errors:
        raise RuntimeError(f"{len(errors)} incomplete predictions")


if __name__=="__main__":
    run()
