"""Source-only rest label recovery for the original fixed 480-system fold.

Only GrandStaff-LMX and DoReMi training entries are amended. No images or
labels from the target dataset are read. Keep all existing cache files.
"""
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np

import align_source_rests as align
import eventnet_rest_support as renderer
from acl_cohorts import D, DO, GS, KO, OL, ROOT, load, save, sha, validate
from eventnet_dual_panels import SEED
from staff_query_data import strips, TYPES, RATIOS
from summarize_eventnet_dual import DATA, write

OUT = DATA/"source_rests"
ARCHIVE = ROOT/"data/external/doremi-v1/DoReMi_v1.zip"
DOR = ROOT/"outputs/doremi_expanded/manifest.json"
KIND = dict(rest8th=3,restQuarter=4,rest16th=2,restHalf=5,rest32nd=1)
MIN_TEMPLATE = .80


def visible_rests(path):
    return [n for n in ET.parse(path).findall(".//part/measure/note")
            if n.find("rest") is not None and n.get("print-object")!="no"]


def observed(row):
    with np.load(ROOT/row["cache"]) as z:
        labels = {int(k[6:]):z[k] for k in z.files if k.startswith("labels")}
        images = {int(k[2:]):z[k] for k in z.files if k.startswith("im")}
    return images,labels


def prepare():
    m = load(D/"manifest.json")
    f = m["folds"][OL]
    ids = f["train"]["480"]
    assert len(ids)==len(set(ids))==480 and not set(ids)&set(f["val"])
    records = [m["rows"][i] for i in ids]
    assert Counter(r["dataset"] for r in records)=={GS:160,DO:160,KO:160}
    summary = defaultdict(Counter)
    jobs = []
    for row in records:
        domain,i = row["dataset"],row["id"]
        validate(row)
        assert not row["test"] and row["split"]=="train" and domain!=OL
        assert sha(ROOT/row["cache"])==row["cache_sha256"]
        img,labs = observed(row)
        rests = visible_rests(ROOT/row["reference"])
        existing = sum(int(e[2]) for z in labs.values() for e in z)
        summary[domain].update(inputs=1,original_labels=sum(map(len,labs.values())),
                               rest_reference=len(rests),original_rests=existing)
        if domain!=GS or not rests:
            continue
        assert existing==0 and all(n.get("default-x") is None for n in rests)
        assert i==Path(i).name and i.startswith("GrandStaff-LMX_")
        path = OUT/"sources"/(i+".npz")
        path.parent.mkdir(exist_ok=True,parents=True)
        if not path.exists():
            np.savez_compressed(path,**{"im"+str(j):v for j,v in img.items()})
        with np.load(path) as z:
            assert len(z.files)==len(img) and all(np.array_equal(z["im"+str(j)],v) for j,v in img.items())
        tree = ET.parse(ROOT/row["reference"])
        for n,item in enumerate(tree.findall(".//part/measure/note"),1):
            item.set("color",f"#{n:06x}")
        xml = OUT/"render"/(i+".musicxml")
        pdf = xml.with_suffix(".pdf")
        xml.parent.mkdir(exist_ok=True,parents=True)
        payload = ET.tostring(tree.getroot(),encoding="utf-8",xml_declaration=True)
        if not xml.exists():
            xml.write_bytes(payload)
        assert xml.read_bytes()==payload
        if (not pdf.exists() or not pdf.stat().st_size) and not pdf.with_suffix(".failed.json").exists():
            jobs.append({"in":str(xml),"out":str(pdf)})
    for domain,want in ((GS,(931,0)),(DO,(757,33)),(KO,(529,524))):
        assert tuple(summary[domain][k] for k in ("rest_reference","original_rests"))==want
    cfg = dict(driver=sha(Path(__file__)), manifest=sha(D/"manifest.json"), ids=ids,
               original={k:dict(v) for k,v in summary.items()}, training_seed=SEED,
               method="GrandStaff: existing renderer and image alignment, peak >= .80 plus margin >= .05. "
                      "DoReMi: native boxes with no recorded staff, closest staff. Require exact staff/type "
                      "multiplicities per reference, keep ambiguous attributes masked. Skip grid collisions.",
               align=sha(ROOT/"tools/align_source_rests.py"), renderer=sha(ROOT/"tools/eventnet_rest_support.py"),
               strips=sha(ROOT/"tools/staff_query_data.py"), musescore=sha(renderer.MS),
               opencv=cv2.__version__, doremi_zip=sha(ARCHIVE), doremi_manifest=sha(DOR))
    path = OUT/"protocol.json"
    if not path.exists():
        save(path,cfg)
    assert load(path)==cfg
    return records,summary,jobs,sha(path)


def grandstaff(row):
    name = row["id"]
    xml = ROOT/row["reference"]
    if not visible_rests(xml):
        return []
    # Redirect the existing aligner's input paths only. All geometry and tests remain intact.
    with patch.object(align,"OUT",OUT),patch.object(align,"DEST",OUT), \
         patch.object(align,"ET",SimpleNamespace(parse=lambda _: ET.parse(xml))):
        candidates = align.page(name)
    return [(r["staff"],r["x"],r["y"],r["typ"],r["dots"],r["ratio"],r["score"])
            for r in candidates if r["status"]=="aligned" and r["score"]>=MIN_TEMPLATE]


def doremi(row, image, labs, system, page):
    assert system["image_sha256"]==row["image_sha256"] and system["reference_sha256"]==row["reference_sha256"]
    assert int(page.get("pageIndex"))==system["page"]-1
    ox,oy = system["box"][:2]
    sec = strips(ROOT/row["image"],True,False,True)
    assert len(sec)==len(image)==2 and all(im.shape==image[j].shape for j,(im,_) in enumerate(sec))
    xml, candidates = defaultdict(list),defaultdict(list)
    for note in visible_rests(ROOT/row["reference"]):
        s,typ = int(note.findtext("staff","1"))-1, TYPES.index(note.findtext("type"))
        ratio = tuple(int(note.findtext("time-modification/"+key,"1")) for key in ("actual-notes","normal-notes"))
        assert note.find("grace") is None
        xml[s,typ].append((min(3,len(note.findall("dot"))),RATIOS.index(ratio) if ratio in RATIOS else -1))
    reused = 0
    for node in page.findall(".//Node"):
        name = node.findtext("ClassName","")
        if not name.startswith("rest"):
            continue
        typ = KIND[name]
        data = {v.get("key"):v.text for v in node.findall("Data/DataItem")}
        x = int(node.findtext("Left"))+int(node.findtext("Width"))/2-ox
        y = int(node.findtext("Top"))+int(node.findtext("Height"))/2-oy
        near = min((abs((y-geom[1])*geom[2]),j) for j,(_,geom) in enumerate(sec))[1]
        s = int(data.get("staff_id",near))
        left,mid,scale,_ = sec[s][1]
        x,y = (x-left)*scale,64+(y-mid)*scale
        old = "staff_id" in data
        if old:
            assert any(v[2] and abs(x-v[0])<.001 and abs(y-v[1])<.001 for v in labs[s])
            reused += 1
        candidates[s,typ].append((x,y,old))
    assert reused==sum(int(e[2]) for lab in labs.values() for e in lab)
    assert sum(map(len,candidates.values()))==sum(map(len,xml.values()))
    result = []
    for (s,t),locations in candidates.items():
        vals = xml[s,t]
        if len(vals)!=len(locations):
            continue
        dots,ratio = (next(iter(col)) if len(set(col))==1 else -1 for col in zip(*vals))
        result.extend((s,x,y,t,dots,ratio,None) for x,y,old in locations if not old)
    return result

def recover(records,summary,protocol):
    meta = {r["id"]:r for r in load(DOR)}
    extra, event_rows, glyphs, pdfs = {}, [], defaultdict(list), {}
    with ZipFile(ARCHIVE) as archive:
        works = {r["work"] for r in records if r["dataset"]==DO}
        pages = {w:ET.fromstring(archive.read("DoReMi_v1/OMR_XML/"+w+"-layout-0-muscima.xml")).findall("Page")
                 for w in works}
    for row in records:
        domain,i = row["dataset"],row["id"]
        extra[i]=[]
        if domain==KO:
            continue
        images,labs = observed(row)
        if domain==GS:
            additions = grandstaff(row)
            file = OUT/"render"/(i+".pdf")
            if file.exists():
                pdfs[i]=sha(file)
        else:
            system = meta[row["page"]]
            additions = doremi(row,images,labs,system,pages[row["work"]][system["page"]-1])
        occupied = {(j,round(float(y[0])/4),round(float(y[1])/4)) for j,block in labs.items() for y in block}
        for j,x,y,t,d,r,score in additions:
            loc = j,round(x/4),round(y/4)
            if loc in occupied or not len(labs[j]) or not 0<=x<images[j].shape[1] or not 2<=y<125:
                continue
            occupied.add(loc)
            extra[i].append([j,x,y,1,t,d,r,-1,-1,99,0])
            event_rows.append(dict(dataset=domain,id=i,staff=j,x=x,y=y,typ=t,dots=d,ratio=r,score=score))
            glyphs[domain].append((cv2.getRectSubPix(images[j],(36,36),(x,y)),t))
    for domain in (GS,DO):
        examples = glyphs[domain]
        summary[domain]["added"]=len(examples)
        assert examples
        for block in range(0,len(examples),180):
            part = examples[block:block+180]
            board = np.full((82*((len(part)+14)//15),15*70,3),252,dtype=np.uint8)
            for k,(crop,typ) in enumerate(part):
                x,y = (k%15)*70,(k//15)*82
                board[y:y+64,x:x+64] = cv2.resize(255-crop,(64,64))[:,:,None]
                cv2.putText(board,f"{block+k+1} t{typ}",(x+2,y+76),cv2.FONT_HERSHEY_SIMPLEX,
                            .34,(46,44,40),1,cv2.LINE_AA)
            assert cv2.imwrite(str(OUT/f"{domain}_{block}.png"),board)
    count = []
    for domain,c in summary.items():
        final = c["original_rests"]+c["added"]
        assert final<=c["rest_reference"]
        count.append(dict(dataset=domain,**{k:c[k] for k in (
                    "inputs","original_labels","rest_reference","original_rests","added")},final_rests=final))
        print(count[-1],flush=True)
    save(OUT/"labels.json",extra)
    write(OUT/"counts.csv",count)
    write(OUT/"audit.csv",event_rows)
    save(OUT/"complete.json",dict(protocol=protocol,pdfs=pdfs,labels=sha(OUT/"labels.json"),
                                 counts=sha(OUT/"counts.csv"),audit=sha(OUT/"audit.csv")))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    cv2.setNumThreads(1)
    sources,summary,jobs,protocol=prepare()
    print("Source-only recovery",summary,len(jobs),"renders",flush=True)
    if not (OUT/"complete.json").exists():
        # Keep the original cached labels and image even if the local
        # renderer cannot engrave a particular MusicXML fragment.
        with patch.object(renderer,"OUT",OUT):
            for idx in range(0,len(jobs),36):
                chunk = jobs[idx:idx+36]
                try:
                    renderer.render(chunk)
                except RuntimeError as err:
                    for entry in chunk:
                        path = Path(entry["out"])
                        if path.exists() and path.stat().st_size:
                            continue
                        print("Skipping render",path.name,str(err)[:140],flush=True)
                        save(path.with_suffix(".failed.json"),dict(reason=str(err)))
        recover(sources,summary,protocol)
    else:
        marker=load(OUT/"complete.json")
        assert not jobs and marker["protocol"]==protocol and marker["labels"]==sha(OUT/"labels.json")
        print("Verified original recovery.")
