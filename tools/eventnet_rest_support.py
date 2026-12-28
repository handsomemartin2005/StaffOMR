"""Recover rest supervision from the selected OLiMPiC support systems only.

Adapt the project's frozen MuseScore alignment procedure to ACL caches.
No test or development images, new external data, or stored model predictions
are used. No edits to existing NPZ files or event labels.
"""
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch
from xml.etree import ElementTree as ET

import cv2
import numpy as np

import align_source_rests as align
from acl_cohorts import ROOT, D, OL, sha, load, save, validate
from eventnet_dual_panels import CORPUS, SEED
from render_source_rests import MS
from summarize_eventnet_dual import DATA, write


OUT = DATA/"rest_support"
LABELS = OUT/"labels.json"
SIZES = {1:4,5:14,10:34,20:70,50:184}


def prepare():
    m = load(D/"manifest.json")
    assert sha(D/"manifest.json")==load(DATA/"supplement/manifest.json")["source"]
    pages = m["supports"][OL][str(SEED)][:50]
    train = set((CORPUS/"samples.train.txt").read_text().split())
    ids = sum(pages,[])
    assert len(set(ids))==184 and {k:len(sum(pages[:k],[])) for k in SIZES} == SIZES
    assert len({m["rows"][i]["work"] for i in ids})==50
    jobs, systems = [], []
    for n,group in enumerate(pages,1):
        for i in group:
            row = m["rows"][i]
            assert row["dataset"]==OL and row["split"]=="support" and not row["test"]
            validate(row)
            cache = ROOT/row["cache"]
            assert sha(cache)==row["cache_sha256"]
            name = (ROOT/row["image"]).relative_to(CORPUS).with_suffix("").as_posix()
            assert name in train and ROOT/row["reference"]==CORPUS/(name+".musicxml")
            base = name.replace("/","_")
            tree = ET.parse(ROOT/row["reference"])
            notes = tree.findall(".//part/measure/note")
            visible = [v for v in notes if v.get("print-object")!="no"]
            rests = [v for v in visible if v.find("rest") is not None]
            with np.load(cache) as z:
                fields = {k:z[k] for k in z.files if k.startswith("im")}
                labs = [e for k in z.files if k.startswith("labels") for e in z[k]]
            count = sum(int(e[2]) for e in labs)
            xpos = sum(v.get("default-x") is not None for v in rests)
            assert count == xpos == 0
            info = dict(id=i,name=name,order=n,visible=len(visible),rests=len(rests),rest_x=xpos,
                        labels=len(labs),rest_labels=count,cache=sha(cache),xml=row["reference_sha256"])
            if rests:
                src = OUT/"sources"/(base+".npz")
                src.parent.mkdir(parents=True,exist_ok=True)
                if not src.exists():
                    np.savez_compressed(src,**fields)
                with np.load(src) as z:
                    assert set(z.files)==fields.keys() and all(np.array_equal(z[k],v) for k,v in fields.items())
                for j, item in enumerate(notes,1):
                    item.set("color",f"#{j:06x}")
                xml = OUT/"render"/(base+".musicxml")
                pdf = xml.with_suffix(".pdf")
                xml.parent.mkdir(parents=True,exist_ok=True)
                payload = ET.tostring(tree.getroot(),encoding="utf-8",xml_declaration=True)
                if not xml.exists():
                    xml.write_bytes(payload)
                assert xml.read_bytes()==payload
                info["colored"] = sha(xml)
                if not pdf.exists() or not pdf.stat().st_size:
                    jobs.append({"in":str(xml),"out":str(pdf)})
            systems.append(info)
    config = dict(driver=sha(Path(__file__)),align=sha(ROOT/"tools/align_source_rests.py"),
                  renderer=sha(MS),opencv=cv2.__version__,support_manifest=sha(D/"manifest.json"),
                  training=sha(CORPUS/"samples.train.txt"),seed=SEED,systems=systems,
                  recipe="Reuse historical visual alignment, peak >= .64 and separation >= .05. "
                         "Check visibility, exact duration and no already labeled grid cell. "
                         "Discard, never infer, pitch-only targets for new rests.")
    path = OUT/"protocol.json"
    if not path.exists():
        save(path,config)
    assert load(path)==config
    return jobs,systems,sha(path)


def render(jobs):
    for n in range(0,len(jobs),36):
        chunk = jobs[n:n+36]
        content = json.dumps(chunk,ensure_ascii=False)
        batch = OUT/"render"/(Path(chunk[0]["in"]).stem+"_jobs.json")
        if not batch.exists():
            batch.write_text(content,encoding="utf-8")
        assert batch.read_text(encoding="utf-8")==content
        code = subprocess.run([str(MS),"-j",str(batch)],check=False,
                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
                              stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=240,
                              env=None if os.name=="nt" else {**os.environ,"QT_QPA_PLATFORM":"offscreen"})
        missing = [j["out"] for j in chunk if not Path(j["out"]).is_file() or Path(j["out"]).stat().st_size==0]
        if missing:
            raise RuntimeError((code.returncode,missing[:3],code.stderr[-800:]))
        print("Local renders",n+len(chunk),"/",len(jobs),flush=True)


def recover(systems,protocol):
    load_cache = load(D/"manifest.json")["rows"]
    counts, index, allrows, review, pdfs = [], {}, [], [], {}
    for meta in systems:
        n, i, name = meta["order"],meta["id"],meta["name"]
        index[i] = []
        if not meta["rests"]:
            continue
        base = name.replace("/","_")
        pdfs[i] = sha(OUT/"render"/(base+".pdf"))
        with patch.object(align,"DEST",OUT), patch.object(align,"OUT",OUT):
            candidates = align.page(name)
        assert sum(v["status"]!="hidden" for v in candidates)==meta["rests"]
        original = ROOT/load_cache[i]["cache"]
        with np.load(original) as z:
            occupied = {(s,round(float(y[0])/4),round(float(y[1])/4))
                        for s in range(sum(k.startswith("im") for k in z.files)) for y in z["labels"+str(s)]}
            for event in candidates:
                if event["status"]=="aligned":
                    j,x,y = event["staff"],event["x"],event["y"]
                    cell = j,round(x/4),round(y/4)
                    if cell in occupied:
                        event["status"]="collision"
                    elif not len(z["labels"+str(j)]):
                        event["status"]="outside_training_strips"
                    else:
                        occupied.add(cell)
                        assert event["score"]>=.64 and 0<=x<z["im"+str(j)].shape[1]
                        index[i].append([j,x,y,1,event["typ"],event["dots"],event["ratio"],-1,-1,99,0])
                        if n<=5 or len(review)<66:
                            tile = cv2.getRectSubPix(z["im"+str(j)],(60,48),(float(x),float(y)))
                            review.append((tile,len(review)+1,event["typ"],event["score"]))
                allrows.append({k:event.get(k,"") for k in
                                ("sample","id","status","staff","x","y","score","typ","dots","ratio")})
    for k,size in SIZES.items():
        used = [v for v in systems if v["order"]<=k]
        assert len(used)==size and len(set(v["id"] for v in used))==size
        row = dict(pages=k,inputs=size,**{key:sum(v[key] for v in used) for key in
                  ("visible","rests","rest_x","labels","rest_labels")},
                  aligned=sum(len(index[v["id"]]) for v in used))
        row["unresolved"]=row["rests"]-row["aligned"]
        counts.append(row)
        print(row,flush=True)
    assert counts[1]["rests"]==58 and counts[-1]["rests"]==854
    assert sum(len(a) for a in index.values())==sum(r["status"]=="aligned" for r in allrows)
    if review:
        canvas = np.full((((len(review)+7)//8)*121,8*132,3),247,np.uint8)
        for tile,num,typ,score in review:
            u,v=(num-1)%8*132,(num-1)//8*121
            im = cv2.resize(255-tile,(120,96),interpolation=cv2.INTER_LINEAR)
            canvas[v:v+96,u:u+120]=im[:,:,None]
            cv2.circle(canvas,(u+60,v+48),14,(20,100,240),1,cv2.LINE_AA)
            cv2.putText(canvas,f"{num} t{typ} {score:.2f}",(u+3,v+111),
                        cv2.FONT_HERSHEY_SIMPLEX,.41,(55,52,55),1,cv2.LINE_AA)
        assert cv2.imwrite(str(OUT/"review.png"),canvas)
    save(LABELS,index)
    write(OUT/"counts.csv",counts)
    write(OUT/"audit.csv",allrows)
    save(OUT/"complete.json",dict(protocol=protocol,labels=sha(LABELS),pdfs=pdfs,
                                 counts=sha(OUT/"counts.csv"),audit=sha(OUT/"audit.csv")))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    cv2.setNumThreads(1)
    jobs,systems,tag = prepare()
    print("Support files",len(systems),"requiring renders",len(jobs),flush=True)
    if (OUT/"complete.json").exists():
        done = load(OUT/"complete.json")
        assert not jobs and done["protocol"]==tag and done["labels"]==sha(LABELS)
        print("Verified prior support recovery.")
    else:
        render(jobs)
        recover(systems,tag)
