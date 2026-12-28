"""Permanent ten-page-per-dataset panel. Hashes freeze every image and reference."""
from collections import defaultdict,Counter
import hashlib,io,json,random,re
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image,ImageOps
from staff_query_data import ROOT,OUT,CORPUS,save

DEST=ROOT/"outputs/ten_per_dataset"
MANIFEST=DEST/"manifest.json"
SEED=20261202


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def component(image,ref,kind):
    return dict(image=image.relative_to(ROOT).as_posix(),reference=ref.relative_to(ROOT).as_posix(),format=kind,
                image_sha256=digest(image),reference_sha256=digest(ref))


def panel():
    if MANIFEST.exists():
        rows=json.loads(MANIFEST.read_text())["pages"]
        verify(rows)
        return rows
    rng=random.Random(SEED);rows=[]
    extracted=DEST/"source";extracted.mkdir(parents=True,exist_ok=True)
    def add(dataset,page,unit,items):
        rows.append(dict(dataset=dataset,page=page,unit=unit,items=items))
    def choose(items):
        return sorted(rng.sample(sorted(items),10))
    samples=ROOT/"data/ijcv_samples"
    for ds,sub,suffix,refext in [("GrandStaff-LMX","grandstaff-lmx-test200-flat",".jpg",".musicxml"),
                                ("FP-GrandStaff","fp-grandstaff-test24",".png",".ekern.txt"),
                                ("Polish Scores","polish-scores-test24",".png",".ekern.txt")]:
        for p in choose((samples/sub).glob("*"+suffix)):
            add(ds,p.stem,"system excerpt" if ds=="GrandStaff-LMX" else "page",
                [component(p,p.with_suffix(refext),"xml" if refext==".musicxml" else "ekern")])
    groups=defaultdict(list)
    split=json.loads((OUT/"development.json").read_text())
    exclude={n.split("/")[1] for k in ("train","validation") for n in split[k]}
    for name in (CORPUS/"samples.test.txt").read_text().split():
        if name.split("/")[1] not in exclude:
            groups[name.rsplit("-s",1)[0]].append(name)
    for group in choose(groups):
        names=sorted(groups[group],key=lambda n:int(n.rsplit("-s",1)[1]))
        add("OLiMPiC",group.replace("/","_"),"source page, distributed systems",
            [component(CORPUS/(n+".png"),CORPUS/(n+".musicxml"),"xml") for n in names])
    data=pq.ParquetFile(next((ROOT/"data/external/debussy_omr/data").glob("*.parquet")))
    reserved={r["group"] for r in json.loads((OUT/"final/evaluation_manifest.json").read_text())
              if r["domain"]=="debussy" and r["suite"]=="confirmation"}
    meta=data.read(columns=["document_id","folio","system_number","filename"]).to_pylist()
    eligible=defaultdict(list)
    for i,r in enumerate(meta):
        if r["document_id"] not in reserved:eligible[(r["document_id"],r["folio"])].append(i)
    chosen=choose(eligible);ids={i for k in chosen for i in eligible[k]}
    items={};offset=0
    for batch in data.iter_batches(batch_size=12):
        for j in range(batch.num_rows):
            i=offset+j
            if i not in ids:continue
            r=batch.slice(j,1).to_pylist()[0];p=extracted/(r["filename"]+".png")
            gray=ImageOps.autocontrast(Image.open(io.BytesIO(r["image"]["bytes"])).convert("L"),cutoff=1)
            gray.point([round(255*(v/255)**3) for v in range(256)]).save(p)
            ref=p.with_suffix(".musicxml");ref.write_text(r["musicxml"],encoding="utf-8")
            items[i]=component(p,ref,"xml")
        offset+=batch.num_rows
    for k in chosen:
        add("Debussy",f"{k[0]}_f{k[1]}","source folio, distributed systems",
            [items[i] for i in sorted(eligible[k],key=lambda j:meta[j]["system_number"])])
    base=ROOT/"data/muscima_pp";ann=base/"MUSCIMA-pp_v2.0/v2.0/data/annotations"
    used=set(sum(json.loads((OUT/"hand_split.json").read_text()).values(),[]))
    for name in choose({p.stem for p in ann.glob("*.xml")}-used):
        p=extracted/(name+".png")
        ImageOps.invert(Image.open(base/"CVC_MUSCIMA_PP_Annotated-Images/fulls"/(name+".png")).convert("L")).save(p)
        add("MUSCIMA++",name,"unused annotated page",[component(p,ann/(name+".xml"),"muscima")])
    base=ROOT/"ds2_dense/ds2_dense";data=json.loads((base/"deepscores_test.json").read_bytes())
    eligible={r["filename"]:r for r in data["images"] if (base/"images"/r["filename"]).is_file()}
    for name in choose(eligible):
        r=eligible[name];ref=extracted/(Path(name).stem+".symbols.json")
        save(ref,[dict(label=data["categories"][a["cat_id"][0]]["name"],bbox=a["a_bbox"],comments=a["comments"])
                  for j in r["ann_ids"] for a in [data["annotations"][j]]])
        add("DeepScoresV2",Path(name).stem,"page",[component(base/"images"/name,ref,"symbols")])
    verify(rows)
    save(MANIFEST,dict(seed=SEED,pages=rows))
    return rows


def verify(rows):
    counts=Counter(r["dataset"] for r in rows)
    assert set(counts)=={"GrandStaff-LMX","FP-GrandStaff","Polish Scores","OLiMPiC","Debussy","MUSCIMA++","DeepScoresV2"}
    assert set(counts.values())=={10} and len({(r["dataset"],r["page"]) for r in rows})==len(rows)
    hashes=set()
    for r in rows:
        assert r["items"]
        for i in r["items"]:
            assert digest(ROOT/i["image"])==i["image_sha256"] and digest(ROOT/i["reference"])==i["reference_sha256"]
            assert i["image_sha256"] not in hashes
            hashes.add(i["image_sha256"])


if __name__=="__main__":
    rows=panel()
    print(Counter(r["dataset"] for r in rows),sum(len(r["items"]) for r in rows))
