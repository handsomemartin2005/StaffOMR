"""Build a local, data-free evidence bundle from the verified EventNet summaries."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"acl_release/results/eventnet_improvement"
OUT=ROOT/"outputs/acl_transfer/eventnet_dual"
BUNDLE=OUT/"EventNet_results.zip"
TOP={"README_zh.md","METHOD_zh.md","compare.html","EventNet_brief.pdf","eventnet_table.tex",
     "recount.py","recount_rests.py","recount_routing.py",
     "routing_counts.json.gz","routing_protocol.json",
     "page_counts.json.gz","protocol_summary.json","rest_counts.json.gz","rest_protocol.json"}
TABLES={"olimpic_10page","olimpic_407page","olimpic_dev375","olimpic_subsets","olimpic_lowshot",
        "cross_dataset_10units","runtime_cost","rhythm","paired","memory_controls","zeus_sensitivity",
        "visual_pilot","target_exposure","five_page_durations","pitch_duration_gap",
        "rest_repair","rest_paired","rest_support","source_rest_support","rest_zeus","rest_subsets","rest_rhythm",
        "routing","routing_paired"}
PACKED={"blocks.csv","correctness.json","timing.json","repair.json"}
FIG={"plot.py","work_differences.csv","README.md"}
FIG.update(f"OLiMPiC_{n}.{ext}" for n in (10,407) for ext in ("pdf","svg","png","alignment.json"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assets():
    planned=TOP|{s+".csv" for s in TABLES}|{"packed/"+s for s in PACKED}|{"figure/"+s for s in FIG}
    included=[]
    for name in sorted(planned):
        f=BASE/name
        assert f.is_file() and f.stat().st_size>0 and f.resolve().is_relative_to(BASE.resolve()),name
        if f.suffix not in (".png",".pdf"):
            content=f.read_bytes()
            if name.endswith(".gz"):
                content=gzip.decompress(content)
            text=content.decode("utf-8-sig")
            assert not re.search(r"(?i)(?:[A-Z]:[\\/]+(?:Users|PyCharmPojects)|/home/[^/]+/|file:///)",text),name
            assert not re.search(r"(?i)(?:data:image/|data:audio/|[A-Za-z0-9_]+_SECRET\s*=)",text),name
            if name.endswith((".json",".gz")):
                json.loads(text)
            if name.endswith(".md"):
                for target in re.findall(r"\]\(([^)]+)\)",text):
                    rel=(f.parent/target.split("#")[0]).resolve().relative_to(BASE.resolve()).as_posix()
                    assert rel in planned,(name,rel)
        if f.suffix==".csv":
            with f.open(encoding="utf-8-sig",newline="") as fp:
                rd=csv.DictReader(fp)
                assert not (set(rd.fieldnames)&{"image","input_path","reference_file","file","xml","source_path"})
                assert all(None not in r for r in rd)
        included.append(name)
    return included


def validate(path,names):
    with ZipFile(path) as z, tempfile.TemporaryDirectory() as td:
        root=Path(td)
        assert z.namelist()==names and z.testzip() is None
        for name in names:
            dest=root/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(z.read(name))
            assert sha(dest)==sha(BASE/name)
        for script in ("recount.py","recount_rests.py","recount_routing.py"):
            run=subprocess.run([sys.executable,"-I","-B",str(root/script)],cwd=root,check=True,
                               capture_output=True,encoding="utf-8")
            print(run.stdout.splitlines()[-1],flush=True)
        print("Verified extracted files in isolation",len(names))


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    names=assets()
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        stage=Path(td)/BUNDLE.name
        with ZipFile(stage,"w",compression=ZIP_DEFLATED,compresslevel=9) as z:
            for name in names:
                z.write(BASE/name,name)
        validate(stage,names)
        stage.replace(BUNDLE)
    print(BUNDLE,BUNDLE.stat().st_size,sha(BUNDLE),flush=True)


if __name__=="__main__":
    main()
