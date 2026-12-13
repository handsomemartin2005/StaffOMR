"""Evaluate reviewed page pairs from the pinned piano-only OpenScore Lieder release."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from evaluate_full_header import counts
from rebuttal_metrics import musicxml_element_events, xml_root
from score_cycle_evaluate import write_csv
from staff_header_reader import HeaderReader
from staff_query_data import OUT
from staff_query_evaluate import Transcriber

VIEWS = {"rendered": "image_mscore", "pdf": "image_imslp"}
REV = "23aeec1819f459e22fc27e1950b19a8e5187fc33"
DEST = OUT / "openscore_lieder"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(dest):
    dino = next((Path.home()/".cache/huggingface/hub/models--facebook--dinov2-small/snapshots").iterdir())
    weights = [OUT/"best.pt", OUT/"hand.pt", OUT/"pitch_audit/accidental.pt",
               OUT/"full_header/head.pt", dino/"model.safetensors", dino/"config.json"]
    state = {str(p): digest(p) for p in weights}
    dest.mkdir(parents=True, exist_ok=True)
    lock = dest/"frozen.json"
    if lock.exists() and json.loads(lock.read_text()) != state:
        raise ValueError("Model weights or encoder configuration differ from the frozen run")
    lock.write_text(json.dumps(state, indent=2))


def prepare(parquet, dest):
    table = pq.read_table(parquet)
    names = table["filename"].to_pylist()
    if len(names) != 64 or len(set(names)) != 64:
        raise ValueError("Expected 64 unique page records")
    source = {"dataset":"guang-yang/OpenScore-Lieder","requested_revision":REV,
              "local_sha256":digest(parquet),"filenames":names}
    manifest = dest/"source.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != source:
        raise ValueError("The local data differ from the previously prepared page pairs")
    manifest.write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    review = []
    for i, row in enumerate(table.to_pylist()):
        folder = dest/f"p{i:02d}"
        folder.mkdir(exist_ok=True)
        for view, field in VIEWS.items():
            with Image.open(io.BytesIO(row[field]["bytes"])) as im:
                im.save(folder/f"{view}.png")
        ref = folder/"reference.musicxml"
        ref.write_text(row["musicxml"], encoding="utf-8")
        root = xml_root(ref)
        parts = {p.get("id"): p.findtext("part-name") for p in root.findall("part-list/score-part")}
        review.append(dict(page=folder.name, filename=row["filename"], work="", status="pending",
                           piano_parts="", pdf_source="", boundary_and_content_notes="",
                           xml_parts=json.dumps(parts, ensure_ascii=False),
                           xml_page_breaks=len(root.findall(".//print[@new-page='yes']")),
                           written_accidentals=len(root.findall(".//note/accidental"))))
    if not (dest/"review.csv").exists():
        write_csv(dest/"review.csv", review)


def score_page(reader, folder, record):
    root = xml_root(folder/"reference.musicxml")
    keep = set(record["piano_parts"].split())
    if not keep or not keep <= {p.get("id") for p in root.findall("part")}:
        raise ValueError(f"Missing or invalid piano part IDs on {folder.name}")
    for part in root.findall("part"):
        if part.get("id") not in keep:
            root.remove(part)
    gold = Counter((e.pitch, str(e.duration)) for e in musicxml_element_events(root, implicit_rest=False))
    gold_d = Counter()
    for (_, duration), n in gold.items():
        gold_d[duration] += n
    rows, headers = [], []
    keys = {int(k.text) for k in root.findall(".//key/fifths")}
    # Use a single key only when the reviewed page has a constant, explicit signature.
    constant = next(iter(keys)) if len(keys) == 1 and all(
        p.find("measure/attributes/key/fifths") is not None for p in root.findall("part")) else None
    for view in VIEWS:
        events, sigs = reader.image(folder/f"{view}.png")
        for i, sig in enumerate(sigs, 1):
            headers.append(dict(page=folder.name, view=view, staff=i, reference=constant,
                                fixed_header_readout=sig["A"], full_header=sig["C"],
                                slot_x=sig["slot_x"], slot_staff_steps=sig["slot_staff_steps"]))
        for method in ("base", "C"):
            ev = [e for e in events[method] if e["kept"]]
            stats = counts(gold, ev, Counter())
            stats.pop("base_tp")
            stats.pop("retained")
            durations = Counter(e["duration"] for e in ev)
            rows.append(dict(page=folder.name, work=record["work"], view=view, method=method,
                             key=constant, **stats, duration=(gold_d & durations).total()))
    return rows, headers


def key_report(headers):
    rows = []
    for view in VIEWS:
        known = [h for h in headers if h["view"] == view and h["reference"] is not None]
        for field in ("fixed_header_readout", "full_header"):
            for label, lower, upper in [("all",0,7),("0",0,0),("1-2",1,2),("3-4",3,4),("5-7",5,7)]:
                group = [h for h in known if lower <= abs(h["reference"]) <= upper]
                if group:
                    rows.append(dict(view=view, readout=field, key_group=label, detected_staves=len(group),
                        exact=sum(h[field]==h["reference"] for h in group)/len(group),
                        count_correct=sum(abs(h[field])==abs(h["reference"]) for h in group)/len(group),
                        direction_correct=sum(np.sign(h[field])==np.sign(h["reference"]) for h in group)/len(group)))
    return rows


def report(rows, dest):
    metrics = {"event_f1": ("joint", "total", 200), "pitch_f1": ("pitch", "total", 200),
               "duration_f1": ("duration", "total", 200), "event_recall": ("joint", "gold", 100),
               "flat_recall": ("flat_tp", "flat_n", 100), "sharp_recall": ("sharp_tp", "sharp_n", 100)}
    cells = [(v,m) for v in VIEWS for m in ("base","C")]
    summary, gaps = [], []
    def key_group(k):
        if k is None:
            return "variable_or_unknown"
        return "0" if k == 0 else ("1-2" if abs(k)<=2 else "3-4" if abs(k)<=4 else "5-7")
    for group in ["all","0","1-2","3-4","5-7","variable_or_unknown"]:
        subset = [r for r in rows if group=="all" or key_group(r["key"])==group]
        if not subset:
            continue
        works = sorted({r["work"] for r in subset})
        # One draw per work, shared by all four cells. All its pages travel together.
        rng = np.random.default_rng(20261202)
        weights = rng.multinomial(len(works), np.full(len(works),1/len(works)), size=10000)
        by_cell = {}
        for view, method in cells:
            rs = [r for r in subset if (r["view"],r["method"])==(view,method)]
            result = dict(group=group, view=view, method=method, pages=len(rs), works=len(works))
            for metric, (num,den,factor) in metrics.items():
                def denominator(r):
                    return r["pred"]+r["gold"] if den=="total" else r[den]
                a,b = np.array([(sum(r[num] for r in rs if r["work"]==w),
                                 sum(denominator(r) for r in rs if r["work"]==w)) for w in works]).T
                result[metric] = factor*a.sum()/b.sum() if b.sum() else None
                if metric=="event_f1":
                    with np.errstate(invalid="ignore",divide="ignore"):
                        by_cell[view,method] = (result[metric],factor*(weights@a)/(weights@b))
            summary.append(result)
        for label, coefficients in {"rendered_gain":(-1,1,0,0), "pdf_gain":(0,0,-1,1),
                "D_old":(1,0,-1,0), "D_new":(0,1,0,-1), "delta_D":(1,-1,-1,1)}.items():
            if any(by_cell[c][0] is None for c in cells):
                continue
            est = sum(k*by_cell[c][0] for k,c in zip(coefficients,cells))
            boot = sum(k*by_cell[c][1] for k,c in zip(coefficients,cells))
            lo,hi = np.nanpercentile(boot,[2.5,97.5]) if len(works)>1 else (None,None)
            gaps.append(dict(group=group, contrast=label, points=est, low95=lo, high95=hi))
    write_csv(dest/"metrics.csv",summary)
    if gaps:
        write_csv(dest/"paired_contrasts.csv",gaps)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parquet", type=Path)
    cli.add_argument("--evaluate", action="store_true")
    args = cli.parse_args()
    freeze(DEST)
    if args.parquet:
        prepare(args.parquet,DEST)
    if not args.evaluate:
        return
    with (DEST/"review.csv").open(encoding="utf-8-sig",newline="") as f:
        records = list(csv.DictReader(f))
    if {r["page"] for r in records}!={f"p{i:02d}" for i in range(64)} or len(records)!=64:
        raise ValueError("Every released pair must be accounted for")
    if any(r["status"] not in {"matched","mismatch","unresolved"} for r in records):
        raise ValueError("Complete the page-pair audit before scoring")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    reader = HeaderReader(Transcriber())
    rows, headers = [], []
    for r in records:
        if r["status"]=="matched":
            if not r["work"].strip():
                raise ValueError(f"Missing work ID on {r['page']}")
            scores, hs = score_page(reader, DEST/r["page"],r)
            rows.extend(scores)
            headers.extend(hs)
    if rows:
        write_csv(DEST/"page_counts.csv",rows)
        report(rows,DEST)
    if headers:
        write_csv(DEST/"headers.csv",headers)
        key_rows = key_report(headers)
        if key_rows:
            write_csv(DEST/"key_metrics.csv",key_rows)


if __name__=="__main__":
    main()
