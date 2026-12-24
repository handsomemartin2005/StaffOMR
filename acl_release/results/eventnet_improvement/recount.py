"""Recount the EventNet tables from anonymous page counts (Python 3.10+).

Run `python recount.py` to compare, `python recount.py --write` to regenerate.
No ML packages, checkpoints, score images or symbolic sequences are required.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import statistics
from fractions import Fraction


HERE = Path(__file__).resolve().parent
ARMS = ("grammar", "grammar_modern", "shared", "dual")
MODELS = (*ARMS, "swap")
FIELDS = ("inputs", "reference", "predicted", "matches", "pitch_matches", "duration_matches",
          "edit", "tokens", "empty", "conversion_failed", "failed", "capped")
RHYTHM = ("gold_third", "pred_third", "hits_third", "added", "removed")
UNIT = ("reference", "predicted", "matches")
PARTS = {"main": (8, 10, 34, 1798, 7662), "extra": (50, 50, 191, 12976, 55436),
         "new42": (42, 116, 451, 31210, 132585), "other": (56, 231, 817, 49385, 209421),
         "test": (100, 407, 1493, 95369, 405104), "dev": (100, 375, 1438, 90731, 378119)}
SIZES = {0: 0, 1: 4, 5: 14, 10: 34, 20: 70, 50: 184}
EXPOSURE = {"target_six": 0, "unlabeled_replay": 2160}


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def csv_bytes(records):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue().encode("utf-8-sig")


def score(c, match="matches"):
    return 200 * c[match] / max(1, c["reference"] + c["predicted"])


def sum_counts(items, keys):
    return {k: sum(row[k] for row in items) for k in keys}


def wins(left, right, group):
    require(left.keys() == right.keys(), "Unpaired units")
    delta = [score(x) - score(right[i]) for i, x in left.items()]
    return {f"{group}_wins": sum(d > 0 for d in delta),
            f"{group}_ties": sum(d == 0 for d in delta),
            f"{group}_losses": sum(d < 0 for d in delta)}


def fixed_panels(source):
    result = []
    require(len(source) == 9 and len({r["dataset"] for r in source}) == 9, "Fixed panel groups")
    for dataset in source:
        group = dataset["arms"]
        require(set(group) == set(ARMS), "Missing fixed architecture")
        base = group["grammar"]["counts"]
        original = score(sum_counts(base.values(), UNIT))
        require(len(base) == 10, dataset["dataset"])
        for arm in ARMS:
            raw = group[arm]
            page = raw["counts"]
            require(page.keys() == base.keys(), "Mismatched fixed samples")
            require(all(v["reference"] == base[i]["reference"] and
                        0 <= v["matches"] <= min(v["reference"], v["predicted"])
                        for i, v in page.items()), "Fixed denominators")
            c = sum_counts(page.values(), UNIT)
            result.append(dict(dataset=dataset["dataset"], unit=dataset["unit"], units=len(page),
                               inputs=dataset["inputs"], metric=dataset["metric"], arm=arm,
                               seed=raw["seed"], threshold=raw["threshold"], empty=raw["empty"],
                               **c, score=score(c), delta_vs_cnn=score(c)-original, **wins(page, base, "unit")))
    require(len(result) == len({(x["dataset"], x["arm"]) for x in result}) == 36, "Fixed row count")
    return result


def time_summary(timings, protocol):
    info = protocol["timing_hardware"]
    costs = protocol["registered_model_costs"]
    require(len(timings) == 160, "Timing records")
    result = []
    for arm in ARMS:
        by_batch = {}
        for batch in (1, 16):
            t = [r for r in timings if r["arm"] == arm and int(r["batch"]) == batch]
            require(len(t) == info["blocks"] == len({r["block"] for r in t}) == 20, "Timing blocks")
            require(Counter(int(r["position"]) for r in t) == {n: 5 for n in range(4)}, "Timing order")
            by_batch[batch] = statistics.median(float(r["ms"]) for r in t)
        m = costs[arm]
        require(sum(m["ops"].values()) == m["registered_flops"], "FLOP sum")
        result.append(dict(arm=arm, parameters=m["parameters"], registered_flops=m["registered_flops"],
                           batch1_ms=by_batch[1], batch1_tiles_per_s=1000/by_batch[1],
                           batch16_ms_per_tile=by_batch[16]/16, batch16_tiles_per_s=16000/by_batch[16],
                           gpu=info["gpu"], precision=info["precision"], warmup=info["warmup"],
                           blocks=info["blocks"], forwards_per_block=info["forwards"]))
    return result


def unpack(block, refs):
    pages = {}
    for entry in block["pages"]:
        unit, *values = entry
        require(unit in refs and unit not in pages, "Unknown or duplicated page")
        keys = FIELDS + RHYTHM if block["rhythm"] else FIELDS
        c = dict(zip(keys, values, strict=True))
        require(all(type(n) is int and n >= 0 for n in values), "Invalid count")
        require([c["inputs"], c["reference"], c["tokens"]] == refs[unit][2:], "Reference drift")
        require(c["matches"] <= min(c["pitch_matches"], c["duration_matches"])
                and max(c["pitch_matches"], c["duration_matches"]) <= min(c["reference"], c["predicted"]),
                "Invalid event count")
        if block["rhythm"]:
            require(c["hits_third"] <= min(c["gold_third"], c["pred_third"]), "Invalid 1/3 count")
        pages[unit] = c
    return pages


def level(panel, c, pages, works):
    expected = PARTS[panel]
    require((len(works), len(pages), c["inputs"], c["reference"], c["tokens"]) == expected, panel)
    return dict(panel=panel, works=len(works), pages=len(pages), **c, event_f1=score(c),
                pitch_f1=score(c, "pitch_matches"), duration_f1=score(c, "duration_matches"),
                ser=100*c["edit"]/c["tokens"], precision=100*c["matches"]/max(c["predicted"], 1),
                recall=100*c["matches"]/c["reference"])


def memory_controls(data, protocol, groups, pairs, scores):
    """Separate changes to the VSM lookup bank from changes to network weights."""
    refs = data["references"]
    records, checkpoints, seen = [], {}, set()

    def add(a, mode, bank, checkpoint, pages):
        require((a, mode, bank) not in seen and pages.keys() == groups["test"], "Bank cell")
        seen.add((a, mode, bank))
        require(checkpoints.setdefault((a,mode), checkpoint) == checkpoint, "Bank changed network")
        for panel in ("main", "test"):
            part = groups[panel]
            work = {refs[i][1] for i in part}
            counts = sum_counts([pages[i] for i in part], FIELDS)
            k = 0 if mode in ("source", "continue") else int(mode[-1])
            records.append(dict(arm=a, mode=mode, training_pages=k, bank=bank, bank_inputs=SIZES[bank] or 480,
                                steps=0 if mode=="source" else 120, checkpoint=checkpoint,
                                **level(panel, counts, part, work)))

    for a in ("dual", "grammar"):
        for k, m, name in [(0,"source","source"), (1,"target_only","target1"), (5,"target_only","target5"),
                           (1,"source_replay","mixed1"), (5,"source_replay","mixed5")]:
            key = ("test",480,k,120 if k else 0,m,"vsm","none",a)
            add(a, name, k, scores[key]["checkpoint"], pairs[key][0])
    extra = 0
    for cell in data["banks"]:
        pages = unpack(cell, refs)
        extra += len(pages)
        add(cell["arm"], cell["mode"], cell["bank"], cell["checkpoint"], pages)
    require(extra == protocol["counts"]["additional_bank_page_rows"] == 14*407, "Bank rows")
    require(len(seen) == 24 and len(checkpoints) == 12, "Bank grid")
    return sorted(records, key=lambda r:(r["panel"], r["arm"], r["mode"], r["bank"]))


def zeus_sensitivity(pairs, scores, refs):
    """Symmetric page exclusions solely to diagnose the impact of capped or failed outputs."""
    records = []
    for k, steps, zm, setting in [(0,0,"public","vsm4"), (5,120,"readout","vsm"), (50,720,"readout","hvsm4")]:
        zkey = ("test",41598,k,steps,zm,zm,"none","zeus")
        zp = pairs[zkey][0]
        marked = {i for i, r in zp.items() if r["capped"] or r["failed"] or r["conversion_failed"]}
        choices = [("source" if not k else "target_only", setting, "none")]
        if k == 5:
            choices.append(("source_replay","vsm","none"))
            if ("test",480,5,120,"source_replay","vsm4","none","dual") in pairs:
                choices.extend((m,"vsm4","none") for m in ("target_only","source_replay"))
        if k == 50:
            choices.append(("target_only",setting,"context"))
        for training, view, fix in choices:
            key = ("test",480,k,steps,training,view,fix,"dual")
            dp = pairs[key][0]
            require(dp.keys() == zp.keys(), "Zeus pairing")
            for rule in ("all","omit_zeus_capped_or_failed_pages"):
                kept = set(dp) if rule=="all" else set(dp)-marked
                x,y = (sum_counts([block[i] for i in kept],FIELDS) for block in (dp,zp))
                require(all(x[f] == y[f] for f in ("inputs","reference","tokens")), "Paired denominator")
                records.append(dict(run=scores[key]["run"], baseline=scores[zkey]["run"], rule=rule,
                                    excluded_pages=len(dp)-len(kept), pages=len(kept),
                                    works=len({refs[i][1] for i in kept}), inputs=x["inputs"],
                                    reference=x["reference"], tokens=x["tokens"], zeus_capped=y["capped"],
                                    zeus_failed=y["failed"], dual_f1=score(x), zeus_f1=score(y),
                                    delta_f1=score(x)-score(y), dual_ser=100*x["edit"]/x["tokens"],
                                    zeus_ser=100*y["edit"]/y["tokens"],
                                    delta_ser=100*(x["edit"]-y["edit"])/x["tokens"]))
    return records


def duration_breakdown(records, scores, multiview):
    """Reassemble exact pitch-duration matches and separate rests from pitched notes."""
    parts, combined = set(), defaultdict(lambda: defaultdict(Counter))
    for panel,view,arm,kind,t,g,p,m in records:
        require(panel in ("main","extra","new42","other") and arm in MODELS and
                kind in ("note","rest") and Fraction(t)>=0 and 0<=m<=min(g,p), "Duration cells")
        key = (panel,view,arm,kind,t)
        require(key not in parts, "Duplicate duration cell")
        parts.add(key)
        for group in (("main","test") if panel=="main" else ("test",)):
            combined[group,view,arm][kind,t].update(reference=g,predicted=p,matches=m)
    require(len(combined)==(20 if multiview else 10), "Duration grid")
    result = []
    for (panel,view,arm), cells in sorted(combined.items()):
        parent = scores[panel,480,5,120,"source_replay",view,"none",arm]
        require(sum_counts(cells.values(),UNIT)=={k:parent[k] for k in UNIT}, "Duration recount")
        cnn = combined[panel,view,"grammar"]
        for kind in ("note","rest"):
            times = sorted({t for model in MODELS for k,t in combined[panel,view,model] if k==kind},
                           key=Fraction)
            by_time = [(t,cells.get((kind,t),Counter()),cnn.get((kind,t),Counter())) for t in times]
            totals = [sum_counts([z[i] for z in by_time],UNIT) for i in (1,2)]
            for t,c,b in [("all",*totals),*by_time]:
                require(c["reference"]==b["reference"], "Duration denominator")
                result.append(dict(panel=panel,setting=view,arm=arm,kind=kind,quarter_units=t,
                                   **{k:c[k] for k in UNIT}, delta_matches_vs_cnn=c["matches"]-b["matches"],
                                   delta_predictions_vs_cnn=c["predicted"]-b["predicted"],
                                   event_f1=score(c) if c["reference"]+c["predicted"] else ""))
    return result


def pitch_duration_gap(results, scores):
    """Exact count identity. No assumptions about the coordinate of individual matches."""
    out = []
    for x in results:
        if x["panel"] not in ("main","test","dev") or x["arm"]!="dual":
            continue
        header = (x["panel"],x["source_systems"],x["shots"],x["steps"],x["training"],x["setting"],x["correction"])
        for baseline in ("grammar","grammar_modern","shared","swap"):
            b = scores.get((*header,baseline))
            if b is None:
                continue
            h = x["pitch_matches"]-b["pitch_matches"]
            extra = x["matches"] - b["matches"]
            lost_x = x["pitch_matches"]-x["matches"]
            lost_b = b["pitch_matches"]-b["matches"]
            require(extra==h+lost_b-lost_x,"Event gap identity")
            out.append(dict(panel=x["panel"],run=x["run"],baseline=b["run"],
                            pitch_matches_delta=h,dual_lost_to_duration=lost_x,baseline_lost_to_duration=lost_b,
                            duration_gap_reduction=lost_b-lost_x,delta_matches=extra,
                            delta_false_positive=x["predicted"]-b["predicted"]-extra,delta_false_negative=-extra))
    return out


def recount(data, protocol):
    refs = data["references"]
    require(len(refs) == 782, "Page identifiers")
    dev = {i for i, v in refs.items() if v[0].startswith("dev")}
    test = set(refs) - dev
    require(len(dev) == 375 and len(test) == 407, "Split size")
    require(not {refs[i][1] for i in dev} & {refs[i][1] for i in test}, "Shared dev/test work")
    groups = {p: {i for i in test if refs[i][0] == p} for p in ("main", "extra", "new42", "other")}
    groups.update(dev=dev, test=test)
    scores, rhythm, comparisons = {}, [], []
    pairs = {}
    records = 0
    for block in data["cells"]:
        meta = block["meta"]
        arm, n, k = meta["arm"], meta["source_systems"], meta["shots"]
        require(meta["support_systems"] == SIZES[k], "Support size")
        require(arm in (*MODELS, "zeus"), "Model")
        require(n in ((41598,) if arm == "zeus" else (120, 240, 480)), "Source size")
        mode, decoder, fix = meta["training"], meta["setting"], meta["correction"]
        if mode in EXPOSURE:
            require((k,meta["steps"],decoder,fix)==(5,120,"vsm","none"),"Exposure endpoint")
            require(meta["source_tiles"] == EXPOSURE[mode] and meta["target_tiles"]==720
                    and meta["labeled_source_tiles"]==0,"Exposure tiles")
        if mode == "source_replay":
            require(meta["source_tiles"] == meta["labeled_source_tiles"] == 2160
                    and meta["target_tiles"] == 720, "Mixed tiles")
        if mode == "target_only":
            require(meta["target_tiles"] == 24*meta["steps"] and meta["source_tiles"] == 0, "Target tiles")
        if arm != "zeus" and n == 480:
            require(meta["threshold"] == 0.25 and meta["seed"] == 77142, "Seed or threshold changed")
        counts = unpack(block, refs)
        records += len(counts)
        panels = ["dev"] if block["split"] == "dev" else ["main", "extra", "new42", "other", "test"]
        require(set(counts) == groups[panels[-1]], "Missing or extra pages")
        for panel in panels:
            key = (panel, n, k, meta["steps"], mode, decoder, fix, arm)
            require(key not in scores, f"Repeated measurement: {key}")
            pg = {i: counts[i] for i in sorted(groups[panel])}
            work = defaultdict(Counter)
            for i, v in pg.items():
                work[refs[i][1]].update(v)
            c = sum_counts(list(pg.values()), FIELDS)
            require(c == sum_counts(list(work.values()), FIELDS), "Work recount")
            scores[key] = dict(**meta, **level(panel, c, pg, work))
            if panel in ("test", "dev", "main"):
                pairs[key] = pg, work
                if block["rhythm"]:
                    pos = [r for r in pg.values() if r["gold_third"]]
                    neg = [r for r in pg.values() if not r["gold_third"]]
                    rhythm.append(dict(**scores[key], **sum_counts(list(pg.values()), RHYTHM),
                                       positive_pages=len(pos), negative_pages=len(neg),
                                       false_thirds=sum(v["pred_third"] for v in neg),
                                       positive_event_f1=score(sum_counts(pos, UNIT)) if pos else "",
                                       negative_event_f1=score(sum_counts(neg, UNIT)) if neg else ""))
    require(len(scores) == protocol["counts"]["aggregate_rows"] and
            records == protocol["counts"]["page_rows"], "Recount size")
    for key, (pg, work) in sorted(pairs.items()):
        p, n, k, steps, mode, view, fix, a = key
        if a != "dual":
            continue
        links = [("architecture", (*key[:-1], b)) for b in ("grammar", "grammar_modern", "shared", "swap")]
        if mode == "source_replay":
            links.append(("replay", (p, n, k, steps, "target_only", view, fix, a)))
            links.append(("same_target_draws", (p, n, k, steps, "target_six", view, fix, a)))
            links.append(("source_labels", (p, n, k, steps, "unlabeled_replay", view, fix, a)))
        if mode == "unlabeled_replay":
            links.append(("source_images", (p, n, k, steps, "target_six", view, fix, a)))
        if view in ("vsm4", "hvsm4"):
            links.append(("views", (p, n, k, steps, mode, view[:-1], fix, a)))
        if fix != "none":
            links.append(("correction", (p, n, k, steps, mode, view, "none", a)))
        if mode == "source_replay" and k == 5:
            links.append(("adaptation_and_memory", (p, n, 0, 0, "source", view, "none", a)))
        for why, other in links:
            if other not in pairs:
                continue
            alt, alt_work = pairs[other]
            left, right = scores[key], scores[other]
            fields = ("event_f1", "ser", "pitch_f1", "duration_f1", "matches", "predicted")
            comparisons.append(dict(panel=p, contrast=why, run=left["run"], baseline=right["run"],
                                    **{"delta_"+f: left[f]-right[f] for f in fields},
                                    **wins(work, alt_work, "work"), **wins(pg, alt, "page")))
    results = [scores[i] for i in sorted(scores)]
    low = [r for r in results if r["shots"] in (1, 5, 10, 20) and r["training"] in
           ("target_only", "source_replay") and r["setting"] in ("vsm", "vsm4")
           and r["panel"] in ("main", "test", "dev")]
    require(len(low) == (120 if protocol["four_view_five"] else 90), "Low-shot table")
    tables = {
        "cross_dataset_10units.csv": fixed_panels(data["fixed"]),
        "memory_controls.csv": memory_controls(data, protocol, groups, pairs, scores),
        "zeus_sensitivity.csv": zeus_sensitivity(pairs, scores, refs),
        "five_page_durations.csv": duration_breakdown(data["durations"], scores, protocol["four_view_five"]),
        "pitch_duration_gap.csv": pitch_duration_gap(results,scores),
        "runtime_cost.csv": time_summary(data["timing"], protocol),
        "olimpic_407page.csv": [r for r in results if r["panel"] == "test"],
        "olimpic_10page.csv": [r for r in results if r["panel"] == "main"],
        "olimpic_dev375.csv": [r for r in results if r["panel"] == "dev"],
        "olimpic_subsets.csv": [r for r in results if r["panel"] in ("extra", "new42", "other")],
        "olimpic_lowshot.csv": low,
        "paired.csv": comparisons,
        "rhythm.csv": rhythm,
        "visual_pilot.csv": data["pilot"],
    }
    if protocol.get("exposure_control"):
        exposure = [v for v in results if v["arm"] in ("grammar","shared","dual") and
                    v["panel"] in ("main","test","dev") and v["shots"]==5 and v["setting"]=="vsm"
                    and v["training"] in ("target_only","source_replay",*EXPOSURE)]
        require(len(exposure)==36 and len({v["checkpoint"] for v in exposure})==12, "Exposure grid")
        tables["target_exposure.csv"] = exposure
    return tables


def run(folder=HERE, write=False):
    protocol = json.loads((folder/"protocol_summary.json").read_bytes())
    raw = (folder/"page_counts.json.gz").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == protocol["page_counts_sha256"], "Digest mismatch")
    tables = recount(json.loads(gzip.decompress(raw)), protocol)
    for name, records in tables.items():
        data = csv_bytes(records)
        path = folder/name
        if write:
            path.write_bytes(data)
        require(path.read_bytes().replace(b"\r\n", b"\n") == data, f"Changed table: {name}")
        print(f"{name}  {len(records)}")
    print("Recount OK.", protocol["counts"])
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Rebuild the CSV tables")
    run(write=parser.parse_args().write)
