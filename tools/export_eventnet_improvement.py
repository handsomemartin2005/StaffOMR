"""Export non-image, non-sequence EventNet evidence and verify all recounts.

Usage: python tools/export_eventnet_improvement.py
The output is a local research artifact. Training and default models are untouched.
"""
from collections import Counter, defaultdict
import argparse
import gzip
import json
import math
from pathlib import Path
import sys
import tempfile

from summarize_eventnet_dual import (DATA, TEST, DEV, EVENT, rows, total, index, group,
                                     numbers, metrics, sha, load)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "acl_release/results/eventnet_improvement"
sys.path.insert(0, str(OUT))
import recount as rc

DOMAINS = ("OLiMPiC", "GrandStaff-LMX", "DoReMi", "Kozeluh", "MUSCIMA++", "Debussy",
           "FP-GrandStaff", "Polish Scores", "DeepScoresV2")
MODES = {"mixed": "source_replay", "target": "target_only"}
SPLIT = {"test": TEST, "dev": DEV}
MAIN = "OLiMPiC"


def digest_table(root, file):
    marker = load(root / "complete.json")
    assert marker["protocol"] == sha(root / "protocol.json")
    assert marker[file] == sha(root / (file + ".csv"))
    return rows(root / (file + ".csv"))


def fixed():
    data = []
    for root in (DATA/"domains", DATA/"domains/fixed"):
        data += digest_table(root, "pages")
    groups = group(data, "dataset", "arm")
    summary = index(rows(DATA/"domains/comparison.csv", 36), "dataset", "arm")
    assert summary.keys() == groups.keys()
    result = []
    for name in DOMAINS:
        ref = summary[name, "grammar"]
        units = sorted(r["page"] for r in groups[name, "grammar"])
        unit_type = "single_system_excerpt" if name == "GrandStaff-LMX" else "page"
        d = dict(dataset=name, unit=unit_type, inputs=int(ref["inputs"]), metric=ref["metric"], arms={})
        for a in rc.ARMS:
            old = summary[name, a]
            pg = index(groups[name, a], "page")
            assert len(pg) == 10 and sorted(t[0] for t in pg) == units
            assert numbers(old, rc.UNIT) == total(pg.values(), rc.UNIT)
            d["arms"][a] = dict(seed=int(old["seed"]), threshold=float(old["threshold"]),
                                empty=int(old["empty"]),
                                counts={str(i): numbers(pg[p,], rc.UNIT) for i, p in enumerate(units)})
        result.append(d)
    for r in rc.fixed_panels(result):
        ref = summary[r["dataset"], r["arm"]]
        for f in ("score", "delta_vs_cnn"):
            assert abs(float(ref[f]) - r[f]) < 1e-9
        assert all(int(ref["page_"+s]) == r["unit_"+s] for s in ("wins", "ties", "losses"))
    return result


def verify_views():
    """Validate the 70 four-view outputs against the registered single-view records."""
    folder = DATA / "five_views"
    cfg = load(folder / "protocol.json")
    assert cfg["driver"] == sha(ROOT/"tools/eventnet_five_views.py")
    assert all(h == sha(ROOT/"tools"/(f+".py")) for f,h in cfg["code"].items())
    assert cfg["views"] == [0, 49, 98, 147] and cfg["additional_training_steps"] == 0
    assert cfg["support"] == sum(load(DATA.parent/"manifest.json")["supports"][MAIN]["77142"][:5], [])
    for f, h in cfg["parents"].items():
        assert h == sha(DATA/f/"complete.json")
    tables = index(digest_table(folder, "scores"), "panel", "mode", "arm")
    pages = digest_table(folder, "pages")
    blocks = group(pages, "panel", "mode", "arm")
    assert len(tables) == 70 and len(pages) == 7820 and blocks.keys() == tables.keys()
    offsets = 0
    for (p, m, a), row in tables.items():
        location = folder/p/m/(a+".json")
        detail = load(location.with_suffix(".counts.json"))
        assert detail["protocol"] == sha(folder/"protocol.json")
        assert sha(location) == row["predictions"] == detail["predictions"]
        assert row["checkpoint"] == cfg["checkpoints"][a+"/"+m] == detail["checkpoint"]
        parts = blocks[p, m, a]
        assert len(parts) == int(row["pages"]) == len(detail["counts"])
        assert int(row["page_drift"]) == len(detail["offset_zero_differences"])
        offsets += int(row["page_drift"])
        assert sum(map(len, load(location).values())) == int(row["predicted"])
        for r in parts:
            check = detail["counts"][r["page"]]
            assert numbers(r, check) == check
        assert numbers(row, check) == total(parts, check)
    return pages, offsets


def verify_exposure(mixed):
    """Check target-only labels, deterministic replay and all saved predictions."""
    base = DATA/"exposure"
    cfg = load(base/"protocol.json")
    assert cfg["driver"] == sha(ROOT/"tools/eventnet_target_exposure.py")
    assert all(h == sha(ROOT/"tools"/(f+".py")) for f,h in cfg["code"].items())
    assert cfg["replay_complete"] == sha(DATA/"replay_controls/complete.json")
    assert cfg["dev_protocol"] == sha(DATA/"replay_dev/protocol.json")
    assert cfg["support"] == load(DATA/"five_views/protocol.json")["support"]
    assert cfg["arms"] == ["grammar","shared","dual"] and cfg["modes"] == list(rc.EXPOSURE)
    trained = index(digest_table(base,"training"),"arm","mode")
    assert len(trained)==6 and len({r["target_digest"] for r in trained.values()})==1
    for (arm,mode), row in trained.items():
        ref = mixed[arm,"5"]
        location = base/mode/arm
        info = load(location/"result.json")
        assert info["protocol"]==sha(base/"protocol.json") and len(info["losses"])==120
        assert all(math.isfinite(t) for t in info["losses"])
        assert row == {k:str(v) for k,v in info["training"].items()}
        assert row["checkpoint"] == sha(location/"selected.pt")
        assert row["parent"] == ref["parent"] and row["stream"] == ref["stream"]
        assert all(row[k] == ref[k] for k in ("support","seed","threshold","steps","lr","parameters","target_tiles"))
        assert row["labeled_source_tiles"]=="0" and int(row["source_tiles"])==rc.EXPOSURE[mode]
        assert abs(float(row["first_draw_loss"])-cfg["parents"][arm]["loss_on_first_mixed_draw"])<1e-5
    scores = index(digest_table(base,"scores"),"arm","mode","panel")
    pages = digest_table(base,"pages")
    blocks = group(pages,"arm","mode","panel")
    assert len(scores)==42 and len(pages)==4692 and blocks.keys()==scores.keys()
    for (arm,mode,panel), row in scores.items():
        location = base/mode/arm/(panel+".json")
        meta = load(location.with_suffix(".counts.json"))
        assert meta["protocol"]==sha(base/"protocol.json")
        assert meta["checkpoint"]==trained[arm,mode]["checkpoint"]==row["checkpoint"]
        assert sha(location)==meta["predictions"]==row["predictions"]
        pred = load(location)
        assert len(pred)==int(row["inputs"]) and sum(map(len,pred.values()))==int(row["predicted"])
        part = blocks[arm,mode,panel]
        assert len(part)==int(row["pages"])==len(meta["counts"])
        for r in part:
            c = meta["counts"][r["page"]]
            assert numbers(r,c)==c
        assert numbers(row,c)==total(part,c)
    return pages,trained


def pilot():
    original = DATA.parent/"eventnet_comparison"
    table = rows(original/"scores.csv", 36)
    selected = load(original/"selection.json")["selected"]
    assert len(index(table, "panel", "arm", "shots")) == 36
    for r in table:
        assert str(selected[r["arm"]]["seed"]) == r["seed"] == "77142"
        for f, val in metrics(numbers(r, EVENT)).items():
            assert abs(float(r[f])-val) < 1e-9
        r["pages"], r["inputs"] = rc.PARTS[r["panel"]][1:3]
        assert int(r["reference"]) == rc.PARTS[r["panel"]][3]
    return table


def duration_groups(with_views):
    """Partition five-page replay matches by exact duration and rest status."""
    sys.path.insert(0,str(ROOT/"outputs/five_domain_transfer"))
    from score_folds import counts, read, token
    source = load(DATA/"supplement/scored/protocol.json")["code"]
    for f in (ROOT/"outputs/five_domain_transfer/score_folds.py",
              ROOT/"outputs/external_comparison_v1/score.py"):
        assert source[f.name]==sha(f)
    members = group(load(DATA/"supplement/manifest.json")["rows"],"panel")
    replay = index(digest_table(DATA/"replay_controls","scores"),"panel","shots","arm")
    if with_views:
        views = index(digest_table(DATA/"five_views","scores"),"panel","mode","arm")
    result = []
    for panel in TEST:
        truth = {}
        for r in members[panel,]:
            path = ROOT/r["reference"]
            assert sha(path)==r["reference_sha256"]
            truth[r["id"]] = read(path)[0]
        for arm in rc.MODELS:
            for setting in (("vsm","vsm4") if with_views else ("vsm",)):
                if setting=="vsm":
                    row = replay[panel,"5",arm]
                    folder = "replay" if int(row["reuse"]) else "replay_controls"
                    file = DATA/folder/"predictions"/panel/arm/"mixed5/5.json"
                else:
                    row = views[panel,"mixed",arm]
                    file = DATA/"five_views"/panel/"mixed"/(arm+".json")
                assert row["predictions"]==sha(file)
                pred = load(file)
                assert pred.keys()==truth.keys()
                check, cells = Counter(), defaultdict(Counter)
                for i, events in pred.items():
                    assert all(e[0]>=.25 for e in events)
                    p = Counter(token(e[1],e[2]) for e in events)
                    g = truth[i]
                    check.update(counts(p,g))
                    for label,multiset in (("predicted",p),("reference",g),("matches",p&g)):
                        for (pitch,duration), n in multiset.items():
                            cells["rest" if pitch=="R" else "note",str(duration)][label] += n
                assert numbers(row, EVENT)==numbers(check, EVENT)
                for (kind,t), c in sorted(cells.items()):
                    result.append([panel,setting,arm,kind,t,*[c[f] for f in rc.UNIT]])
    return result


class Ledger:
    """Give each measurement one key, retaining its panel, work and page grouping."""
    def __init__(self):
        self.cells = defaultdict(dict)
        self.refs = {}
        self.training = index(digest_table(DATA/"matched", "training"), "arm", "shots", "steps")
        self.mixed = index(digest_table(DATA/"replay_controls", "training"), "arm", "shots")
        self.small = index(digest_table(DATA/"source_budget", "training"), "arm", "size")
        self.zeus = load(DATA/"supplement/zeus/protocol.json")["weights"]
        self.extra = {k: load(DATA/f/"fit.json")["checkpoint"] for k, f in
                      [("context","rhythm_context"), ("remove","rhythm_dev"),
                       ("center","context_ablation/center"), ("one_staff","context_ablation/one_staff")]}

    def add(self, r, spec, *, size=480, kind=None, fix="none", rhythm=False, allow_existing=False):
        """Coalesce only audited aliases of the exact same counts."""
        k, steps, view = spec
        arm = r["arm"]
        split = "test" if r["panel"] in TEST else "dev"
        assert r["panel"] in SPLIT[split]
        mode = kind or ("source" if k == 0 else "target_only")
        key = (split, int(size), int(k), int(steps), mode, view, fix, arm)
        pg = r["page"]
        c = {f: int(r.get(f, 0)) for f in rc.FIELDS}
        assert all(f in r for f in (*EVENT,"inputs","edit","tokens","empty","conversion_failed"))
        assert all(abs(float(r[f])-v) < 1e-8 for f, v in metrics(c).items() if f in r)
        if rhythm:
            c.update(numbers(r, rc.RHYTHM))
        ref = (r["panel"], pg.split("/")[1], c["inputs"], c["reference"], c["tokens"])
        assert self.refs.setdefault(pg, ref) == ref
        if pg in self.cells[key]:
            assert allow_existing and numbers(self.cells[key][pg], rc.FIELDS) == numbers(c, rc.FIELDS), (key,pg)
            if not rhythm:
                return
        self.cells[key][pg] = c

    def meta(self, key):
        split, n, k, steps, mode, view, fix, a = key
        z = a == "zeus"
        if z:
            ck = self.zeus[{0: "zero", 5: "five", 50: "fifty"}[k]]
            seed, threshold, count = 77142 if k else "", "", ""
        else:
            if mode in rc.EXPOSURE:
                row = self.exposure[a,mode]
                assert (k,steps,view,fix)==(5,120,"vsm","none")
            elif mode == "source_replay":
                row = self.mixed[a,str(k)]
                assert row["source_tiles"] == "2160" and row["target_tiles"] == "720"
                assert row["stream"] == self.mixed["grammar",str(k)]["stream"]
                assert row["seen_support"] == row["support"] == str(rc.SIZES[k])
                assert row["parent"] == self.training[a,"0","0"]["checkpoint"]
            elif n != 480:
                row = self.small[a,str(n)]
                assert row["stream"] == self.small["grammar",str(n)]["stream"]
            else:
                row = self.training[a,str(k),str(steps)]
                assert row["stream"] == self.training["grammar",str(k),str(steps)]["stream"]
            seed, threshold, count = int(row["seed"]), float(row["threshold"]), int(row["parameters"])
            ck = row["checkpoint"]
        name = f"{n}-{k}-{steps}-{mode}-{view}-{fix}-{a}"
        source = rc.EXPOSURE.get(mode, 2160 if mode == "source_replay" else 0)
        target = 720 if mode in rc.EXPOSURE else 24*steps-source
        return dict(run=name, arm=a, source_systems=n, shots=k, support_systems=rc.SIZES[k],
                    steps=steps, training=mode, setting=view, correction=fix, seed=seed, threshold=threshold,
                    parameters=count, source_tiles="" if z else source,
                    target_tiles="" if z else target, labeled_source_tiles="" if z else (
                        0 if mode in rc.EXPOSURE else source), checkpoint=ck)

    def ingest(self, include_views):
        for r in digest_table(DATA/"sequence/matched", "pages"):
            k, steps, view = r["setting"].split("_")
            self.add(r, (int(k), int(steps), view))
        for r in rows(DATA/"supplement/scored/pages.csv", 29540):
            if r["panel"] not in TEST:
                continue
            spec = int(r["shots"]), int(r["steps"]), r["setting"]
            if r["arm"] == "zeus":
                self.add(r, spec, size=41598, kind="readout" if spec[0] else "public")
            else:
                self.add(r, spec, allow_existing=True)
        for r in digest_table(DATA/"sequence/source_budget", "pages"):
            size, view = r["setting"].split("_")
            assert view == "vsm4"
            self.add(r, (0, 0, view), size=int(size))
        for r in digest_table(DATA/"replay_controls", "pages"):
            self.add(r, (int(r["shots"]),120,"vsm"), kind="source_replay")
        for r in digest_table(DATA/"replay_dev", "pages"):
            self.add(r, (5,120,"vsm"), kind=MODES[r["mode"]])
        drift = None
        if include_views:
            pages, drift = verify_views()
            for r in pages:
                self.add(r, (5,120,"vsm4"), kind=MODES[r["mode"]])
            pages, self.exposure = verify_exposure(self.mixed)
            for r in pages:
                self.add(r, (5,120,"vsm"), kind=r["mode"])
        targets = ["rhythm_controls", "rhythm_check_v2", "context_check", "rhythm_context", "context_ablation"]
        for path in targets:
            for r in digest_table(DATA/path, "pages"):
                m = r["method"]
                self.add({"arm":"dual", **r}, (50,720,"hvsm4"), fix="none" if m=="base" else m,
                         rhythm=True, allow_existing=m=="base")
        directions = DATA/"rhythm_dev/directions_pages.csv"
        assert sha(directions) == load(DATA/"rhythm_dev/directions.json")["pages"]
        for r in rows(directions, 3750):
            m = r["method"]
            self.add(r, (50,720,"hvsm4"), fix="none" if m=="base" else m, rhythm=True)
        return drift

    def bank_controls(self, page_ids):
        """Keep memory swaps separate from the support-matched endpoints."""
        cells = defaultdict(dict)
        new = index(digest_table(DATA/"replay", "training"), "arm", "mode")
        for origin in ("sequence/one_page", "sequence/replay"):
            for r in digest_table(DATA/origin, "pages"):
                a, name = r["arm"], r["setting"]
                if a not in ("dual", "grammar"):
                    continue
                if origin == "sequence/one_page":
                    mode, bank = {"0_target": ("source", 1), "1_source": ("target1", 0)}[name]
                else:
                    mode, bank = name.split("_")
                    bank = int(bank)
                    if mode.startswith("mixed") and bank:
                        key = ("test",480,bank,120,"source_replay","vsm","none",a)
                        prev = self.cells[key][r["page"]]
                        assert all(int(r.get(k, 0)) == prev[k] for k in rc.FIELDS)
                        continue
                bucket = cells[a, mode, bank]
                pg = page_ids[r["page"]]
                assert pg not in bucket
                bucket[pg] = [int(r.get(f,0)) for f in rc.FIELDS]
        result = []
        for (a, mode, bank), counts in sorted(cells.items()):
            assert len(counts) == 407
            if mode in ("mixed1","mixed5","continue"):
                ck = new[a,mode]["checkpoint"]
            elif mode == "source":
                ck = self.training[a,"0","0"]["checkpoint"]
            else:
                ck = self.training[a,mode[-1],"120"]["checkpoint"]
            result.append(dict(arm=a, mode=mode, bank=bank, checkpoint=ck, rhythm=False,
                               pages=[[i,*v] for i,v in sorted(counts.items())]))
        assert len(result) == 14
        return result

    def compress(self):
        page_ids = {pg: f"p{n:03d}" for n, pg in enumerate(sorted(self.refs))}
        works = {w: f"w{n:03d}" for n,w in enumerate(sorted({v[1] for v in self.refs.values()}))}
        assert len(page_ids) == 782 and len(works) == 200
        refs = {page_ids[pg]: [part, works[w], *values] for pg,(part,w,*values) in self.refs.items()}
        entries = []
        for key, items in sorted(self.cells.items()):
            has_rhythm = "gold_third" in next(iter(items.values()))
            fields = rc.FIELDS + rc.RHYTHM if has_rhythm else rc.FIELDS
            assert all(tuple(v) == fields for v in items.values())
            block = [[page_ids[p], *[v[k] for k in fields]] for p, v in sorted(items.items())]
            entries.append(dict(meta=self.meta(key), split=key[0], rhythm=has_rhythm, pages=block))
        return dict(references=refs, cells=entries, fixed=fixed(), pilot=pilot(), banks=self.bank_controls(page_ids),
                    durations=duration_groups(hasattr(self,"exposure")),
                    timing=digest_table(DATA/"timing", "blocks"))


def protocol(data, digest, drift, ledger):
    archive = load(DATA/"audit.json")
    manifest = load(DATA.parent/"manifest.json")
    frozen = ROOT/"outputs/ten_per_dataset/manifest.json"
    assert sha(frozen) == manifest["frozen"] == load(DATA/"domains/protocol.json")["fixed"]
    base = manifest["folds"][MAIN]
    assert len(base["val"]) == 19
    pool = Counter(manifest["rows"][i]["dataset"] for i in base["train"]["480"])
    assert pool == {"GrandStaff-LMX":160,"DoReMi":160,"Kozeluh":160}
    panel = load(DATA/"supplement/manifest.json")
    assert not panel["potential_overlap"] and sha(DATA/"supplement/manifest.json") == archive["manifest"]
    sizes = {n: len(sum(manifest["supports"][MAIN]["77142"][:n], [])) for n in rc.SIZES}
    assert sizes == rc.SIZES
    for a, k in ledger.mixed:
        path = DATA/("replay" if ledger.mixed[a,k]["reuse"] == "1" else "replay_controls")
        fit = load(path/"models"/a/("mixed"+k)/"result.json")
        assert fit["counts"] == {d:720 for d in (*pool, MAIN)}
    fixes = load(DATA/"rhythm_context/fit.json")
    files = ["domains", "domains/fixed", "matched", "source_budget", "supplement/scored", "replay",
             "sequence/one_page", "sequence/replay", "sequence/matched", "sequence/source_budget",
             "replay_controls", "replay_dev", "rhythm_context", "context_check", "rhythm_controls",
             "rhythm_check_v2", "timing"]
    if drift is not None:
        files.extend(["five_views","exposure"])
    runs = Counter(b["split"] for b in data["cells"])
    assert runs == {"test":107 + 16*(drift is not None), "dev":26 + 16*(drift is not None)}, runs
    counts = dict(test_cells=runs["test"], dev_cells=runs["dev"], fixed_cells=36, fixed_unit_rows=360,
                  aggregate_rows=runs["test"]*5+runs["dev"], page_rows=sum(len(b["pages"]) for b in data["cells"]),
                  additional_bank_page_rows=sum(len(b["pages"]) for b in data["banks"]))
    return dict(
        dataset="OLiMPiC synthetic", primary_metric="Event-F1", secondary_metric="LMX token SER",
        selection="Single runs. Best final source validation Event-F1 for historical controls, "
                  "matching seed for each new arm, no target test threshold search.",
        seed_for_matched_primary=77142, source_examples=480, source_domains=pool, source_validation_inputs=19,
        source_updates=1200, source_batch=24, source_lr=0.0015, support_systems_by_pages=sizes,
        target_only_adaptation_updates=[120,720], adaptation_lr=0.00035,
        mixed_replay_updates=120, mixed_replay_batch=24, mixed_replay_source_tiles_per_update=18,
        mixed_replay_target_tiles_per_update=6, mixed_replay_by_domain={d:6 for d in (*pool,MAIN)},
        single_view_five="Original endpoint is target-only adaptation. Replay is a separate follow-up.",
        four_view_five=drift is not None, offset_zero_page_differences=drift,
        exposure_control=drift is not None, exposure_target_draws_sha256=(
            ledger.exposure["dual","target_six"]["target_digest"] if drift is not None else None),
        exposure_design="5 support pages. 120 steps x 6 matched target tiles, alone or with 18 source images "
                        "excluded from heat and attribute losses. Only labeled replay uses source labels.",
        four_view_offsets=[0,49,98,147], panels={name:dict(zip(
            ("works","pages","inputs","reference_events","tokens"),values)) for name,values in rc.PARTS.items()},
        full_panel_includes_fixed_ten=True, fixed_cross_dataset_units_per_dataset=10,
        fixed_sha256=sha(frozen), transfer_sha256=sha(DATA.parent/"manifest.json"), supplemental_sha256=archive["manifest"],
        protocols={name:sha(DATA/name/"protocol.json") for name in files}, budget=archive["budget"],
        extra_checkpoints=ledger.extra, rhythm_context=dict(updates=750, batch=64, threshold=[.25,.75],
                    **{k:fixes[k] for k in ("seen","positives","positive_works","parameters")}),
        runtime="FP32, fixed 16 candidate positions. Frozen encoder and full-page decoding excluded.",
        registered_model_costs=archive["synthetic_tile_cost"], timing_hardware=load(DATA/"timing/protocol.json"),
        pilot_selection=load(DATA.parent/"eventnet_comparison/selection.json")["selected"],
        scoring_code=load(DATA/"supplement/scored/protocol.json")["code"],
        counts=counts, page_counts_sha256=digest,
    )


def compare_tables(tables):
    """Reconcile exported data with earlier independent, local per-panel summaries."""
    names = {"main":"olimpic_10page.csv","test":"olimpic_407page.csv","dev":"olimpic_dev375.csv"}
    all_scores = {p: index(tables[t],"arm","source_systems","shots","steps","training","setting","correction")
                  for p,t in names.items()}

    def match(panel, r, k, steps, mode, view, n=480, fix="none"):
        row = all_scores[panel][r["arm"], n, k, steps, mode, view, fix]
        for field in (*rc.FIELDS, "event_f1", "pitch_f1", "duration_f1", "ser"):
            if r.get(field) not in ("", None):
                assert math.isclose(float(r[field]), float(row[field]), rel_tol=1e-12), (field, r, row)

    for r in rows(DATA/"matched/test.csv",60):
        k = int(r["shots"])
        match("test", r, k, int(r["steps"]), "source" if not k else "target_only", r["setting"])
    for r in rows(DATA/"source_budget/test.csv",24):
        if r["setting"] == "vsm4":
            match("test", r, 0, 0, "source", "vsm4", int(r["size"]))
    for r in rows(DATA/"supplement/scored/scores.csv",210):
        if r["panel"] not in ("test","main"):
            continue
        z, k = r["arm"] == "zeus", int(r["shots"])
        mode = ("readout" if k else "public") if z else ("target_only" if k else "source")
        match(r["panel"], r, k, int(r["steps"]), mode, r["setting"], 41598 if z else 480)
    for r in rows(DATA/"replay_controls/comparison.csv",200):
        if r["panel"] in ("test","main"):
            match(r["panel"],r,int(r["shots"]),120,MODES[r["mode"]],"vsm")
    for r in rows(DATA/"replay_dev/comparison.csv",10):
        match("dev",r,5,120,MODES[r["mode"]],"vsm")
    memory = index(tables["memory_controls.csv"], "panel","arm","mode","bank")
    for r in rows(DATA/"replay/comparison.csv",120):
        if r["panel"] not in ("main","test"):
            continue
        exported = memory[r["panel"],r["arm"],r["mode"],int(r["bank"])]
        for f in (*EVENT, "edit", "tokens", "inputs", "event_f1", "ser"):
            assert math.isclose(float(r[f]), float(exported[f]), rel_tol=1e-12), (f, r, exported)
    for name in ("context_check", "rhythm_controls"):
        for r in rows(DATA/name/"comparison.csv"):
            if r["panel"] in ("test","main"):
                match(r["panel"],r,50,720,"target_only","hvsm4",
                      fix="none" if r["method"]=="base" else r["method"])
    for r in rows(DATA/"rhythm_context/comparison.csv"):
        if r["panel"] == "combined":
            match("dev",r,50,720,"target_only","hvsm4",fix="none" if r["method"]=="base" else r["method"])
    for r in rows(DATA/"timing/summary.csv",8):
        other = next(x for x in tables["runtime_cost.csv"] if x["arm"] == r["arm"])
        assert math.isclose(float(r["tiles_per_s"]), other["batch"+r["batch"]+"_tiles_per_s"])


def export(include_views=True, out=OUT):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    ledger = Ledger()
    drift = ledger.ingest(include_views)
    data = ledger.compress()
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp)
        packed = path/"page_counts.json.gz"
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",",":")).encode()
        packed.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
        spec = protocol(data, sha(packed), drift, ledger)
        (path/"protocol_summary.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False)+"\n",
                                                  encoding="utf-8", newline="\n")
        tables = rc.run(path, write=True)
        compare_tables(tables)
        for doc in path.iterdir():
            doc.replace(out/doc.name)
    print("Reconciled with original tables. Output:", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before-views", action="store_true", help="Only for reconstructing the original stages.")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    export(not args.before_views, args.out)
