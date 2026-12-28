"""Reconcile frozen EventNet outputs with the public Zeus readouts by system.

Score the original, expanded, supplementary and development panels separately.
Aggregate raw counts over the four disjoint test groups, never page averages.
No training, new model selection, or model inference is done here.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import acl_rescore as sc
from acl_cohorts import D, OL, ROOT, T, O, load, save, sha
from eventnet_dual_panels import ARMS, BASE, CASES, SEED, SPEC, rows


ORIG = D / "eventnet_dual"
AUDIT = BASE / "scored"
TEST = ("main", "extra", "new42", "other")
GROUPS = ("main", "extra", "dev30", "new42", "other")
NAMES = ["reference", "predicted", "matches", "pitch_matches", "duration_matches",
         "edit", "tokens", "empty", "failed", "conversion_failed", "capped", "inputs"]


def csv_rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def metadata():
    cfg = load(SPEC)
    scored = {p: {} for p in GROUPS}
    for r in rows():
        i = r["id"]
        scored[r["panel"]][i] = r
        sc.R[i] = r
        file = ROOT / r["reference"]
        assert sha(file) == r["reference_sha256"]
        assert sha(file.with_suffix(".lmx")) == r["lmx_sha256"]
    for group, members in scored.items():
        assert len(members) == cfg["sizes"][group][2]
    assert sum(len(scored[n]) for n in TEST) == 1493
    code = [Path(__file__), ROOT / "tools/acl_rescore.py", T / "score_folds.py",
            O / "external_comparison_v1/score.py", ROOT / "tools/rebuttal_metrics.py",
            ROOT / "tools/staff_query_lmx.py", ROOT / "tools/staff_query_evaluate.py",
            ROOT / ".local-tools/olimpic-icdar24/app/linearization/Linearizer.py",
            ROOT / ".local-tools/olimpic-icdar24/app/linearization/Delinearizer.py"]
    marker = AUDIT / "protocol.json"
    flags = dict(code={p.name:sha(p) for p in code}, manifest=sha(SPEC), seed=SEED,
                 event="system multiset", ser="aggregate edit / reference tokens")
    if marker.exists():
        assert load(marker) == flags
    else:
        save(marker, flags)
        for p in code:
            (AUDIT / p.name).write_bytes(p.read_bytes())
    return cfg, scored


def predictions():
    spec = load(SPEC)
    available = {}
    for sub in ["eval", "control", "supplement/eventnet"]:
        base = ORIG / sub
        file = base / "scores.csv"
        if not file.exists():
            continue
        for r in csv_rows(file):
            if "case" in r:
                case = r["case"]
            else:
                key = [int(r["shots"]), int(r["steps"])]
                case = next((c for c, pair in CASES.items() if key == pair), None)
                if case is None:
                    continue
            assert r["setting"] in spec[case]
            full = (r["panel"], case, r["arm"], r["setting"])
            assert full not in available
            available[full] = r
    return available


def zeus_inputs(groups):
    short = D / "zeus" / OL
    extra = D / "zeus_replication"
    full = D / "ol_adapt_v2/zeus720" / str(SEED)
    out = BASE / "zeus"
    complete = load(out / "complete.json")
    assert complete["protocol"] == sha(out / "protocol.json")
    protocol = load(out / "protocol.json")
    assert protocol["panels"] == sha(SPEC)
    assert protocol["model"] == load(short / "protocol.json")["model"]
    batch = {c:{} for c in CASES}
    for filename, h in complete["hashes"].items():
        assert sha(out / filename) == h
        for case, outputs in load(out / filename).items():
            assert not batch[case].keys() & outputs.keys()
            batch[case].update(outputs)
    result = {}
    for case, (k, steps) in CASES.items():
        key = "zero" if not k else f"{SEED}_{k}"
        folder = full if steps == 720 else short / key
        info = load(folder / "result.json")
        assert info["weights"] == sha(folder / "readout.npz") == protocol["weights"][case]
        assert info["support"] == sum(sc.M["supports"][OL][str(SEED)][:k], [])
        if steps == 720:
            files = {n: full / f"{n}.json" for n in ("main", "extra")}
            assert all(sha(p) == info["hashes"][n] for n, p in files.items())
        else:
            files = dict(main=folder / "predictions.json", extra=extra / f"{key}.json")
            assert load(extra / "protocol.json")["readouts"][key] == info["weights"]
            assert load(extra / f"scores/{key}.json")["hash"].startswith(sha(files["extra"]))
            assert load(D / f"rescore/zeus/{OL}/{key}/{OL}.json")["hash"].startswith(sha(files["main"]))
        assert set(batch[case]) == set().union(*(groups[p] for p in ("new42", "other", "dev30")))
        for panel, members in groups.items():
            if panel in files:
                path = files[panel]
            else:
                path = out / panel / f"{case}.json"
                old = {i:batch[case][i] for i in members}
                if not path.exists():
                    save(path, old)
                assert load(path) == old
            result[panel, case, "zeus", "public" if k == 0 else "readout"] = dict(
                path=path.relative_to(ROOT).as_posix(), sha256=sha(path), threshold=None)
    return result


def totals(blocks):
    return sc.flatten(Counter({k:sum(r[k] for r in blocks) for k in NAMES}))


def audit_one(key, info, members):
    panel, case, arm, setting = key
    path = ROOT / info["path"]
    assert sha(path) == info["sha256"]
    dest = AUDIT / panel / case / arm / f"{setting}.json"
    signature = dict(protocol=sha(AUDIT / "protocol.json"), sha256=sha(path),
                     threshold=info["threshold"], file=info["path"])
    if not dest.exists():
        pred = load(path)
        assert set(pred) == set(members)
        t = None if arm == "zeus" else float(info["threshold"])
        raw = sc.rescore(pred, OL, threshold=t, cap=700, dev=True)
        failures = raw["failures"]
        units = {}
        for i, s in raw["pages"].items():
            truth = sc.truth_seq(i)
            if arm == "zeus":
                seq = pred[i].split()
            else:
                events = [e for e in pred[i] if e[0] >= t]
                try:
                    seq = sc.seq_from_events(events)
                except (ImportError, ModuleNotFoundError):
                    raise
                except Exception as exc:
                    failures.append([i, "xml_to_lmx", repr(exc)])
                    s["conversion_failed"] = 1
                    seq = []
            s["edit"] = sc.distance(seq, truth)
            s["tokens"] = len(truth)
            units[i] = {k:s[k] for k in NAMES}
        save(dest, dict(source=signature, results=totals(list(units.values())),
                        systems=units, failures=failures))
    entry = load(dest)
    assert signature == entry["source"]
    assert set(entry["systems"]) == set(members)
    v = totals(list(entry["systems"].values()))
    assert v == entry["results"]
    if arm != "zeus":
        for k in NAMES[:5] + ["empty"]:
            assert int(info[k]) == v[k], (key, k, v[k], info[k])
    print(*key, "Event", round(v["event_f1"], 3), "SER", round(v["ser"], 3),
          "failures", len(entry["failures"]), flush=True)
    return entry


def table_record(arm, case, setting, panel, members, units):
    pages = defaultdict(list)
    by_work = defaultdict(list)
    for i, r in members.items():
        pages[r["page"]].append(units[i])
        by_work[r["work"]].append(units[i])
    head = dict(arm=arm, case=case, shots=CASES[case][0], steps=CASES[case][1], setting=setting, panel=panel)
    page_rows = [dict(**head, page=p, **totals(v)) for p, v in pages.items()]
    work_rows = [dict(**head, work=w, **totals(v)) for w, v in by_work.items()]
    result = dict(**head, works=len(by_work), pages=len(pages), **totals(list(units.values())))
    assert all(result[k] == sum(r[k] for r in page_rows) == sum(r[k] for r in work_rows) for k in NAMES)
    if panel == "test":
        assert (result["works"], len(pages), result["inputs"], result["reference"], result["tokens"]) == (
            100, 407, 1493, 95369, 405104)
    return result, page_rows, work_rows


def run(allow_partial=False):
    spec, groups = metadata()
    pending = predictions()
    if (BASE / "zeus/complete.json").exists():
        pending.update(zeus_inputs(groups))
    complete = sum(len(spec[c]) * len(ARMS) + 1 for c in CASES) * len(GROUPS)
    if not allow_partial:
        assert len(pending) == complete, (len(pending), complete)
    table, pages, works, problems = [], [], [], []
    cases = sorted({k[1:] for k in pending})
    for case, arm, name in cases:
        test, combined = {}, {}
        for panel in GROUPS:
            key = (panel, case, arm, name)
            if key not in pending:
                continue
            entry = audit_one(key, pending[key], groups[panel])
            problems.extend([[*key, *failure] for failure in entry["failures"]])
            units = entry["systems"]
            result, pg, wrk = table_record(arm, case, name, panel, groups[panel], units)
            table.append(result)
            pages.extend(pg)
            works.extend(wrk)
            if panel in TEST:
                test.update(groups[panel])
                combined.update(units)
        if len(combined) == 1493:
            result, pg, wrk = table_record(arm, case, name, "test", test, combined)
            table.append(result)
            pages.extend(pg)
            works.extend(wrk)
    assert allow_partial or len(table) == 210
    out = AUDIT / "partial" if allow_partial else AUDIT
    out.mkdir(exist_ok=True)
    for k, records in [("scores", table), ("pages", pages), ("works", works)]:
        sc.table(out / f"{k}.csv", records)
    save(out / "failures.json", problems)
    print("Scored", len(pending), "/", complete, "predictions. Failures", len(problems))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--available", action="store_true")
    run(parser.parse_args().available)
