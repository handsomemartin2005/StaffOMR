"""Rebuild derived EventNet tables using only the released counts and Python 3.

Run from the repo or the unpacked experiment folder. This step never touches
model weights, score images, training data or individual token sequences.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "outputs/acl_transfer/eventnet_dual"
ARMS = ("grammar", "grammar_modern", "shared", "dual")
ENDPOINT = {"zero": "vsm4", "five": "vsm", "fifty": "hvsm4"}
SHOTS = {"zero": (0, 0), "five": (5, 120), "fifty": (50, 720)}
TEST = ("main", "extra", "new42", "other")
DEV = ("dev30", "dev70", "dev120")
RULES = ("base", "rhythm", "remove", "add", "guard")
EVENT = ("reference", "predicted", "matches", "pitch_matches", "duration_matches")
RAW = EVENT + ("inputs", "edit", "tokens", "empty", "failed", "conversion_failed", "capped")
EXTRAS = ("added", "removed", "gold_third", "pred_third", "hits_third")
DEV_FIELDS = RAW + EXTRAS


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path, expected=None):
    with path.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    if expected is not None:
        assert len(data) == expected, (path, len(data), expected)
    return data


def write(path, data):
    assert data
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    tmp.replace(path)


def group(data, *keys):
    result = defaultdict(list)
    for r in data:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def index(data, *keys):
    result = {}
    for row in data:
        k = tuple(row[n] for n in keys)
        assert k not in result, k
        result[k] = row
    return result


def numbers(row, cols=RAW):
    return {k: int(row[k]) for k in cols}


def total(data, cols=RAW):
    return {k: sum(int(r[k]) for r in data) for k in cols}


def metrics(c):
    den = max(1, c["reference"] + c["predicted"])
    values = {name+"_f1": 200*c[field]/den for name, field in
              (("event", "matches"), ("pitch", "pitch_matches"), ("duration", "duration_matches"))}
    if c.get("tokens"):
        values["ser"] = 100*c["edit"]/c["tokens"]
    return values


def check_row(row, cols=RAW):
    c = numbers(row, cols)
    for field in EVENT[2:]:
        assert c[field] <= min(c["reference"], c["predicted"])
    assert c["matches"] <= min(c["pitch_matches"], c["duration_matches"])
    for field, value in metrics(c).items():
        assert abs(value - float(row[field])) < 1e-8, (field, row)
    return c


def paired_counts(values, prefix):
    return {prefix+"_"+key: sum(fn(v) for v in values) for key, fn in
            [("wins", lambda x: x > 0), ("ties", lambda x: x == 0), ("losses", lambda x: x < 0)]}


def budgets(path):
    tables, pages = [], []
    for folder, n in [("eval", 96), ("control", 32)]:
        tables.extend(rows(path/folder/"scores.csv", n))
        pages.extend(rows(path/folder/"pages.csv", 30*n))
    fields = ("panel", "arm", "shots", "steps", "setting")
    entries = index(tables, *fields)
    pg = group(pages, *fields)
    assert entries.keys() == pg.keys()
    train = index(rows(path/"training.csv", 28), "arm", "shots", "steps")
    for key, r in entries.items():
        panel, arm, k, steps, _ = key
        ref = train[arm, k, steps]
        assert all(r[z] == ref[z] for z in ("sample_stream", "parameters", "threshold", "checkpoint"))
        assert r["seed"] == "77142" and float(r["threshold"]) == .25
        assert len(index(pg[key], "page")) == (10 if panel == "main" else 50)
        assert check_row(r, EVENT) == total(pg[key], EVENT)
        assert int(r["support_systems"]) == {0: 0, 1: 4, 5: 14, 10: 34, 20: 70, 50: 184}[int(k)]
        assert len({entries[panel, a, k, steps, r["setting"]]["sample_stream"] for a in ARMS}) == 1
    ordered = sorted(tables, key=lambda r: (r["panel"] != "main", int(r["shots"]), int(r["steps"]),
                                              r["setting"] != "raw", r["setting"], ARMS.index(r["arm"])))
    write(path/"budgets.csv", [{k: v for k, v in r.items() if k != "path"} for r in ordered])
    return entries


def test_counts(path, budget):
    base = path/"supplement/scored"
    keys = ("panel", "case", "arm", "setting")
    summary = index(rows(base/"scores.csv", 210), *keys)
    units = {}
    for unit, count in [("page", 29540), ("work", 10010)]:
        table = rows(base/(unit+"s.csv"), count)
        for r in table:
            check_row(r)
        units[unit] = {k: {n[0]: v for n, v in index(data, unit).items()}
                       for k, data in group(table, *keys).items()}
        assert units[unit].keys() == summary.keys()
    published = index(rows(path/"full_test.csv", 35), *keys)
    main_keys = index(rows(path/"key_results.csv", 90), *keys)
    for key, score in summary.items():
        panel, case, arm, setting = key
        actual = check_row(score)
        for u, data in units.items():
            assert actual == total(data[key].values()) and int(score[u+"s"]) == len(data[key])
        if panel in ("main", "extra") and arm != "zeus":
            k, steps = SHOTS[case]
            row = budget[panel, arm, str(k), str(steps), setting]
            assert numbers(score, EVENT) == numbers(row, EVENT)
        if setting == ENDPOINT[case] or arm == "zeus":
            assert actual == check_row(main_keys[key])
        if panel == "test":
            assert actual == check_row(published[key])
            assert (actual["reference"], actual["tokens"], actual["inputs"]) == (95369, 405104, 1493)
            assert (score["pages"], score["works"]) == ("407", "100")
            merged = {}
            for name in TEST:
                part = units["page"][name, case, arm, setting]
                assert merged.keys().isdisjoint(part)
                merged.update(part)
            assert len(merged) == 407 and merged.keys() == units["page"][key].keys()
            by_work = defaultdict(Counter)
            for pg, v in merged.items():
                assert numbers(v) == numbers(units["page"][key][pg])
                by_work[pg.split("/")[1]].update(numbers(v))
            assert by_work.keys() == units["work"][key].keys()
            assert all(dict(c) == numbers(units["work"][key][i]) for i, c in by_work.items())
    for r in rows(path/"paired.csv", 192):
        p, c, t = r["panel"], r["case"], r["setting"]
        a = p, c, "dual", t
        b = p, c, r["comparison"], r["comparison_setting"]
        for field in ("event_f1", "pitch_f1", "duration_f1", "matches", "ser"):
            value = float(summary[a][field]) - float(summary[b][field])
            assert abs(value - float(r["delta_"+field])) < 1e-8
        for u, data in units.items():
            diff = [float(r0["event_f1"]) - float(data[b][i]["event_f1"]) for i, r0 in data[a].items()]
            assert all(int(r[k]) == v for k, v in paired_counts(diff, u).items())
    return units["page"]


def strata(path, pages):
    thirds = group(rows(path/"third_duration_pages.csv", 10128), "panel", "case", "arm", "setting")
    brief = index(rows(path/"third_duration.csv", 72), "panel", "case", "arm", "setting")
    results = []
    for arm in ARMS:
        key = "test", "fifty", arm, "hvsm4"
        small = {r["page"]: r for r in thirds[key]}
        assert small.keys() == pages[key].keys()
        for present in [True, False]:
            ids = [i for i, r in small.items() if (int(r["reference"]) > 0) == present]
            assert len(ids) == (64 if present else 343)
            c = total([pages[key][i] for i in ids])
            t = total([small[i] for i in ids], ("reference", "predicted", "event_matches"))
            results.append(dict(arm=arm, third_present=int(present), pages=len(ids), **c, **metrics(c),
                                **{"third_"+k: v for k, v in t.items()}))
            if not present:
                assert t["predicted"] == int(brief[key]["predictions_on_negative_pages"])
        assert total([r for r in results if r["arm"] == arm]) == total(pages[key].values())
    write(path/"third_strata.csv", results)


def development(path, test_pages):
    base = path/"rhythm_dev"
    hashes = load(base/"directions.json")
    for f, field in [("directions.csv", "scores"), ("directions_pages.csv", "pages"),
                     ("rhythm_protocol.json", "base")]:
        assert hashes[field] == sha(base/f)
    by_part = index(rows(base/"directions.csv", 30), "panel", "arm", "method")
    detail = group(rows(base/"directions_pages.csv", 3750), "panel", "arm", "method")
    assert by_part.keys() == detail.keys()
    result = []
    for arm in ("dual", "shared"):
        baseline = {}
        for rule in RULES:
            pages = {}
            for part in DEV:
                key = part, arm, rule
                summary = by_part[key]
                items = detail[key]
                assert check_row(summary, DEV_FIELDS) == total(items, DEV_FIELDS)
                assert len(items) == int(summary["pages"])
                assert len({r["page"].split("/")[1] for r in items}) == int(summary["works"])
                for row in items:
                    assert row["page"] not in pages
                    pages[row["page"]] = check_row(row, DEV_FIELDS)
            assert len(pages) == 375 and pages.keys().isdisjoint(test_pages)
            if rule == "base":
                baseline = pages
            assert pages.keys() == baseline.keys()
            gaps, page_diffs = Counter(), []
            for name, c in pages.items():
                b = baseline[name]
                assert all(b[k] == c[k] for k in ("predicted", "reference", "pitch_matches",
                                                 "inputs", "tokens", "gold_third"))
                assert b["pred_third"] - c["removed"] + c["added"] == c["pred_third"]
                difference = c["matches"] - b["matches"]
                gaps[name.split("/")[1]] += difference
                page_diffs.append(difference)
            assert len(gaps) == 100
            aggregated = total(pages.values(), DEV_FIELDS)
            assert (aggregated["inputs"], aggregated["reference"], aggregated["tokens"]) == (1438, 90731, 378119)
            negative = [c for c in pages.values() if not c["gold_third"]]
            positives = [c for c in pages.values() if c["gold_third"]]
            result.append(dict(arm=arm, method=rule, works=len(gaps), pages=len(pages),
                               **aggregated, **metrics(aggregated), negative_pages=len(negative),
                               false_on_negative=sum(c["pred_third"] for c in negative),
                               positive_event_f1=metrics(total(positives))["event_f1"],
                               negative_event_f1=metrics(total(negative))["event_f1"],
                               delta_matches=sum(gaps.values()), **paired_counts(gaps.values(), "work"),
                               **paired_counts(page_diffs, "page")))
    write(base/"combined.csv", result)
    check_groups(base, detail)


def check_groups(base, detail):
    marker = load(base/"groups_check.json")
    for filename, field in [("groups_protocol.json", "protocol"), ("groups.csv", "scores"),
                            ("groups_pages.csv", "pages")]:
        assert sha(base/filename) == marker[field]
    lock = load(base/"groups_protocol.json")
    assert lock["previous"] == sha(base/"directions.json")
    assert lock["net"] == load(base/"fit.json")["checkpoint"]
    assert load(base/"fit.json")["protocol"] == sha(base/"rhythm_protocol.json")
    table = index(rows(base/"groups.csv", 8), "arm", "panel")
    by_group = group(rows(base/"groups_pages.csv", 750), "arm", "panel")
    for arm in ("dual", "shared"):
        all_rows = []
        for name in (*DEV, "combined"):
            if name == "combined":
                items = all_rows
                assert len(index(items, "page")) == 375
            else:
                items = by_group[arm, name]
                all_rows.extend(items)
                raw = index(detail[name, arm, "base"], "page")
                assert raw.keys() == index(items, "page").keys()
                for row in items:
                    c = check_row(row, DEV_FIELDS)
                    b = numbers(raw[row["page"],], DEV_FIELDS)
                    assert all(c[k] == b[k] for k in ("predicted", "reference", "pitch_matches",
                                                      "inputs", "tokens", "gold_third"))
                    assert c["matches"] - b["matches"] == int(row["difference"])
                    assert b["pred_third"] + c["added"] - c["removed"] == c["pred_third"]
            combined = table[arm, name]
            assert check_row(combined, DEV_FIELDS) == total(items, DEV_FIELDS)
            gaps = Counter()
            for row in items:
                gaps[row["page"].split("/")[1]] += int(row["difference"])
            assert (len(items), len(gaps)) == (int(combined["pages"]), int(combined["works"]))
            assert int(combined["delta_matches"]) == sum(gaps.values())
            assert all(int(combined[k]) == n for k, n in paired_counts(gaps.values(), "work").items())
            neg = [x for x in items if not int(x["gold_third"])]
            assert int(combined["negative_pages"]) == len(neg)
            assert int(combined["false_on_negative"]) == sum(int(x["pred_third"]) for x in neg)


def domains(path):
    dest = path/"domains"
    records = []
    for d, count in [(dest, 24), (dest/"fixed", 12)]:
        marker = load(d/"complete.json")
        for label in ("protocol", "scores", "pages"):
            assert marker[label] == sha(d/(label + (".json" if label == "protocol" else ".csv")))
        scores = index(rows(d/"scores.csv", count), "dataset", "arm")
        units = group(rows(d/"pages.csv", 10*count), "dataset", "arm")
        assert scores.keys() == units.keys()
        for (name, arm), row in scores.items():
            block = units[name, arm]
            assert len(index(block, "page")) == 10
            metric = "center_f1" if name == "DeepScoresV2" else "event_f1"
            if metric == "event_f1":
                assert check_row(row, EVENT) == total(block, EVENT)
                for pg in block:
                    check_row(pg, EVENT)
            else:
                assert numbers(row, EVENT[:3]) == total(block, EVENT[:3])
                for x in [row, *block]:
                    den = int(x["reference"]) + int(x["predicted"])
                    assert abs(float(x[metric]) - 200*int(x["matches"])/den) < 1e-8
            ref = scores[name, "grammar"]
            assert all(row[k] == ref[k] for k in ("sample_stream" if d == dest else "stream", "seed", "reference"))
            reference = {r["page"]: r for r in units[name, "grammar"]}
            assert all(r["reference"] == reference[r["page"]]["reference"] for r in block)
            base = {i: float(r[metric]) for i, r in reference.items()}
            diff = [float(r[metric]) - base[r["page"]] for r in block]
            records.append(dict(dataset=name, arm=arm, metric=metric, units=10, inputs=row.get("inputs", 10),
                                seed=row["seed"], threshold=row["threshold"], empty=row["empty"],
                                **numbers(row, EVENT[:3]), score=float(row[metric]),
                                delta_vs_cnn=float(row[metric])-float(ref[metric]), **paired_counts(diff, "page")))
    assert len(group(records, "dataset")) == 9
    assert all({r["arm"] for r in block} == set(ARMS) for block in group(records, "dataset").values())
    write(dest/"comparison.csv", records)


def run(path=DATA, olimpic_only=False):
    pages = test_counts(path, budgets(path))
    strata(path, pages)
    development(path, pages["test", "zero", "dual", "vsm4"])
    print("Verified 128 budgets, 210 scores, 29,540 test/diagnostic page rows, 10,010 work rows,"
          " 3,750 development and 750 onset-group page rows. Aggregated 407 test pages and 375 development pages separately.")
    if not olimpic_only:
        domains(path)
        print("Verified 9 panels, 36 architecture results, 360 fixed-unit rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--olimpic-only", action="store_true")
    args = parser.parse_args()
    run(args.data, args.olimpic_only)
