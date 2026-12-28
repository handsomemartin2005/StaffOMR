"""Read-only diagnostics by duration, work and page for the frozen predictions."""
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import importlib.util

from score_eventnet_dual import (
    ARMS, AUDIT, CASES, GROUPS, ORIG, ROOT, TEST, csv_rows, load, metadata,
    save, sc, sha,
)

ENDPOINT = {"zero":"vsm4", "five":"vsm", "fifty":"hvsm4"}
ZEUS = {"zero":"public", "five":"readout", "fifty":"readout"}
TRIPLET = Fraction(1, 3)


def measurements():
    scores = csv_rows(AUDIT / "scores.csv")
    assert len(scores) == 210
    for r in scores:
        for k in ("shots", "steps", "works", "pages", "inputs", "reference", "predicted",
                  "matches", "pitch_matches", "duration_matches", "edit", "tokens",
                  "empty", "failed", "capped", "conversion_failed"):
            r[k] = int(r[k])
        for k in ("event_f1", "pitch_f1", "duration_f1", "ser"):
            r[k] = float(r[k])
        r["precision"] = 100*r["matches"]/max(1, r["predicted"])
        r["recall"] = 100*r["matches"]/r["reference"]
        r["fp"] = r["predicted"] - r["matches"]
        r["fn"] = r["reference"] - r["matches"]
        assert abs(r["ser"] - 100*r["edit"]/r["tokens"]) < 1.e-9
        assert abs(r["event_f1"] - 200*r["matches"]/(r["predicted"]+r["reference"])) < 1.e-9
    return scores


def comparisons(scores):
    metrics = ("event_f1", "pitch_f1", "duration_f1", "precision", "recall", "ser", "matches", "fp", "fn")
    groups = {}
    for kind in ("work", "page"):
        by_unit = defaultdict(dict)
        for r in csv_rows(AUDIT / (kind + "s.csv")):
            key = (r["panel"], r["case"], r["arm"], r["setting"])
            assert r[kind] not in by_unit[key]
            by_unit[key][r[kind]] = float(r["event_f1"])
        groups[kind] = by_unit
    metric = {(r["panel"], r["case"], r["arm"], r["setting"]):r for r in scores}
    contrasts, per_work = [], []
    for key, target in metric.items():
        panel, case, a, t = key
        if a != "dual":
            continue
        for arm in (*ARMS[:-1], "zeus"):
            comp = (panel, case, arm, ZEUS[case] if arm == "zeus" else t)
            ref = metric[comp]
            out = dict(panel=panel, case=case, setting=t, comparison=arm,
                       comparison_setting=comp[-1], dual=target["event_f1"], reference_arm=ref["event_f1"])
            out.update({"delta_"+f: target[f]-ref[f] for f in metrics})
            for kind, data in groups.items():
                assert data[key].keys() == data[comp].keys()
                assert len(data[key]) == target[kind+"s"]
                delta = {k:v-data[comp][k] for k,v in data[key].items()}
                for name, n in [("wins",sum(d>0 for d in delta.values())),
                                ("ties",sum(d==0 for d in delta.values())),
                                ("losses",sum(d<0 for d in delta.values()))]:
                    out[kind+"_"+name] = n
                if kind == "work" and panel == "test" and t == ENDPOINT[case]:
                    per_work.extend(dict(case=case, setting=t, work=i, comparison=arm,
                                         reference_arm=data[comp][i], dual=data[key][i],
                                         delta_event_f1=v) for i,v in delta.items())
            contrasts.append(out)
    assert len(contrasts) == 192 and len(per_work) == 1200
    sc.table(ORIG / "paired.csv", contrasts)
    sc.table(ORIG / "work_differences.csv", per_work)
    sc.table(ORIG / "full_test.csv", [r for r in scores if r["panel"] == "test"])
    sc.table(ORIG / "key_results.csv", [r for r in scores if r["setting"] in
                                       (ENDPOINT[r["case"]], ZEUS[r["case"]])])


def durations(scores, groups):
    # Separate duration-only hits and pitch-with-duration hits. A false 1/3
    # duration is not automatically a particular ordinary note misread as 1/3.
    parts = defaultdict(Counter)
    pages = defaultdict(Counter)
    typed = Counter()
    for case, name in ENDPOINT.items():
        for arm in ARMS:
            for panel in GROUPS:
                entry = load(AUDIT / panel / case / arm / (name + ".json"))
                path = ROOT / entry["source"]["file"]
                assert sha(path) == entry["source"]["sha256"]
                pred = load(path)
                assert pred.keys() == groups[panel].keys()
                for i, values in pred.items():
                    row = groups[panel][i]
                    kept = [e for e in values if e[0] >= float(entry["source"]["threshold"])]
                    output = Counter(sc.token(e[1], e[2]) for e in kept)
                    gold = sc.gold(i)
                    g, p, correct = Counter(), Counter(), Counter()
                    for acc, events in [(g, gold), (p, output), (correct, gold & output)]:
                        for (_, d), n in events.items():
                            acc[d] += n
                    assert sum(correct.values()) == entry["systems"][i]["matches"]
                    triplet = sum(Fraction(e[2]) == TRIPLET and e[-1][1:4] == [3, 0, 1] for e in kept)
                    for section in ([panel, "test"] if panel in TEST else [panel]):
                        k = (case, arm, section)
                        for value in set(g) | set(p):
                            parts[k, value].update(reference=g[value], predicted=p[value],
                                                   event_matches=correct[value],
                                                   duration_matches=min(g[value],p[value]))
                        v = pages[k, row["page"]]
                        v.update(reference=g[TRIPLET], predicted=p[TRIPLET],
                                 eighth_triplet=triplet, duration_matches=min(g[TRIPLET],p[TRIPLET]),
                                 event_matches=correct[TRIPLET])
                        if g[TRIPLET] == 0:
                            typed[k] += p[TRIPLET]
    durations_table, short_table, page_table = [], [], []
    for row in scores:
        case, arm, panel = k = (row["case"], row["arm"], row["panel"])
        if arm == "zeus" or row["setting"] != ENDPOINT[case]:
            continue
        values = [(d, v) for (base, d),v in parts.items() if base == k]
        assert sum(v["event_matches"] for _,v in values) == row["matches"]
        assert sum(v["duration_matches"] for _,v in values) == row["duration_matches"]
        head = dict(case=case, arm=arm, panel=panel, setting=row["setting"])
        for d, v in sorted(values):
            n = v["reference"] + v["predicted"]
            durations_table.append(dict(**head, quarter_units=str(d), **v,
                                        event_f1=200*v["event_matches"]/max(n, 1),
                                        duration_f1=200*v["duration_matches"]/max(n, 1)))
        table = [(pg, v) for (base, pg),v in pages.items() if base == k]
        assert len(table) == row["pages"]
        page_table.extend(dict(**head, page=pg, **v) for pg,v in table)
        t = parts[k, TRIPLET]
        short_table.append(dict(**head, **t, pages=len(table),
                                pages_without=sum(v["reference"] == 0 for _,v in table),
                                false_positive_pages=sum(v["reference"] == 0 and v["predicted"] > 0 for _,v in table),
                                predictions_on_negative_pages=sum(v["predicted"] for _,v in table if not v["reference"]),
                                predictions_on_negative_systems=typed[k],
                                eighth_triplet=sum(v["eighth_triplet"] for _,v in table)))
    sc.table(ORIG / "duration_breakdown.csv", durations_table)
    sc.table(ORIG / "third_duration.csv", short_table)
    sc.table(ORIG / "third_duration_pages.csv", page_table)
    for item in short_table:
        if item["panel"]=="test":
            print(item, flush=True)


def check_ser(groups):
    # Independent slow upstream Levenshtein on an audit sample, no new inference.
    path = ROOT / ".local-tools/olimpic-icdar24/zeus/ser_metric.py"
    spec = importlib.util.spec_from_file_location("zeus_ser", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    records = []
    for panel in GROUPS:
        sample = sorted(groups[panel])[0]
        for case, name in ENDPOINT.items():
            for arm in ("dual", "zeus"):
                setting = ZEUS[case] if arm == "zeus" else name
                original = load(AUDIT / panel / case / arm / (setting+".json"))
                s = original["systems"][sample]
                seq = load(ROOT / original["source"]["file"])[sample]
                if arm != "zeus":
                    seq = " ".join(sc.seq_from_events([e for e in seq if e[0] >= .25]))
                truth = " ".join(sc.truth_seq(sample))
                ref = module.ser_metric([truth], [seq])["SER"]
                assert abs(ref - 100*s["edit"]/s["tokens"]) < 1.e-9
                records.append(dict(panel=panel, id=sample, case=case, arm=arm, ser=ref))
    save(ORIG / "ser_check.json", dict(upstream=sha(path), sample="first sorted ID in each group",
                                      runner=sha(Path(__file__)), records=records))
    print("SER cross-checks", len(records), flush=True)


if __name__ == "__main__":
    _, groups = metadata()
    results = measurements()
    comparisons(results)
    durations(results, groups)
    check_ser(groups)
