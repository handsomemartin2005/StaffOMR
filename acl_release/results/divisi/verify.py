"""Check the published tables and independently pool the included event counts."""
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "outputs"
VIEWS = OUT / "divisi_matched_views"
ABLATIONS = OUT / "divisi_smax_ablation"
COUNTS = ("reference", "predicted", "matches", "pitch_matches", "duration_matches")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_hash(path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path


def check_scores(record):
    total = record["reference"] + record["predicted"]
    for field, metric in zip(COUNTS[2:], ("event_f1", "pitch_f1", "duration_f1")):
        assert math.isclose(record[metric], 200 * record[field] / total), metric
    if "tokens" in record:
        assert math.isclose(record["ser"], 100 * record["edit"] / record["tokens"])


def check_pool(parts, total, fields):
    for key in fields:
        assert sum(int(p[key]) for p in parts) == total[key], key
    check_scores(total)


def check_tables():
    index = (HERE / "tables.md").read_text(encoding="utf-8")
    names = re.findall(r"\((tables/[^)]+\.tex)\)", index)
    assert len(names) == len(set(names)) == 34
    for name in names:
        body = (HERE / name).read_text(encoding="utf-8")
        assert r"\bottomrule" in body and "pendingScore" not in body, name
    main = {(r["dataset"], r["test_pages"], r["model"]): r for r in rows(HERE / "main.csv")}
    budget = {(r["dataset"], r["test_pages"], r["labeled_pages"]): r
              for r in rows(HERE / "budget.csv")}
    assert len(main) == 24 and len(budget) == 23
    tex = (HERE / "tables/aux_budget.tex").read_text(encoding="utf-8")
    panels = [("OLiMPiC", "10"), ("OLiMPiC", "407"), ("DoReMi", "10"), ("Koželuh", "10")]
    for line in tex.splitlines():
        if not re.match(r"^\d+ &", line):
            continue
        k, *values = re.sub(r"\\textbf\{([^}]+)\}", r"\1", line.rstrip(" \\")).split(" & ")
        for i, (dataset, n) in enumerate(panels):
            triple = values[3*i:3*i+3]
            if triple == ["--"] * 3:
                assert (dataset, n, k) not in budget
                continue
            record = budget[dataset, n, k]
            assert triple == [record[key] for key in
                              ("public_zeus_event_f1", "cnn_event_f1", "divisi_event_f1")]
            if k in ("0", "5"):
                for model, score in zip(("Single-branch CNN", "Divisi (Ours)"), triple[1:]):
                    assert main[dataset, n, model]["event_f1_" + k] == score
    assert [budget["DoReMi", "10", k]["cnn_event_f1"] for k in ("5", "10")] == ["55.30", "58.03"]
    return main


def check_olimpic(main):
    audit = read(ABLATIONS / "audit.json")
    for stem in ("summary", "checks"):
        check_hash(ABLATIONS / (stem + ".json"), audit[stem])
    summary = read(ABLATIONS / "summary.json")
    assert len(summary) == 18
    for group in summary.values():
        parts = [group[p] for p in ("main", "extra", "new42", "other")]
        for part in parts:
            check_scores(part)
        check_pool(parts, group["full"], COUNTS)
        assert group["main"]["reference"] == 1798 and group["full"]["reference"] == 95369
    for k in ("0", "5"):
        for panel, n in (("main", "10"), ("full", "407")):
            for arm, label in (("grammar", "Single-branch CNN"), ("dual", "Divisi (Ours)")):
                score = summary[arm + "/" + k][panel]["event_f1"]
                assert main["OLiMPiC", n, label]["event_f1_" + k] == f"{score:.2f}"


def check_views(main):
    for name, digest in read(VIEWS / "protocol.json")["files"].items():
        check_hash(ROOT / name.replace("\\", "/"), digest)
    groups = defaultdict(list)
    for r in rows(VIEWS / "pages.csv"):
        groups[r["dataset"], r["shots"], r["views"]].append(r)
    summary = read(VIEWS / "summary.json")
    assert len(groups) == len(summary) == 8
    for (ds, k, views), parts in groups.items():
        assert len(parts) == len({r["page"] for r in parts}) == 10
        key = ds.replace("ž", "z") + f"_{k}p_{views}v"
        total = summary[key]
        check_pool(parts, total, COUNTS + ("edit", "tokens"))
        if (k, views) in (("0", "4"), ("5", "1")):
            row = main[ds, "10", "Divisi (Ours)"]
            assert row["event_f1_" + k] == format(total["event_f1"], ".2f")
            assert row["lmx_ser_" + k] == format(total["ser"], ".2f")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without optimization to enable checks.")
    scores = check_tables()
    check_olimpic(scores)
    check_views(scores)
    print("OK: 34 tables, 24 main rows, 23 budget rows, 18 OLiMPiC groups, 8 view settings.")
