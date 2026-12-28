"""Post-hoc development analysis of triplet decisions with onset context.

Uses only the frozen base predictions and the proposed local changes.
No new models, parameter fitting, or test pages. The three-note rule treats
chords as one onset and checks for support from both original and local reads.
"""
from collections import Counter, defaultdict
from pathlib import Path

from acl_cohorts import ROOT, load, save, sha
from eventnet_dual_dev import DEV, MODELS, OUT, baseline
from eventnet_dual_rhythm import MODEL, WIDTH, eligible, revise
from eventnet_rhythm_holdout import SPEC
from score_eventnet_rhythm import values
from summarize_eventnet_dual import (DEV as PARTS, DEV_FIELDS, index, rows, total,
                                     write, metrics, paired_counts)

LOCK = OUT / "groups_protocol.json"


def supported_onsets(original, proposed):
    """Identify three adjacent onsets consistent with a triplet."""
    batches = defaultdict(list)
    for i, e in enumerate(original):
        batches[e[3]].append(i)
    supported = set()
    for staff in batches.values():
        columns = []
        for i in sorted(staff, key=lambda j: original[j][4]):
            x = original[i][4]
            if not columns or x - columns[-1][0] > 6:
                columns.append((x, []))
            if eligible(original[i][-1]):
                columns[-1][1].append(i)
        for a, b, c in zip(columns, columns[1:], columns[2:]):
            if not (a[1] and b[1] and c[1]):
                continue
            x, y = b[0]-a[0], c[0]-b[0]
            if x+y > WIDTH or max(x, y) > 2*min(x, y):
                continue
            counts = [sum(any(notes[i][2] == "1/3" for i in col)
                          for _, col in (a, b, c)) for notes in (original, proposed)]
            if min(counts) >= 1 and sum(counts) >= 3:
                supported.update(a[1]+b[1]+c[1])
    return supported


def apply(original, changes):
    proposed = list(original)
    for i, before, after, score in changes:
        assert original[i][2] == before and {before, after} == {"1/2", "1/3"}
        proposed[i] = revise(original[i], score)
        assert proposed[i][2] == after
    accept = supported_onsets(original, proposed)
    out = list(original)
    added = removed = 0
    for i, before, after, _ in changes:
        if (after == "1/3") == (i in accept):
            out[i] = proposed[i]
            added += after == "1/3"
            removed += after == "1/2"
    return out, added, removed


def score():
    from score_eventnet_dual import sc
    cfg = load(OUT/"directions.json")
    assert cfg["pages"] == sha(OUT/"directions_pages.csv")
    assert cfg["development"] == sha(DEV) and cfg["last"] == sha(SPEC)
    lock = dict(code=sha(Path(__file__)), previous=sha(OUT/"directions.json"), net=sha(MODEL),
                rule="3 adjacent onsets, within 6 px per chord, span <=192, gap ratio <=2, "
                     "one vote per model per onset, at least one from each and at least 3 in total",
                use="development-only, after the previous directional comparison")
    if LOCK.exists():
        assert load(LOCK) == lock
    else:
        save(LOCK, lock)
    baseline_rows = index([r for r in rows(OUT/"directions_pages.csv") if r["method"] == "base"],
                          "panel", "arm", "page")
    dev = load(DEV)
    dev["dev120"] = load(SPEC)["rows"]
    assert len({r["id"] for p in PARTS for r in dev[p]}) == 1438
    result = []
    for part in PARTS:
        members = {r["id"]: r for r in dev[part]}
        for i, r in members.items():
            assert r["panel"] == part and sha(ROOT/r["reference"]) == r["reference_sha256"]
            assert sha((ROOT/r["reference"]).with_suffix(".lmx")) == r["lmx_sha256"]
            sc.R[i] = r
        for arm in MODELS:
            folder = OUT/part/arm
            original = baseline(part, arm) if part != "dev120" else folder/"hvsm4.json"
            log = load(folder/"edits.json")
            assert sha(original) == log["source"] and log["model"] == lock["net"]
            predictions = load(original)
            assert predictions.keys() == members.keys()
            edits, pages = defaultdict(list), defaultdict(Counter)
            for i, *change in log["edits"]:
                edits[i].append(change)
            assert edits.keys() <= members.keys()
            for i, v in predictions.items():
                new, plus, minus = apply(v, edits[i])
                assert len(v) == len(new)
                assert all(p[0:2] == q[0:2] and p[3:6] == q[3:6] for p, q in zip(v, new))
                counts = values(i, new)
                counts.update(added=plus, removed=minus)
                pages[members[i]["page"]].update(counts)
            for pg, c in pages.items():
                ref = baseline_rows[part, arm, pg]
                assert all(int(ref[k]) == c[k] for k in
                           ("predicted", "reference", "pitch_matches", "tokens", "inputs", "gold_third"))
                assert int(ref["pred_third"]) - c["removed"] + c["added"] == c["pred_third"]
                result.append(dict(panel=part, arm=arm, method="group", page=pg, **{k:c[k] for k in DEV_FIELDS},
                                   **metrics(c), difference=c["matches"]-int(ref["matches"])))
            print(part, arm, "checked", len(pages), "pages", flush=True)
    assert len(result) == 750
    write(OUT/"groups_pages.csv", result)
    derive(OUT)
    save(OUT/"groups_check.json", dict(protocol=sha(LOCK), pages=sha(OUT/"groups_pages.csv"),
                                      scores=sha(OUT/"groups.csv")))


def derive(path):
    result = rows(path/"groups_pages.csv", 750)
    data = []
    for arm in MODELS:
        for part in (*PARTS, "combined"):
            items = [r for r in result if r["arm"] == arm and (part=="combined" or part==r["panel"])]
            assert len(index(items, "page")) == {"dev30":30, "dev70":225, "dev120":120, "combined":375}[part]
            c = total(items, DEV_FIELDS)
            gaps = Counter()
            for r in items:
                gaps[r["page"].split("/")[1]] += int(r["difference"])
            neg = [r for r in items if int(r["gold_third"]) == 0]
            pos = [r for r in items if int(r["gold_third"]) > 0]
            out = dict(panel=part, arm=arm, method="group", works=len(gaps), pages=len(items),
                       **c, **metrics(c), negative_pages=len(neg),
                       false_on_negative=sum(int(r["pred_third"]) for r in neg),
                       positive_event_f1=metrics(total(pos))["event_f1"],
                       negative_event_f1=metrics(total(neg))["event_f1"],
                       delta_matches=sum(gaps.values()), **paired_counts(gaps.values(), "work"))
            print(part, arm, "Event-F1", round(out["event_f1"], 3), "hits", c["hits_third"],
                  "false on negative", out["false_on_negative"], "delta", sum(gaps.values()), flush=True)
            data.append(out)
    write(path/"groups.csv", data)


if __name__ == "__main__":
    score()
