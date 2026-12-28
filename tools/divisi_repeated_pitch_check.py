"""Score real repeated-note pairs and verify the duration-swap counterexample.

Uses only frozen, fixed-proposal five-page predictions. No model updates.
Run with python -B tools/divisi_repeated_pitch_check.py from the Staff root.
"""
import csv
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

from score_divisi_binding import OUT, REF, ROOT, TEST, cases, count, load, match, sha, token

DEST = OUT.parent / "repeated_pitch_audit"


def write(name, data):
    with (DEST / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def run():
    assert __debug__
    protocol = load(OUT / "protocol.json")
    arms = tuple(protocol["weights"])
    assert sha(ROOT / "outputs/ten_per_dataset/manifest.json") == protocol["manifest"]
    audit = load(OUT / "fixed_audit.json")
    assert sha(OUT / "fixed_scores.csv") == audit["scores"]
    assert sha(OUT / "protocol.json") == audit["protocol"]
    assert sha(REF / "audit.json") == audit["reference"]
    with (OUT / "fixed_scores.csv").open(encoding="utf-8-sig") as f:
        baseline = {(r["split"],r["arm"]):r for r in csv.DictReader(f)}
    totals = defaultdict(Counter)
    pages = defaultdict(Counter)
    examples = []
    for panel in TEST:
        base = OUT / panel
        ref = REF / (panel+".json")
        assert sha(ref) == load(REF / "audit.json")["counts"][panel]["sha"]
        gold = load(ref)
        xy = load(base / "points.json")
        pred = {}
        for arm in arms:
            meta = load(base / (arm+"_meta.json"))
            assert meta["protocol"] == audit["protocol"] and meta["coords"] == sha(base / "points.json")
            file = base / (arm+".json")
            assert meta["predictions"] == sha(file)
            pred[arm] = load(file)
            assert pred[arm].keys() == gold.keys() == xy.keys()
        for system, info in gold.items():
            notes = info["items"]
            mapping = match([n[:3] for n in notes], xy[system])
            pairs = cases(notes, mapping)["repeat"]
            attrs = {}
            for arm in arms:
                events = pred[arm][system]
                assert [e[:3] for e in events] == xy[system]
                attrs[arm] = {i:token(*events[j][3:]) for i,j in mapping.items()}
            for a,b in pairs:
                left,right = notes[a], notes[b]
                p,d,e = F(left[3]),F(left[4]),F(right[4])
                assert p == F(right[3]) and d != e and left[5] != right[5]
                reference = ((p,d),(p,e))
                swapped = reference[::-1]
                # Controlled perturbation of the two reference labels, never a model score.
                assert (Counter(reference) & Counter(swapped)).total() == 2
                assert sum(x==y for x,y in zip(reference,swapped)) == 0
                statuses = {}
                for arm in arms:
                    pair = attrs[arm][a],attrs[arm][b]
                    statuses[arm] = ("correct" if pair==reference else "swapped" if pair==swapped
                                     else "other_duration" if pair[0][0]==pair[1][0]==p else "pitch_error")
                for arm,status in statuses.items():
                    c = pages[panel,info["page"],arm]
                    c["pairs"] += 1
                    c[status] += 1
                    # Exactly the same pair set for the two models in each comparison.
                    if status in ("correct","swapped") and statuses["dual"] in ("correct","swapped"):
                        c["both_inventory"] += 1
                        c["model_wins"] += int(status=="correct" and statuses["dual"]=="swapped")
                        c["divisi_wins"] += int(status=="swapped" and statuses["dual"]=="correct")
                if "swapped" in statuses.values():
                    examples.append(dict(panel=panel,page=info["page"],system=system,
                        note_a=left[6],note_b=right[6],midi=str(p),duration_a=str(d),duration_b=str(e),
                        center_a=str(xy[system][mapping[a]]),center_b=str(xy[system][mapping[b]]),**statuses))
    fields = ("pairs","correct","swapped","other_duration","pitch_error","both_inventory","model_wins","divisi_wins")
    per_page = []
    for (panel,page,arm),c in pages.items():
        per_page.append(dict(panel=panel,page=page,arm=arm,**{k:c[k] for k in fields}))
        totals["full",arm].update(c)
        if panel=="main":
            totals["main",arm].update(c)
    summary = []
    for split in ("main","full"):
        for arm in arms:
            c = totals[split,arm]
            b = baseline[split,arm]
            assert c["pairs"] == sum(c[k] for k in fields[1:5]) == int(b["repeat_pairs"])
            assert c["swapped"] == int(b["repeat_swaps"])
            assert c["pairs"]-c["pitch_error"] == int(b["repeat_pitch_pairs"])
            row = dict(split=split,arm=arm,**{k:c[k] for k in fields},
                       pair_accuracy=round(100*c["correct"]/c["pairs"],4),
                       swaps_given_inventory=round(100*c["swapped"]/(c["correct"]+c["swapped"]),4))
            summary.append(row)
            print(row)
    DEST.mkdir(exist_ok=True)
    write("pairs.csv",summary)
    write("pages_with_pairs.csv",per_page)
    write("observed_swaps.csv",examples)
    # Exercise the production spatial scorer with the exact C4 example.
    g = [[0,20,64,"60","1","0/0",1],[0,60,64,"60","1/2","0/1",2]]
    v = [[0,20,64,"C0@4","1/2"],[0,60,64,"C0@4","1"]]
    assignment = match([x[:3] for x in g],[x[:3] for x in v])
    counts = count(g,v,assignment,cases(g,assignment))
    assert counts["joint"] == 0 and counts["repeat_swaps"] == 1
    assert Counter((F(x[3]),F(x[4])) for x in g)==Counter(token(*x[3:]) for x in v)
    print("C4 quarter/eighth: inventory F1 100, joint accuracy 0, exact swaps 1.")


if __name__ == "__main__":
    run()
