"""Check that the local correction only changes ratios and report development scores."""
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from acl_cohorts import ROOT, load, save, sha
from eventnet_dual_dev import OUT, DEV, MODELS, BASE, baseline
from eventnet_dual_rhythm import MODEL, PROTOCOL, eligible, revise
from score_eventnet_dual import sc, totals

THIRD = Fraction(1,3)


def values(i, vals):
    assert all(e[0] >= .25 for e in vals)
    gold = sc.gold(i)
    output = Counter(sc.token(e[1],e[2]) for e in vals)
    row = sc.counts(output,gold)
    row.update(inputs=1, empty=int(not vals))
    seq, truth = sc.seq_from_events(vals), sc.truth_seq(i)
    row.update(edit=sc.distance(seq,truth), tokens=len(truth))
    for name, events in (("gold_third",gold),("pred_third",output),("hits_third",gold & output)):
        row[name] = sum(n for (_,d),n in events.items() if d == THIRD)
    return row


def evaluate(panel, arm, rows):
    before = baseline(panel, arm)
    parent = OUT/panel/arm
    after = parent/"rhythm.json"
    log = load(parent/"edits.json")
    assert sha(before)==log["source"] and sha(after)==log["result"] and sha(MODEL)==log["model"]
    cfg = load(PROTOCOL)
    assert sha(before)==cfg["origin"][panel+"/"+arm]
    old,new = load(before),load(after)
    assert old.keys()==new.keys()=={r["id"] for r in rows}
    changes = {(i,n):(a,b,p) for i,n,a,b,p in log["edits"]}
    assert len(changes)==len(log["edits"])
    pages,works = defaultdict(lambda:[Counter(),Counter()]),defaultdict(lambda:[Counter(),Counter()])
    count = modified = add = remove = 0
    for r in rows:
        i = r["id"]
        assert len(new[i])==len(old[i])
        for n,(e,f) in enumerate(zip(old[i],new[i])):
            count += int(eligible(e[-1]))
            if e==f:
                continue
            a,b,p = changes[(i,n)]
            assert e[2]==a and f[2]==b and e[2]!=f[2] and f==revise(e,p)
            assert {a,b}=={"1/2","1/3"}
            add += b=="1/3"
            remove += b=="1/2"
            modified += 1
        for j,v in enumerate([old,new]):
            m = values(i,v[i])
            pages[r["page"]][j].update(m)
            works[r["work"]][j].update(m)
    assert modified==len(changes)==add+remove and count==log["candidates"]
    per_page = []
    results = []
    for j,name in enumerate(("base","rhythm")):
        block = [p[j] for p in pages.values()]
        scores = totals(block)
        assert scores==totals([v[j] for v in works.values()])
        if panel=="dev30" and j==0:
            assert scores == load(BASE/"scored/dev30/fifty"/arm/"hvsm4.json")["results"]
        summary = dict(panel=panel, arm=arm, method=name, works=len(works), pages=len(pages),
                       **scores, candidates=count, added=j*add, removed=j*remove)
        for field in ("gold_third","pred_third","hits_third"):
            summary[field] = sum(b[field] for b in block)
        summary.update(negative_pages=sum(not b["gold_third"] for b in block),
                       false_positive_pages=sum(b["pred_third"]>0 and not b["gold_third"] for b in block),
                       false_on_negative=sum(b["pred_third"] for b in block if not b["gold_third"]))
        for label,data in (("page",pages),("work",works)):
            diffs = [v[j]["matches"]-v[0]["matches"] for v in data.values()]
            for kind,n in [("wins",sum(x>0 for x in diffs)),("ties",diffs.count(0)),
                           ("losses",sum(x<0 for x in diffs))]:
                summary[label+"_"+kind] = n
        for p,pair in pages.items():
            b = pair[j]
            assert all(pair[0][k]==b[k] for k in ("inputs","predicted","reference","pitch_matches","tokens"))
            per_page.append(dict(panel=panel,arm=arm,method=name,page=p,**totals([b]),
                                 **{k:b[k] for k in ("gold_third","pred_third","hits_third")}))
        results.append(summary)
        print(panel, arm, name, *[round(summary[k],3) for k in ("event_f1","duration_f1","ser",
              "pred_third","hits_third","false_on_negative","added","removed","work_wins","work_losses")],
              flush=True)
    return results, per_page


def run():
    assert load(PROTOCOL)["development"]==sha(DEV) and load(OUT/"fit.json")["protocol"]==sha(PROTOCOL)
    assert sha(ROOT/"tools/eventnet_dual_rhythm.py")==load(PROTOCOL)["driver"]
    data = load(DEV)
    table, pages = [], []
    for p in ("dev30","dev70"):
        for r in data[p]:
            xml = ROOT / r["reference"]
            assert r["panel"]==p and sha(xml)==r["reference_sha256"]
            assert sha(xml.with_suffix(".lmx"))==r["lmx_sha256"]
            sc.R[r["id"]] = r
        for a in MODELS:
            stats, details = evaluate(p,a,data[p])
            table.extend(stats)
            pages.extend(details)
    assert len(table)==8 and len(pages)==1020
    sc.table(OUT/"scores.csv",table)
    sc.table(OUT/"pages.csv",pages)
    save(OUT/"checks.json",dict(runner=sha(Path(__file__)), protocol=sha(PROTOCOL),
                               code=sha(ROOT/"tools/acl_rescore.py"),scores=sha(OUT/"scores.csv"),
                               pages=sha(OUT/"pages.csv"),systems=sum(len(data[p]) for p in ("dev30","dev70"))))


if __name__ == "__main__":
    run()
