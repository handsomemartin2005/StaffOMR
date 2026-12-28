"""Recompute and publish the fixed ten-page main-panel module scores."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

from acl_cohorts import D, ROOT, OL, load, save, sha
from eventnet_replay_controls import rp
from score_eventnet_budgets import fresh
from summarize_eventnet_additions import COUNTS
from summarize_eventnet_dual import numbers, total, metrics, rows

OUT = D / "eventnet_dual" / "module_ablation" / "mixed5_rests_protocol_final"
ARMS = ("no_mahs_sr", "no_sei_sr", "no_dpgl_sr")


def main():
    data = rp.Data()
    group = [r for r in rp.members() if r["panel"] == "main"]
    tab = {r["id"]: r for r in group}
    assert len(group) == 34 and len({r["page"] for r in group}) == 10
    prior = {r["arm"]: r for r in rows(OUT / "scores.csv", 3)}
    out = []
    pages = []
    for arm in ARMS:
        checkpoint = OUT / "models" / arm / "selected.pt"
        result = load(checkpoint.parent / "result.json")
        predpath = OUT / "predictions" / "main" / (arm + ".json")
        assert result["checkpoint"] == sha(checkpoint)
        assert predpath.exists()
        for i, r in tab.items():
            assert sha(ROOT / r["reference"]) == r["reference_sha256"]
            assert sha((ROOT / r["reference"]).with_suffix(".lmx")) == r["lmx_sha256"]
        pred = load(predpath)
        assert set(pred) == set(tab)
        details, problems = fresh(pred, .25, tab)
        assert not problems, problems
        grouped = defaultdict(Counter)
        for i, counts in details.items():
            grouped[tab[i]["page"]].update(counts)
        page_counts = {p: numbers(c, COUNTS) for p, c in grouped.items()}
        assert len(page_counts) == 10
        aggregate = total(page_counts.values(), COUNTS)
        m = metrics(aggregate)
        assert abs(m["event_f1"] - float(prior[arm]["event_f1"])) < 1e-10
        out.append(dict(dataset=OL, panel="main", arm=arm, pages=10, inputs=34,
                        checkpoint=sha(checkpoint), predictions=sha(predpath),
                        reference=aggregate["reference"], predicted=aggregate["predicted"],
                        matches=aggregate["matches"], **m))
        pages.extend(dict(dataset=OL, arm=arm, page=p, **c, **metrics(c))
                      for p, c in page_counts.items())
    for name, values in (("main_scores.csv", out), ("main_pages.csv", pages)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    audit = dict(protocol=sha(OUT / "protocol.json"), runner=sha(ROOT / "tools" / "eventnet_module_mixed5_rests.py"),
                 scorer=sha(ROOT / "tools" / "score_eventnet_budgets.py"),
                 scores=sha(OUT / "main_scores.csv"), pages=sha(OUT / "main_pages.csv"),
                 support_pages=5, source_systems=480, target_systems=14,
                 fixed_page_units=10, input_systems=34, threshold=.25, complete=True)
    save(OUT / "main_audit.json", audit)
    print("Verified fixed 10-page module ablations")
    for r in out:
        print(r["arm"], f'{r["event_f1"]:.4f}', f'{r["pitch_f1"]:.4f}', f'{r["duration_f1"]:.4f}')


if __name__ == "__main__":
    main()
