"""Compare one and four views with retrieval enabled in both settings.

For the HVSM removal experiment see eval_divisi_independent_reads.py
and eval_eventnet_module_fulltest.py.
"""
from collections import Counter, defaultdict
import csv

import torch

from acl_cohorts import D, ROOT, OL, load, sha
from eventnet_dual import DualEventNet
from eventnet_replay_controls import rp
from run_divisi_module_recheck import BUILDERS
from score_eventnet_budgets import fresh
from summarize_eventnet_additions import COUNTS
from summarize_eventnet_dual import numbers, total, metrics

OUT = D / "eventnet_dual" / "module_ablation" / "mixed5_rests_protocol_final"
ARMS = ("full", "no_mahs_sr", "no_sei_sr", "no_dpgl_sr")
SEED = 77142


def net_for(arm):
    torch.manual_seed(SEED)
    if arm == "full":
        return DualEventNet().cuda()
    return BUILDERS[arm]().cuda()


def main():
    data = rp.Data()
    group = [r for r in rp.members() if r["panel"] == "main"]
    tab = {r["id"]: r for r in group}
    ids = list(tab)
    data.prepare(ids)
    support = sum(data.man["supports"][OL][str(SEED)][:5], [])
    memory = rp.header_memory(data, support, ids, False)
    rows = []
    pages = []
    for arm in ARMS:
        if arm == "full":
            checkpoint = D / "eventnet_dual" / "joint_rests" / "models" / "mixed5" / "dual" / "selected.pt"
        else:
            checkpoint = OUT / "models" / arm / "selected.pt"
        model = net_for(arm)
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        assert float(state["threshold"]) == .25
        _, views = rp.with_memory(model, data, ids, memory, True)
        details, problems = fresh(views, .25, tab)
        assert not problems, problems
        grouped = defaultdict(Counter)
        for i, counts in details.items():
            grouped[tab[i]["page"]].update(counts)
        page_counts = {p: numbers(c, COUNTS) for p, c in grouped.items()}
        assert len(page_counts) == 10
        aggregate = total(page_counts.values(), COUNTS)
        row = dict(panel="main", arm=arm, setting="vsm4", pages=10,
                   checkpoint=sha(checkpoint), **aggregate, **metrics(aggregate))
        rows.append(row)
        pages.extend(dict(panel="main", arm=arm, setting="vsm4", page=p,
                          **c, **metrics(c)) for p, c in page_counts.items())
        print(arm, "vsm4", f'{row["event_f1"]:.4f}', flush=True)
        del model
    for name, values in (("hvsm_scores.csv", rows), ("hvsm_pages.csv", pages)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    print("HVSM baseline is the full model's four-view read")


if __name__ == "__main__":
    main()
