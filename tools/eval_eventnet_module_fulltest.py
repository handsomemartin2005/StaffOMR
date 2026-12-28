"""Evaluate protocol-matched module ablations on all frozen OLiMPiC test panels."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

import torch

from acl_cohorts import D, ROOT, OL, load, save, sha
from eventnet_dual import DualEventNet
from eventnet_replay_controls import rp
from run_divisi_module_recheck import BUILDERS
from score_eventnet_budgets import fresh, sc
from summarize_eventnet_additions import COUNTS
from summarize_eventnet_dual import TEST, numbers, total, metrics

OUT = D / "eventnet_dual" / "module_ablation" / "mixed5_rests_protocol_final"
ARMS = ("full", "no_mahs_sr", "no_sei_sr", "no_dpgl_sr", "no_hvsm_retrieval")
SEED = 77142


def net_for(arm):
    torch.manual_seed(SEED)
    return DualEventNet().cuda() if arm in ("full", "no_hvsm_retrieval") else BUILDERS[arm]().cuda()


def checkpoint(arm):
    if arm in ("full", "no_hvsm_retrieval"):
        return D / "eventnet_dual" / "joint_rests" / "models" / "mixed5" / "dual" / "selected.pt"
    return OUT / "models" / arm / "selected.pt"


@torch.inference_mode()
def main():
    data = rp.Data()
    panels = rp.members()
    records, page_rows = [], []
    for panel in TEST:
        group = [r for r in panels if r["panel"] == panel]
        tab = {r["id"]: r for r in group}
        ids = list(tab)
        if all(i in data.rows for i in ids):
            data.prepare(ids)
        else:
            assert all(i not in data.rows for i in ids)
            rp.cache(data, group)
        for i, r in tab.items():
            ref = ROOT / r["reference"]
            assert sha(ref) == r["reference_sha256"]
            assert sha(ref.with_suffix(".lmx")) == r["lmx_sha256"]
            sc.R[i] = r
        support = sum(data.man["supports"][OL][str(SEED)][:5], [])
        memory = rp.header_memory(data, support, ids, False)
        for arm in ARMS:
            ck = checkpoint(arm)
            model = net_for(arm)
            state = torch.load(ck, weights_only=True, map_location="cpu")
            model.load_state_dict(state["model"])
            active_memory = memory
            if arm == "no_hvsm_retrieval":
                active_memory = {key: (value[0] * 0, value[1] * 0)
                                 for key, value in memory.items()}
            single, multi = rp.with_memory(model, data, ids, active_memory, True)
            for setting, prediction in (("vsm", single), ("vsm4", multi)):
                detail, problems = fresh(prediction, .25, tab)
                assert not problems, (panel, arm, setting, problems)
                grouped = defaultdict(Counter)
                for i, counts in detail.items():
                    grouped[tab[i]["page"]].update(counts)
                per_page = {p: numbers(c, COUNTS) for p, c in grouped.items()}
                agg = total(per_page.values(), COUNTS)
                row = dict(panel=panel, arm=arm, setting=setting,
                           pages=len(per_page), checkpoint=sha(ck), **agg, **metrics(agg))
                records.append(row)
                page_rows.extend(dict(panel=panel, arm=arm, setting=setting,
                                      page=p, **c, **metrics(c)) for p, c in per_page.items())
                print(panel, arm, setting, f'{row["event_f1"]:.4f}', flush=True)
            del model
        for i in ids:
            data.cache.pop(i, None)
    assert len(records) == len(TEST) * len(ARMS) * 2
    for name, values in (("full_test_scores.csv", records), ("full_test_pages.csv", page_rows)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    protocol = dict(training=sha(OUT / "protocol.json"), panels=list(TEST), arms=list(ARMS),
                    settings=["vsm", "vsm4"], threshold=.25, seed=SEED,
                    checkpoints={a: sha(checkpoint(a)) for a in ARMS},
                    score_driver=sha(ROOT / "tools" / "score_eventnet_budgets.py"),
                    evaluator=sha(Path(__file__)), pages=sum(r["pages"] for r in records
                                                              if r["arm"] == "full" and r["setting"] == "vsm"))
    save(OUT / "full_test_protocol.json", protocol)
    save(OUT / "full_test_complete.json", dict(protocol=sha(OUT / "full_test_protocol.json"),
                                                scores=sha(OUT / "full_test_scores.csv"),
                                                pages=sha(OUT / "full_test_pages.csv"), complete=True))


if __name__ == "__main__":
    main()
