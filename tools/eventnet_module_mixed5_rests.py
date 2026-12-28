"""Protocol-matched Divisi module ablations under the mixed-five rest setup.

Each ablation starts from its audited source-rest checkpoint, then uses the
same 120-update, 18-source/6-target mixed adaptation and fixed OLiMPiC panel
as the main dual-branch experiment. One run per ablation, seed 77142.
"""
from collections import Counter
from pathlib import Path
import hashlib

import cv2
import numpy as np
import torch

# This workflow only needs the already materialized rest annotations. The
# support utilities import their historical alignment module, which used the
# legacy ``fitz`` module name in this environment.
import sys
try:
    import pymupdf  # noqa: F401
except ImportError:
    import fitz as pymupdf
    sys.modules["pymupdf"] = pymupdf

import eventnet_source_replay as rp
from acl_cohorts import D, OL, ROOT, load, save, sha
from eventnet_dual import DetailFeatures, DualEventNet
from eventnet_rest_fit import labeled_entries
from run_divisi_module_recheck import BUILDERS
from score_eventnet_budgets import sc, fresh
from summarize_eventnet_additions import COUNTS
from summarize_eventnet_dual import TEST, EVENT, total, metrics, numbers, rows

SEED = 77142
OUT = D / "eventnet_dual" / "module_ablation" / "mixed5_rests_protocol_final"
ARMS = ("no_mahs_sr", "no_sei_sr", "no_dpgl_sr")
BASE = D / "eventnet_dual" / "module_ablation" / "rechecked" / "short"


def build(arm):
    torch.manual_seed(SEED)
    return BUILDERS[arm]().cuda()


def parent(arm):
    return BASE / arm / OL / f"{SEED}_480" / arm / "source"


def entries_for(data):
    source_ids = list(data.man["folds"][OL]["train"]["480"])
    source_labels = load(D / "eventnet_dual" / "source_rests" / "training" / "labels.json")
    assert list(source_labels) == source_ids
    target_entries, headers, target_ids, target_add = labeled_entries(data, 5, True)
    source_add = sum(map(len, source_labels.values()))
    assert source_add == 910 and target_add == 46 and len(target_ids) == 14
    source_set = set(source_ids)
    updated = []
    for i, j, im, labels in target_entries:
        add = [r[1:] for r in source_labels.get(i, []) if r[0] == j]
        if add:
            assert i in source_set
            labels = np.concatenate((labels, np.asarray(add, dtype=labels.dtype)), axis=0)
        updated.append((i, j, im, labels))
    assert {r[0] for r in updated if r[0] in source_set} == source_set
    domains = np.array([data.rows[e[0]]["dataset"] for e in updated])
    return updated, headers, target_ids, domains, source_add + target_add


def fit(data, arm, entries, headers, target_ids, domains, extras, lock):
    dest = OUT / "models" / arm
    dest.mkdir(parents=True, exist_ok=True)
    ckpath, resultpath = dest / "selected.pt", dest / "result.json"
    if resultpath.exists():
        result = load(resultpath)
        assert result["protocol"] == lock and result["checkpoint"] == sha(ckpath)
        return result
    net = build(arm)
    parent_path = parent(arm) / "selected.pt"
    state = torch.load(parent_path, weights_only=True, map_location="cpu")
    net.load_state_dict(state["model"])
    assert float(state["threshold"]) == .25
    net.train()
    steps, batch_size, lr = 120, 24, .00035
    torch.manual_seed(SEED + 10000)
    rng = np.random.default_rng(SEED + 10000)
    groups = [np.flatnonzero(domains == d) for d in (*rp.DOMAINS, OL)]
    assert len(groups) == 4 and all(len(g) for g in groups)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=lr / 12)
    seen, stream, losses = set(), hashlib.sha256(), []
    for _ in range(steps):
        sampler = rp.BlockSampling(rng, groups)
        batch = rp.training_batch(entries, headers, sampler, n=batch_size, key_targets=True)
        assert batch[3].numel() and int((domains[sampler.picked] == OL).sum()) == 6
        seen.update(entries[i][0] for i in sampler.picked if domains[i] == OL)
        stream.update(sampler.picked.tobytes())
        loss = rp.loss_for(net, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach()))
    assert seen == set(target_ids)
    # The per-step index stream is fixed across the main model and all ablations.
    ref = rows(D / "eventnet_dual" / "joint_rests" / "training.csv", 4)
    ref_stream = next(r["stream"] for r in ref if r["arm"] == "dual")
    assert stream.hexdigest() == ref_stream, (arm, stream.hexdigest(), ref_stream)
    torch.save(dict(model=net.state_dict(), threshold=.25, step=steps), ckpath)
    result = dict(protocol=lock, arm=arm, seed=SEED, parent=sha(parent_path),
                  checkpoint=sha(ckpath), threshold=.25, updates=steps,
                  source_systems=480, target_systems=len(target_ids),
                  source_additions=910, target_additions=46, batch="18 source + 6 target",
                  stream=stream.hexdigest(), losses=losses, label_count=extras)
    save(resultpath, result)
    return result


@torch.inference_mode()
def evaluate(data, training, lock, *, require_lmx=True):
    panels = rp.members()
    scores, pages = [], []
    groups = {p: [r for r in panels if r["panel"] == p] for p in TEST}
    assert list(groups) == list(TEST)
    for panel, group in groups.items():
        tab = {r["id"]: r for r in group}
        for i, row in tab.items():
            sc.R[i] = row
            assert sha(ROOT / row["reference"]) == row["reference_sha256"]
            assert sha((ROOT / row["reference"]).with_suffix(".lmx")) == row["lmx_sha256"]
        ids = [r["id"] for r in group]
        if not all(i in data.rows for i in ids):
            for i in ids:
                data.rows.pop(i, None)
                data.cache.pop(i, None)
            rp.cache(data, group)
        data.prepare(ids)
        assert set(ids) == set(tab)
        for arm in ARMS:
            ck = OUT / "models" / arm / "selected.pt"
            predpath = OUT / "predictions" / panel / (arm + ".json")
            if not predpath.exists():
                net = build(arm)
                state = torch.load(ck, weights_only=True, map_location="cpu")
                net.load_state_dict(state["model"])
                support = sum(data.man["supports"][OL][str(SEED)][:5], [])
                bank = rp.header_memory(data, support, ids, False)
                pred = rp.with_memory(net, data, ids, bank, False)[0]
                save(predpath, {i: [e for e in es if e[0] >= .25] for i, es in pred.items()})
                del net
            pred = load(predpath)
            detail, problems = fresh(pred, .25, tab)
            if require_lmx:
                assert not problems, problems
            counts = {}
            from collections import defaultdict
            by_page = defaultdict(Counter)
            for i, c in detail.items():
                by_page[tab[i]["page"]].update(c)
            counts = {p: numbers(c, COUNTS) for p, c in by_page.items()}
            assert len(counts) == len({r["page"] for r in group})
            summary = total(counts.values(), COUNTS)
            row = dict(panel=panel, arm=arm, pages=len(group), checkpoint=sha(ck),
                       predictions=sha(predpath), **summary, **metrics(summary))
            scores.append(row)
            pages.extend(dict(panel=panel, arm=arm, page=p, **c, **metrics(c)) for p, c in counts.items())
            print(panel, arm, round(row["event_f1"], 4), flush=True)
            import csv
            for filename, rows in (("scores.csv", scores), ("pages.csv", pages)):
                with (OUT / filename).open("w", newline="", encoding="utf-8") as fp:
                    writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
                    writer.writeheader(); writer.writerows(rows)
        for i in ids:
            data.cache.pop(i, None)
    assert len(scores) == len(TEST) * len(ARMS)
    save(OUT / "complete.json", dict(protocol=lock, scores=sha(OUT / "scores.csv"),
                                      pages=sha(OUT / "pages.csv")))


def main():
    cv2.setNumThreads(1)
    data = rp.Data()
    # Keep the historical fixed manifest checks while avoiding the unrelated
    # supplement setup, whose source-code hash pins a different evaluation
    # branch and fails on the current working-tree revision.
    assert data.man["frozen"] == sha(ROOT / "outputs" / "ten_per_dataset" / "manifest.json")
    entries, headers, support, domains, extras = entries_for(data)
    protocol = dict(driver=sha(Path(__file__)), seed=SEED, arms=list(ARMS), recipe="mixed5",
                    source_checkpoint={a: sha(parent(a) / "selected.pt") for a in ARMS},
                    source_rest_labels=sha(D / "eventnet_dual" / "source_rests" / "training" / "labels.json"),
                    target_rest_labels=sha(D / "eventnet_dual" / "rest_repair" / "support5.json"),
                    manifest=sha(D / "manifest.json"), support=support, source_additions=910,
                    target_additions=46, updates=120, batch="18 source + 6 target", threshold=.25,
                    metric="Event-F1; fixed 10-page OLiMPiC main panel",
                    compared_stream="joint_rests/training.csv")
    lockpath = OUT / "protocol.json"
    if lockpath.exists():
        assert load(lockpath) == protocol
    else:
        save(lockpath, protocol)
    lock = sha(lockpath)
    OUT.mkdir(parents=True, exist_ok=True)
    trained = [fit(data, a, entries, headers, support, domains, extras, lock) for a in ARMS]
    save(OUT / "trained.json", dict(protocol=lock, models={r["arm"]: r["checkpoint"] for r in trained}))
    evaluate(data, {r["arm"]: r for r in trained}, lock)


if __name__ == "__main__":
    main()
