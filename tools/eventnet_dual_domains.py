"""Fixed cross-domain raw EventNet check. Reuse every completed source baseline.

Use .venv/Scripts/python.exe for the original ACL folds. OLiMPiC's matched
source results are imported from the preceding experiment, never rerun.
"""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import platform

import cv2
import torch

import acl_transfer as tr
from acl_cohorts import ROOT, O, D, OL, GS, MU, DE, DO, KO, SEEDS, sha, load, save, validate
from eventnet_dual_control import build
from eventnet_dual_panels import ARMS
from evaluate_eventnet_dual import csv_out
from run_eventnet_dual import DEST, FILES, stage


OUT = DEST / "domains"
PRIOR = D / "runs"
CONFIG = OUT / "protocol.json"
FOLDS = (GS, DO, KO, MU)


def prior(domain, seed):
    return tr.path(PRIOR, (seed, 480, domain, "grammar", "source"))


def source(domain, arm, seed):
    if domain == OL:
        return stage(arm, 0)
    if arm == "grammar":
        return prior(domain, seed)
    return tr.path(OUT, (seed, 480, domain, arm, "source"))


def check_inputs(m):
    frozen = O / "ten_per_dataset/manifest.json"
    assert sha(frozen) == m["frozen"]
    canonical = load(frozen)["pages"]
    for page in canonical:
        for item in page["items"]:
            validate(item)
    for d, ids in m["tests"].items():
        rows = [m["rows"][i] for i in ids]
        assert len(set(r["page"] for r in rows)) == 10
        for row in rows:
            validate(row)
        if d in (OL, GS, MU, DE):
            key = lambda pg, r: (pg, r["image_sha256"], r["reference_sha256"])
            assert Counter(key(row["page"], row) for row in rows) == Counter(
                key(p["page"], i) for p in canonical if p["dataset"] == d for i in p["items"])
        else:
            assert d in (DO, KO)
            file = "doremi_expanded" if d == DO else "zero_shot_new_pages"
            originals = [r for r in load(O / file / "manifest.json")
                         if r.get("fixed_id") or r.get("dataset") == KO]
            assert len(originals) == 10
            for r in originals:
                validate(r)
            assert {r["reference_sha256"] for r in originals} == {r["reference_sha256"] for r in rows}
            if d == DO:
                assert {r["image_sha256"] for r in rows} == {r["image_sha256"] for r in originals}
            else:
                from cohort import spans
                import hashlib
                digest = lambda a: hashlib.sha256(a.tobytes()).hexdigest()
                for r in originals:
                    im = cv2.imread(str(ROOT / r["image"]), 0)
                    cuts = Counter(digest(im[y:z]) for y, z in spans(im))
                    assert cuts == Counter(digest(cv2.imread(str(ROOT / row["image"]), 0))
                                           for row in rows if row["reference_sha256"] == r["reference_sha256"])


def freeze(m):
    original = load(PRIOR / "protocol.json")
    assert original["manifest"] == sha(D / "manifest.json")
    assert (original["device"], original["python"], original["torch"]) == (
        torch.cuda.get_device_name(), platform.python_version(), str(torch.__version__))
    assert cv2.__version__ == "4.13.0"
    for name, digest in original["code"].items():
        if Path(name).name != "acl_transfer.py":
            assert sha(ROOT / name) == digest
    hub = Path.home() / ".cache/huggingface/hub/models--facebook--dinov2-small/snapshots"
    assert sha(next(hub.iterdir()) / "model.safetensors") == original["encoder"]
    selected = {}
    for d in FOLDS:
        fold = m["folds"][d]
        ids = fold["train"]["480"] + fold["val"]
        assert all(m["rows"][i]["dataset"] not in fold["targets"] for i in ids)
        assert not {m["rows"][i]["pixels"] for i in ids} & {
            m["rows"][j]["pixels"] for t in fold["targets"] for j in m["tests"][t]}
        options = []
        for seed in SEEDS:  # Read historical validation logs only.
            root = prior(d, seed)
            r = load(root / "result.json")
            assert r["protocol_sha256"] == sha(PRIOR / "protocol.json")
            assert r["checkpoint"] == sha(root / "selected.pt")
            assert r["validation"] == fold["val"] and r["train"] == fold["train"]["480"]
            assert r["seed"] == seed and r["selected"] == r["curve"][-1]["step"] == 1200
            options.append((r["curve"][-1]["val_event_f1"], -seed))
        val, neg_seed = max(options)
        selected[d] = dict(seed=-neg_seed, source_validation=val,
                           reference=sha(prior(d, -neg_seed) / "result.json"))
    keys = (*FILES, "eventnet_dual_control", "eventnet_dual_domains", "eventnet_dual_panels")
    cfg = dict(manifest=sha(D / "manifest.json"), fixed=m["frozen"], original=sha(PRIOR / "protocol.json"),
               original_driver=next(v for p, v in original["code"].items() if p.endswith("acl_transfer.py")),
               code={name: sha(ROOT / "tools" / (name + ".py")) for name in keys},
               selected=selected, arms=ARMS, setting="raw", source_size=480, steps=1200, batch=24,
               policy="one paired run per target, using best historical final source validation CNN seed",
               metric="Event-F1, final source validation threshold", precision=torch.get_float32_matmul_precision(),
               opencv=cv2.__version__, python=platform.python_version(), torch=str(torch.__version__),
               encoder=original["encoder"], imported_ol=sha(DEST / "training.csv"))
    if CONFIG.exists():
        assert load(CONFIG) == cfg, "Cross-domain protocol changed"
    else:
        save(CONFIG, cfg)
    return selected


def verify(data, d, arm, seed):
    root = source(d, arm, seed)
    r = load(root / "result.json")
    fold = data.man["folds"][d]
    assert r["protocol_sha256"] == sha(root.parents[3] / "protocol.json")
    assert r["arm"] == arm and r["seed"] == seed
    assert r["checkpoint"] == sha(root / "selected.pt")
    assert r["targets"] == fold["targets"] and r["validation"] == fold["val"]
    assert r["train"] == fold["train"]["480"] and r["seen_inputs"] == 480
    assert r["batch"] == 24 and r["selected"] == r["updates"] == 1200
    ref = load(source(d, "grammar", seed) / "result.json")
    for field in ("sample_stream", "staves", "locations", "lr"):
        assert r[field] == ref[field], (d, arm, field)
    pred = load(root / "selected_validation.json")
    assert set(pred) == set(fold["val"])
    val, t = max((tr.score(data.rows, pred, data.gold, c)[0]["event_f1"], c) for c in tr.CUTS)
    assert (val, t) == (r["curve"][-1]["val_event_f1"], r["threshold"])
    scores, pages = [], []
    for target in fold["targets"]:
        path = root / (target + "_predictions.json")
        pred = load(path)
        assert set(pred) == set(data.man["tests"][target])
        total, pg = tr.score(data.rows, pred, data.gold, t)
        empty = sum(not any(e[0] >= t for e in values) for values in pred.values())
        assert r["results"][target] == dict(total=total, pages=pg, inputs=len(pred), empty=empty)
        assert len(pg) == 10 and total["reference"] == tr.TOTAL[target]
        head = dict(dataset=target, arm=arm, seed=seed, threshold=t, source_validation=val)
        scores.append(dict(**head, units=10, inputs=len(pred), empty=empty, **total, parameters=r["parameters"],
                           checkpoint=r["checkpoint"], sample_stream=r["sample_stream"], predictions=sha(path)))
        pages.extend(dict(**head, page=p, **v) for p, v in pg.items())
        print(target, arm, "fixed", len(pg), "Event-F1", round(total["event_f1"], 3), flush=True)
    return scores, pages


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    m = load(D / "manifest.json")
    check_inputs(m)
    selected = freeze(m)
    print("Selected historical source controls", selected, flush=True)
    data = tr.Data()
    scores, pages = [], []
    with patch.object(tr, "build", build):
        for d in (OL, *FOLDS):
            seed = selected[d]["seed"] if d != OL else 77142
            fold = m["folds"][d]
            for arm in ARMS:
                root = source(d, arm, seed)
                if d != OL and arm != "grammar":
                    tr.train(data, root, arm, seed, fold["train"]["480"], fold["val"], fold["targets"], 1200)
                s, p = verify(data, d, arm, seed)
                scores.extend(s)
                pages.extend(p)
                csv_out(OUT / "scores.csv", scores)
                csv_out(OUT / "pages.csv", pages)
    assert len(scores) == 24 and len(pages) == 240
    save(OUT / "complete.json", dict(protocol=sha(CONFIG), scores=sha(OUT / "scores.csv"),
                                     pages=sha(OUT / "pages.csv")))
    print("Verified 6 datasets x 4 architectures x 10 units", flush=True)


if __name__ == "__main__":
    main()
