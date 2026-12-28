"""Optional image-preparation diagnostic, independent of the frozen benchmark.

Compare cached staff strips from the main panel with a fresh crop produced by
the OpenCV build used for the extension panels. Evaluate only systems whose
pixels differ. Neither the original inputs nor the benchmark scores change.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from acl_cohorts import ROOT, D, OL, sha, load, save
from eventnet_dual_panels import ARMS, BASE, CASES, SEED, SPEC, rows
from staff_query_data import strips


OUT = BASE / "crop_check"


def inspect():
    main = load(D / "manifest.json")
    details = {}
    for r in rows():
        if r["panel"] != "main":
            continue
        i = r["id"]
        cache = main["rows"][i]
        path = ROOT / cache["cache"]
        assert sha(path) == cache["cache_sha256"]
        assert r["image_sha256"] == sha(ROOT / r["image"]) == cache["image_sha256"]
        current = strips(ROOT / r["image"], True, False, True)
        with np.load(path) as z:
            assert len(current) == sum(k.startswith("im") for k in z.files)
            delta = []
            for j, (a, _) in enumerate(current):
                b = z[f"im{j}"]
                assert not len(z[f"labels{j}"]) and a.shape == b.shape
                diff = np.abs(a.astype(np.int16) - b)
                delta.append(dict(pixels=a.size, changed=int(np.count_nonzero(diff)),
                                  absolute=int(diff.sum()), max_change=int(diff.max())))
            details[i] = delta
    assert set(details) == set(main["tests"][OL])
    flat = sum(details.values(), [])
    mismatch = [i for i, group in details.items() if any(r["changed"] for r in group)]
    summary = dict(opencv=cv2.__version__, systems=len(details), staves=len(flat),
                   total=sum(r["pixels"] for r in flat), changed=sum(r["changed"] for r in flat),
                   worst=max(r["max_change"] for r in flat), affected=len(mismatch))
    print(summary, flush=True)
    path = OUT / f"cv_{cv2.__version__}.json"
    info = dict(summary=summary, mismatch=mismatch, details=details)
    if path.exists():
        assert load(path) == info
    else:
        save(path, info)
    return mismatch, path


def infer():
    import torch
    from acl_transfer import Data
    from evaluate_eventnet_dual import header_memory, with_memory
    from eventnet_dual_control import build
    from eventnet_dual_supplement import cache, setup
    from run_eventnet_dual import stage, verify
    spec = setup()
    mismatch, filename = inspect()
    assert mismatch and len(mismatch) < 34
    protocol = dict(runner=sha(Path(__file__)), manifest=sha(SPEC), pixels=sha(filename),
                    inputs=sha(BASE / "eventnet/protocol.json"), changed=mismatch)
    path = OUT / "protocol.json"
    if path.exists():
        assert load(path) == protocol
    else:
        save(path, protocol)
    data = Data()
    group = [r for r in rows() if r["id"] in mismatch]
    assert all(r["panel"] == "main" for r in group)
    for r in group:
        assert data.rows[r["id"]]["test"]
        data.rows.pop(r["id"])
    ids = cache(data, group)
    assert ids == mismatch
    for case, (k, steps) in CASES.items():
        support = (sum(data.man["supports"][OL][str(SEED)][:k], []) if k
                   else data.man["folds"][OL]["train"]["480"])
        long = steps == 720
        memory = None
        for arm in ARMS:
            folder = stage(arm, k, long)
            r = verify(folder, arm, support, steps or 1200, stage(arm, 0) if k else None)
            dest = OUT / case / arm
            paths = [dest / f"{s}.json" for s in spec[case]]
            done = dest / "result.json"
            if not done.exists():
                if memory is None:
                    memory = header_memory(data, support, ids, long)
                net = build(arm, SEED)
                ck = torch.load(folder / "selected.pt", map_location="cpu", weights_only=True)
                net.load_state_dict(ck["model"])
                assert ck["threshold"] == r["threshold"] == .25

                def store(p, pred):
                    assert set(pred) == set(ids)
                    save(p, {i:[e for e in v if e[0] >= r["threshold"]] for i, v in pred.items()})

                if not paths[0].exists():
                    store(paths[0], data.predict(net, ids))
                if not all(p.exists() for p in paths[1:]):
                    for p, pred in zip(paths[1:], with_memory(net, data, ids, memory, len(paths) == 3)):
                        store(p, pred)
                save(done, dict(protocol=sha(path), checkpoint=r["checkpoint"],
                                hashes={p.stem:sha(p) for p in paths}))
            assert load(done) == dict(protocol=sha(path), checkpoint=r["checkpoint"],
                                      hashes={p.stem:sha(p) for p in paths})
            print("Fresh crop", case, arm, len(ids), "changed systems", flush=True)


def compare():
    from score_eventnet_dual import AUDIT, TEST, NAMES, csv_rows, metadata, sc, totals
    spec, groups = metadata()
    header = load(OUT / "protocol.json")
    assert header["runner"] == sha(Path(__file__)) and header["manifest"] == sha(SPEC)
    core = {(r["case"], r["arm"], r["setting"], r["panel"]):r
            for r in csv_rows(AUDIT / "scores.csv")}
    results, errors = [], []
    for case in CASES:
        for arm in ARMS:
            d = OUT / case / arm
            done = load(d / "result.json")
            assert done["protocol"] == sha(OUT / "protocol.json")
            for setting in spec[case]:
                file = d / f"{setting}.json"
                assert done["hashes"][setting] == sha(file)
                pred = load(file)
                assert set(pred) == set(header["changed"])
                raw = sc.rescore(pred, OL, threshold=.25, dev=True)
                updated = {}
                for i, s in raw["pages"].items():
                    try:
                        seq = sc.seq_from_events(pred[i])
                    except (ImportError, ModuleNotFoundError):
                        raise
                    except Exception as exc:
                        errors.append([case, arm, setting, i, repr(exc)])
                        s["conversion_failed"] = 1
                        seq = []
                    gold = sc.truth_seq(i)
                    s["edit"] = sc.distance(seq, gold)
                    s["tokens"] = len(gold)
                    updated[i] = {k:s[k] for k in NAMES}
                all_units = {}
                for panel in TEST:
                    ref = load(AUDIT / panel / case / arm / f"{setting}.json")
                    assert groups[panel].keys() == ref["systems"].keys()
                    all_units.update(ref["systems"])
                    if panel == "main":
                        assert set(updated) <= set(all_units)
                        all_units.update(updated)
                        main = totals(list(all_units.values()))
                test = totals(list(all_units.values()))
                for name, v in [("main", main), ("test", test)]:
                    old = core[case, arm, setting, name]
                    assert all(int(old[k]) == v[k] for k in ["reference", "tokens", "inputs"])
                    results.append(dict(panel=name, case=case, arm=arm, setting=setting,
                                        original_event_f1=float(old["event_f1"]),
                                        delta_event=v["event_f1"] - float(old["event_f1"]),
                                        original_ser=float(old["ser"]),
                                        delta_ser=v["ser"] - float(old["ser"]), **v))
    assert len(results) == 64
    sc.table(OUT / "sensitivity.csv", results)
    save(OUT / "failures.json", errors)
    for panel in ("main", "test"):
        print(panel, "maximum absolute F1 change",
              max(abs(r["delta_event"]) for r in results if r["panel"] == panel))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["inspect", "infer", "compare"])
    args = parser.parse_args()
    {"inspect":inspect, "infer":infer, "compare":compare}[args.action]()
