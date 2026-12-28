"""Run the locked endpoints once on the other OLiMPiC test systems and dev30."""
from pathlib import Path

import numpy as np
import torch

from acl_cohorts import D, OL, ROOT, load, save, sha, validate
from acl_transfer import Data, score
from eventnet_dual_control import build
from eventnet_dual_panels import ARMS, BASE, CASES, SEED, SPEC, rows
from evaluate_eventnet_dual import header_memory, with_memory, csv_out
from run_eventnet_dual import DEST, configure, stage, verify
from staff_query_data import strips


def cache(data, group):
    pending = []
    for r in group:
        validate(r)
        i = r["id"]
        assert i not in data.rows
        data.rows[i] = r
        data.cache[i] = []
        for j, (im, _) in enumerate(strips(ROOT / r["image"], True, False, True)):
            pending.append((i, j, im, np.empty((0, 10))))
    for offset in range(0, len(pending), 32):
        chunk = pending[offset:offset+32]
        memory = data.enc([entry[2] for entry in chunk]).clone()
        for entry, vector in zip(chunk, memory):
            data.cache[entry[0]].append((entry, vector))
    return [r["id"] for r in group]


def setup():
    configure()
    config = load(SPEC)
    assert not config["potential_overlap"]
    assert config["arms"] == ARMS and config["cases"] == CASES
    assert SEED == config["seed"]
    cfg = dict(panel=sha(SPEC), runner=sha(Path(__file__)), eval=sha(ROOT / "tools/evaluate_eventnet_dual.py"),
               inputs={n:sha(DEST / n / "protocol.json") for n in ("eval", "control")},
               models={key:sha(ROOT / f"tools/{key}.py") for key in
                       ("eventnet_dual", "eventnet_dual_control", "eventnet_modern",
                        "staff_query_model", "acl_transfer", "staff_query_data", "acl_ol_memory",
                        "acl_ol_header_fusion", "acl_ol_shift_consensus")},
               precision=torch.get_float32_matmul_precision(), keep="all events at the frozen threshold")
    for key in cfg["inputs"]:
        p = load(DEST / key / "protocol.json")
        assert p["evaluation"] == cfg["eval"]
        for a in p["arms"]:
            for k, steps in CASES.values():
                long = steps == 720
                assert p["checkpoints"][f"{a}/{k}/{long}"] == sha(stage(a, k, long) / "selected.pt")
    path = BASE / "eventnet/protocol.json"
    if path.exists():
        assert load(path) == cfg
    else:
        save(path, cfg)
    return config


def run():
    cfg = setup()
    all_rows = rows()
    data = Data()
    output = BASE / "eventnet"
    records = []
    for panel in ("dev30", "new42", "other"):
        group = [r for r in all_rows if r["panel"] == panel]
        items = cache(data, group)
        print("Prepared", panel, len(items), flush=True)
        for case, (k, steps) in CASES.items():
            support = (sum(data.man["supports"][OL][str(SEED)][:k], []) if k
                       else data.man["folds"][OL]["train"]["480"])
            assert not set(support) & set(items)
            if not k:
                assert all(data.rows[i]["dataset"] != OL for i in support)
            long = steps == 720
            memory = None
            anchor = load(stage("grammar", k, long) / "result.json")
            for arm in ARMS:
                folder = stage(arm, k, long)
                r = verify(folder, arm, support, steps or 1200, stage(arm, 0) if k else None)
                assert r["sample_stream"] == anchor["sample_stream"]
                threshold = r["threshold"]
                dest = output / panel / case / arm
                done = dest / "result.json"
                if not done.exists():
                    if memory is None:
                        memory = header_memory(data, support, items, long)
                    model = build(arm, SEED)
                    ck = torch.load(folder / "selected.pt", weights_only=True, map_location="cpu")
                    assert ck["threshold"] == threshold
                    model.load_state_dict(ck["model"])
                    paths = [dest / f"{s}.json" for s in cfg[case]]

                    def write(path, pred):
                        assert set(pred) == set(items)
                        save(path, {i:[e for e in p if e[0] >= threshold] for i, p in pred.items()})

                    if not paths[0].exists():
                        write(paths[0], data.predict(model, items))
                    if not all(path.exists() for path in paths[1:]):
                        views = with_memory(model, data, items, memory, len(paths) == 3)
                        for path, pred in zip(paths[1:], views):
                            write(path, pred)
                    save(done, dict(checkpoint=r["checkpoint"], protocol=sha(output / "protocol.json"),
                                    hashes={p.stem:sha(p) for p in paths}))
                meta = load(done)
                assert meta["checkpoint"] == r["checkpoint"]
                assert meta["protocol"] == sha(output / "protocol.json")
                assert list(meta["hashes"]) == cfg[case]
                for setting, digest in meta["hashes"].items():
                    path = dest / f"{setting}.json"
                    assert digest == sha(path)
                    pred = load(path)
                    assert set(pred) == set(items)
                    total, pages = score(data.rows, pred, data.gold, threshold)
                    assert len(pages) == cfg["sizes"][panel][1]
                    if panel == "dev30":
                        assert total["reference"] == 7160
                    records.append(dict(panel=panel, arm=arm, case=case, setting=setting,
                                        threshold=threshold, empty=sum(not p for p in pred.values()),
                                        path=path.relative_to(ROOT).as_posix(), sha256=digest, **total))
                    print(panel, case, arm, setting, round(total["event_f1"], 3), flush=True)
                csv_out(output / "scores.csv", records)
        for i in items:
            data.cache.pop(i)
    assert len(records) == 3 * len(ARMS) * sum(len(cfg[case]) for case in CASES)
    print("Verified", len(records), "new scores.", flush=True)


if __name__ == "__main__":
    run()
