"""Single-run OLiMPiC transfer. Reuse the audited source and short baselines."""
import argparse
import platform
from pathlib import Path
from unittest.mock import patch

import torch

import acl_transfer as transfer
from acl_cohorts import D, O, OL, ROOT, SHOTS, load, save, sha
from eventnet_dual import DualEventNet
from run_eventnet_modern_pilot import BASE, CONTROL, build as baseline


DEST = D / "eventnet_dual"
SEED = 77142
REF = D / "eventnet_comparison"
SOURCES = {"grammar": CONTROL, "grammar_modern": BASE}
FILES = ("acl_transfer", "acl_cohorts", "staff_query_model", "staff_query_data",
         "staff_query_hand", "eventnet_modern", "eventnet_dual",
         "run_eventnet_modern_pilot", "run_eventnet_dual")


def build(arm, seed=SEED):
    if arm == "dual":
        torch.manual_seed(seed)
        return DualEventNet().cuda()
    return baseline(arm, seed)


def root(arm, long=False):
    base = (DEST / "long" / arm if long else
            SOURCES.get(arm, DEST / "short" / arm))
    return base / OL / f"{SEED}_480" / arm


def stage(arm, pages, long=False):
    return root(arm, long) / (f"shot{pages}" if pages else "source")


def verify(folder, arm, ids, steps, parent=None):
    r = load(folder / "result.json")
    assert r["arm"] == arm and r["seed"] == SEED and r["mode"] == folder.name
    assert r["train"] == ids and r["seen_inputs"] == len(ids)
    assert r["selected"] == r["updates"] == steps and r["batch"] == 24
    assert r["protocol_sha256"] == sha(folder.parents[3] / "protocol.json")
    assert r["checkpoint"] == sha(folder / "selected.pt")
    if parent:
        assert r["parent_sha256"] == sha(parent / "selected.pt")
        assert r["threshold"] == load(parent / "result.json")["threshold"]
        assert r["validation"] == []
    return r


def configure():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    previous = load(REF / "selection.json")
    assert previous["frozen"] == sha(O / "ten_per_dataset/manifest.json")
    assert previous["manifest"] == sha(D / "manifest.json")
    assert previous["extra"] == sha(D / "replication/manifest.json")
    for arm, base in SOURCES.items():
        assert previous["selected"][arm]["seed"] == SEED
        assert previous["protocols"][arm] == sha(base / "protocol.json")
    return previous


def lock(arm, long, files=FILES):
    folder = root(arm, long).parents[2]
    prior = load(D / "runs/protocol.json")
    paths = [ROOT / "tools" / f"{key}.py" for key in files]
    for p, expected in prior["code"].items():
        if Path(p).name != "acl_transfer.py":
            assert sha(ROOT / p) == expected, p
    hub = Path.home() / ".cache/huggingface/hub/models--facebook--dinov2-small/snapshots"
    assert sha(next(hub.iterdir()) / "model.safetensors") == prior["encoder"]
    protocol = dict(arm=arm, seed=SEED, dataset=OL, source_size=480, source_steps=1200,
                    extra=720 if long else 120, shots=[50] if long else SHOTS, batch=24,
                    source=sha(stage(arm, 0) / "selected.pt") if long else None,
                    selection=sha(REF / "selection.json"), manifest=sha(D / "manifest.json"),
                    encoder=prior["encoder"], historical=sha(D / "runs/protocol.json"),
                    code={p.name: sha(p) for p in paths},
                    precision=torch.get_float32_matmul_precision(), torch=str(torch.__version__),
                    python=platform.python_version(), device=torch.cuda.get_device_name(),
                    metric="Event-F1", threshold="final source validation", cuts=transfer.CUTS)
    config = folder / "protocol.json"
    if config.exists():
        assert load(config) == protocol, f"Protocol drift in {folder}"
    else:
        save(config, protocol)
    for p in paths:
        dest = folder / "snapshot" / p.name
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(p.read_bytes())
        assert sha(dest) == protocol["code"][p.name]


def train(arm, long=False, builder=build, files=FILES):
    configure()
    if not long and arm in SOURCES:
        raise ValueError("Short reference runs already exist")
    lock(arm, long, files)
    data = transfer.Data()
    fold = data.man["folds"][OL]
    source = stage(arm, 0)
    excluded = {data.rows[i]["work"] for i in data.man["tests"][OL]}
    excluded.update(r["work"] for r in load(D / "replication/manifest.json")["rows"])
    train_ids = fold["train"]["480"]
    assert all(data.rows[i]["dataset"] != OL for i in train_ids + fold["val"])
    with patch.object(transfer, "build", builder):
        if not long:
            transfer.train(data, source, arm, SEED, train_ids, fold["val"], [OL], 1200)
        src = verify(source, arm, train_ids, 1200)
        assert src["validation"] == fold["val"]
        assert src["sample_stream"] == load(stage("grammar", 0) / "result.json")["sample_stream"]
        for k in [50] if long else SHOTS:
            ids = sum(data.man["supports"][OL][str(SEED)][:k], [])
            works = {data.rows[i]["work"] for i in ids}
            assert len(works) == k and not works & excluded
            dest = stage(arm, k, long)
            steps = 720 if long else 120
            transfer.train(data, dest, arm, SEED, ids, [], [OL], steps,
                           parent=source, mode=f"shot{k}")
            row = verify(dest, arm, ids, steps, source)
            ref = load(stage("grammar", k, long) / "result.json")
            assert all(row[key] == ref[key] for key in
                       ["train", "sample_stream", "lr", "batch", "updates", "staves", "locations"])
    print("Verified", arm, "long" if long else "short", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--long", action="store_true", help="50 pages, 720 updates, fresh from source")
    parser.add_argument("arms", nargs="*", default=["dual"])
    args = parser.parse_args()
    arms = list(dict.fromkeys((["grammar"] if args.long else []) + args.arms))
    for name in arms:
        if name not in (*SOURCES, "dual"):
            parser.error(f"Unknown model {name}")
        train(name, args.long)
