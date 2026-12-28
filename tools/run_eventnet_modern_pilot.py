"""Run a matched OLiMPiC EventNet modern-stem pilot."""
from pathlib import Path
import argparse
import platform
import torch
from unittest.mock import patch
import acl_transfer
from acl_cohorts import D, OL, SHOTS, load, save, sha
from eventnet_modern import replace_visual_stem
from acl_transfer import Data, train
from eventnet_window import WindowBlock

BASE = D / "eventnet_modern_pilot_v2"
CONTROL = D / "eventnet_pilot_control"
HYBRID = D / "eventnet_pilot_hybrid"
original_build = acl_transfer.build


def build(arm, seed):
    if arm not in {"grammar_modern", "hybrid"}:
        return original_build(arm, seed)
    net = replace_visual_stem(original_build("grammar", seed))
    if arm == "grammar_modern":
        return net.cuda()
    net.visual = torch.nn.Sequential(net.visual, WindowBlock(), WindowBlock(4)).cuda()
    return net


def run(arm, base):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")

    seed = 77142
    root = base / OL / f"{seed}_480" / arm
    source = root / "source"
    path = base / "protocol.json"
    stages = [source] + [root / f"shot{k}" for k in SHOTS]
    if all((folder / "result.json").exists() for folder in stages):
        for folder in stages:
            result = load(folder / "result.json")
            assert result["protocol_sha256"] == sha(path)
            assert result["checkpoint"] == sha(folder / "selected.pt")
            assert result["arm"] == arm and result["seed"] == seed
        print("Verified existing run:", root)
        return
    data = Data()
    fold = data.man["folds"][OL]
    protocol = {
        "arm": arm,
        "dataset": OL,
        "seeds": [seed],
        "source_size": 480,
        "shots": SHOTS,
        "steps": 1200,
        "extra": 120,
        "batch": 24,
        "model": sha(Path(__file__).with_name("eventnet_modern.py")),
        "transfer": sha(Path(__file__).with_name("acl_transfer.py")),
        "staff_model": sha(Path(__file__).with_name("staff_query_model.py")),
        "manifest": sha(D / "manifest.json"),
    }
    protocol.update(window=sha(Path(__file__).with_name("eventnet_window.py")),
                    runner=sha(Path(__file__)), precision=torch.get_float32_matmul_precision(), python=platform.python_version(),
                        torch=str(torch.__version__), device=torch.cuda.get_device_name())
    base.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert load(path) == protocol, "Changed configuration: use a fresh output directory"
    else:
        save(path, protocol)
    train(
        data, source, arm, seed, fold["train"]["480"],
        fold["val"], fold["targets"], 1200
    )
    for shot in SHOTS:
        folder = root / f"shot{shot}"
        ids = sum(data.man["supports"][OL][str(seed)][:shot], [])
        train(
            data, folder, arm, seed, ids, [], fold["targets"],
            120, parent=source, mode=f"shot{shot}"
        )
    print("MODERN_PILOT_COMPLETE", base, flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--control", action="store_true")
    group.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    with patch.object(acl_transfer, "build", build):
        if args.hybrid:
            run("hybrid", HYBRID)
        elif args.control:
            run("grammar", CONTROL)
        else:
            run("grammar_modern", BASE)
