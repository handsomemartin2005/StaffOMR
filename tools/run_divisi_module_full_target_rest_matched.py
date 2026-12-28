"""Diagnostic only. Fit the target-only control, outside the mixed main protocol."""
import cv2
import torch

import acl_transfer as transfer
import run_eventnet_dual as runner
from acl_cohorts import D, OL, load, save, sha
from eventnet_dual import DualEventNet
from eventnet_source_rest_fit import augment, setup
from run_divisi_module_baseline import build as build_baseline

SEED = 77142
BASE = D / "eventnet_dual" / "module_ablation" / "rechecked"
DEST = D / "eventnet_dual" / "module_ablation" / "rechecked_target_rest_matched"
TARGET_REST = D / "eventnet_dual" / "rest_repair" / "support5.json"


def main() -> None:
    cv2.setNumThreads(1)
    runner.configure()
    data = transfer.Data()
    source_ids, _, _, _, _ = setup(data)
    assert len(source_ids) == 480
    target_ids = sum(data.man["supports"][OL][str(SEED)][:5], [])
    labels = load(TARGET_REST)
    assert set(labels) == set(target_ids) and sum(map(len, labels.values())) == 46
    old_training = transfer.Data.training

    def target_training(self, ids):
        entries, memory = old_training(self, ids)
        if list(ids) == target_ids:
            entries = augment(entries, labels)
        return entries, memory

    runner.DEST = BASE
    parent = runner.stage("full_sr", 0, False)
    transfer.DEST = DEST
    transfer.build = build_baseline
    transfer.Data.training = target_training
    try:
        folder = DEST / "short" / "full_sr" / OL / f"{SEED}_480" / "full_sr" / "shot5_rest"
        transfer.train(data, folder, "full_sr", SEED, target_ids, [], [OL], 120,
                       parent=parent, mode="shot5_rest")
    finally:
        transfer.Data.training = old_training
    result = load(folder / "result.json")
    assert result["parent_sha256"] == sha(parent / "selected.pt")
    assert result["checkpoint"] == sha(folder / "selected.pt")
    protocol = {
        "driver": sha(__import__("pathlib").Path(__file__)),
        "source_recheck": sha(parent / "selected.pt"),
        "target_labels": sha(TARGET_REST),
        "seed": SEED, "source_systems": 480, "target_systems": len(target_ids),
        "source_updates": 1200, "target_updates": 120,
        "batch_recipe": "24 target tiles only", "threshold": result["threshold"],
        "checkpoint": result["checkpoint"],
    }
    save(DEST / "protocol.json", protocol)
    print("Matched full-model target-rest checkpoint", result["checkpoint"], flush=True)


if __name__ == "__main__":
    main()
