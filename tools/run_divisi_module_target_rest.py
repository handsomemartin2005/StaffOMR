"""Adapt the rechecked module ablations with the audited five-page rest labels."""
from pathlib import Path

import cv2
import torch

import acl_transfer as transfer
import run_eventnet_dual as runner
from acl_cohorts import D, OL, load
from eventnet_dual import DualEventNet
from eventnet_source_rest_fit import augment, setup
from run_divisi_module_recheck import BUILDERS, build


BASE = D / "eventnet_dual" / "module_ablation" / "rechecked"
DEST = D / "eventnet_dual" / "module_ablation" / "rechecked_target_rest"
SEED = 77142


def baseline_build(arm, seed):
    if arm != "full_sr":
        raise ValueError(arm)
    torch.manual_seed(seed)
    return DualEventNet().cuda()


def main():
    cv2.setNumThreads(1)
    runner.configure()
    data = transfer.Data()
    setup(data)  # Verify source-rest annotations against the locked 480-system pool.
    runner.DEST = BASE
    target_ids = sum(data.man["supports"][OL][str(SEED)][:5], [])
    labels = load(D / "eventnet_dual" / "rest_repair" / "support5.json")
    assert set(labels) == set(target_ids) and sum(map(len, labels.values())) == 46

    original_training = transfer.Data.training

    def target_training(self, ids):
        entries, memory = original_training(self, ids)
        if list(ids) == target_ids:
            entries = augment(entries, labels)
        return entries, memory

    transfer.Data.training = target_training
    try:
        for arm in ("full_sr", *BUILDERS):
            if arm == "full_sr":
                source = D / "eventnet_dual" / "source_rests" / "training" / "OLiMPiC" / f"{SEED}_480" / "dual" / "source"
                factory = baseline_build
            else:
                source = runner.stage(arm, 0)
                factory = build
            protocol_path = DEST / "short" / arm / "protocol.json"
            protocol_path.parent.mkdir(parents=True, exist_ok=True)
            protocol_source = BASE / "short" / arm / "protocol.json"
            if not protocol_source.exists():
                protocol_source = BASE / "short" / "no_mahs_sr" / "protocol.json"
            protocol_path.write_bytes(protocol_source.read_bytes())
            folder = DEST / "short" / arm / OL / f"{SEED}_480" / arm / "shot5_rest"
            transfer.build = factory
            transfer.train(data, folder, arm, SEED, target_ids, [], [OL], 120,
                           parent=source, mode="shot5_rest")
    finally:
        transfer.Data.training = original_training


if __name__ == "__main__":
    main()
