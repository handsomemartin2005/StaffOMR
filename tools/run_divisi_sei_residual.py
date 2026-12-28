"""Train and evaluate a residual-preserving SEI correction under the locked protocol."""
from pathlib import Path

import cv2
import torch

import acl_transfer as transfer
import run_divisi_module_recheck as module_source
import run_eventnet_dual as runner
import eventnet_module_mixed5_rests as mixed
from acl_cohorts import D, OL, load, save, sha
from eventnet_dual import DualEventNet
from eventnet_source_rest_fit import augment


OUT = D / "eventnet_dual" / "module_ablation" / "sei_residual_protocol_v3"
BASE = D / "eventnet_dual" / "module_ablation" / "rechecked"


class ResidualSEI(DualEventNet):
    """Blend contextual events with their original visual states."""

    def __init__(self):
        super().__init__()
        self.sei_mix_logit = torch.nn.Parameter(torch.tensor(-2.1972246))

    def event_interaction(self, features, indices, batches, **kwargs):
        contextual = self._modules["event_interaction"](
            features, indices, batches, **kwargs)
        mix = self.sei_mix_logit.sigmoid()
        return features + mix * contextual


def build(arm, seed=runner.SEED):
    if arm != "sei_residual":
        raise ValueError(arm)
    torch.manual_seed(seed)
    return ResidualSEI().cuda()


def main():
    cv2.setNumThreads(1)
    runner.configure()
    data = transfer.Data()
    source_ids = list(data.man["folds"][OL]["train"]["480"])
    labels = load(D / "eventnet_dual" / "source_rests" / "training" / "labels.json")
    assert list(labels) == source_ids
    runner.DEST = BASE
    plain_training = transfer.Data.training

    def repaired_training(self, ids):
        entries, memory = plain_training(self, ids)
        if list(ids) == source_ids:
            entries = augment(entries, labels)
        return entries, memory

    transfer.Data.training = repaired_training
    try:
        files = (*runner.FILES, "run_divisi_module_recheck", "eventnet_source_rest_fit",
                 "eventnet_source_rests", "eventnet_rest_fit", "run_divisi_sei_residual")
        source_marker = runner.stage("sei_residual", 0) / "result.json"
        if not source_marker.exists():
            runner.train("sei_residual", builder=build, files=files)
    finally:
        transfer.Data.training = plain_training

    module_source.BUILDERS["sei_residual"] = ResidualSEI
    mixed.BUILDERS = module_source.BUILDERS
    mixed.ARMS = ("sei_residual",)
    mixed.OUT = OUT
    entries, headers, support, domains, extras = mixed.entries_for(data)
    protocol = dict(driver=sha(Path(__file__)), seed=runner.SEED, arm="sei_residual",
                    recipe="mixed5", source_checkpoint=sha(mixed.parent("sei_residual") / "selected.pt"),
                    source_systems=480, target_systems=len(support), source_additions=910,
                    target_additions=46, updates=120, batch="18 source + 6 target",
                    compared_stream="joint_rests/training.csv", event_mix_start=float(0.2),
                    score_driver=sha(Path(transfer.__file__)))
    OUT.mkdir(parents=True, exist_ok=True)
    lockpath = OUT / "protocol.json"
    if lockpath.exists():
        assert __import__("acl_cohorts").load(lockpath) == protocol
    else:
        save(lockpath, protocol)
    lock = sha(lockpath)
    trained = mixed.fit(data, "sei_residual", entries, headers, support,
                        domains, extras, lock)
    save(OUT / "trained.json", dict(protocol=lock, model=trained["checkpoint"]))
    eval_data = mixed.rp.Data()
    for row in mixed.rp.members():
        eval_data.rows.pop(row["id"], None)
        eval_data.cache.pop(row["id"], None)
    mixed.evaluate(eval_data, {"sei_residual": trained}, lock)


if __name__ == "__main__":
    main()
