"""Re-run Divisi module ablations with the locked source-rest setup."""
from pathlib import Path

import cv2
import torch

import acl_transfer as transfer
import run_eventnet_dual as runner
from acl_cohorts import D
from eventnet_dual import DetailFeatures, DualEventNet
from eventnet_source_rest_fit import additions, augment, setup
from run_eventnet_dual import FILES, train


class NoMAHS(DualEventNet):
    def event_attributes(self, features, indices, native_features=None, **kwargs):
        if isinstance(native_features, DetailFeatures):
            native_features = DetailFeatures(None, native_features.rhythm)
        return super().event_attributes(features, indices, native_features, **kwargs)


class NoSEI(DualEventNet):
    def event_interaction(self, features, indices, batches, **kwargs):
        return features


class NoDPGL(DualEventNet):
    def pitch_distribution(self, clef_logits, key_logits, local, gate, rows):
        return clef_logits.log_softmax(-1)[..., None] + local.clamp_min(1e-8).log()[:, None]


BUILDERS = {"no_mahs_sr": NoMAHS, "no_sei_sr": NoSEI, "no_dpgl_sr": NoDPGL}
DEST = D / "eventnet_dual" / "module_ablation" / "rechecked"


def build(arm, seed):
    torch.manual_seed(seed)
    return BUILDERS[arm]().cuda()


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cv2.setNumThreads(1)
    runner.configure()
    data = transfer.Data()
    source_ids, _, labels, _, _ = setup(data)
    source_ids = list(source_ids)
    runner.DEST = DEST
    plain_training = transfer.Data.training

    def repaired_training(self, ids):
        entries, memory = plain_training(self, ids)
        if list(ids) == source_ids:
            entries = augment(entries, labels)
        return entries, memory

    transfer.Data.training = repaired_training
    try:
        files = (*FILES, "run_divisi_module_recheck", "eventnet_source_rest_fit",
                 "eventnet_source_replay", "eventnet_source_rests", "eventnet_rest_fit")
        for arm in BUILDERS:
            train(arm, builder=build, files=files)
    finally:
        transfer.Data.training = plain_training


if __name__ == "__main__":
    main()
