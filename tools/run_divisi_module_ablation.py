"""Train OLiMPiC module ablations under the locked EventNet dual protocol."""
from pathlib import Path

import torch

from eventnet_dual import DetailFeatures, DualEventNet
import acl_transfer as transfer
from acl_cohorts import OL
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


def build(arm, seed):
    torch.manual_seed(seed)
    return BUILDERS[arm]().cuda()


def main():
    files = (*FILES, "run_divisi_module_ablation", "eventnet_source_rest_fit",
             "eventnet_source_rests", "eventnet_rest_fit")
    data = transfer.Data()
    source_ids, _, labels, _, _ = setup(data)
    source_ids = list(source_ids)
    plain_training = transfer.Data.training

    def repaired_training(self, ids):
        entries, memory = plain_training(self, ids)
        if list(ids) == source_ids:
            entries = augment(entries, labels)
        return entries, memory

    transfer.Data.training = repaired_training
    try:
        for arm in BUILDERS:
            train(arm, builder=build, files=files)
    finally:
        transfer.Data.training = plain_training


if __name__ == "__main__":
    main()
