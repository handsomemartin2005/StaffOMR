"""Reproduce the full OLiMPiC model with the audited source-rest labels."""
import acl_transfer as transfer
from eventnet_dual import DualEventNet
from eventnet_source_rest_fit import additions, augment, setup
from run_eventnet_dual import FILES, train


def build(arm, seed):
    if arm != "full_sr":
        raise ValueError(arm)
    import torch
    torch.manual_seed(seed)
    return DualEventNet().cuda()


def main():
    data = transfer.Data()
    source_ids, _, labels, _, _ = setup(data)
    source_ids = list(source_ids)
    plain_training = transfer.Data.training

    def repaired_training(self, ids):
        entries, memory = plain_training(self, ids)
        return (augment(entries, labels), memory) if list(ids) == source_ids else (entries, memory)

    transfer.Data.training = repaired_training
    try:
        train("full_sr", builder=build,
              files=(*FILES, "run_divisi_module_baseline", "eventnet_source_rest_fit",
                     "eventnet_source_rests", "eventnet_rest_fit"))
    finally:
        transfer.Data.training = plain_training


if __name__ == "__main__":
    main()
