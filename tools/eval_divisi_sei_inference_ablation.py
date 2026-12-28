"""Ablate SEI at inference while loading identical trained weights."""
from pathlib import Path
import shutil

import cv2
import torch

import eventnet_module_mixed5_rests as mixed
from acl_cohorts import D, load, save, sha
from eventnet_dual import DualEventNet


OUT = D / "eventnet_dual" / "module_ablation" / "sei_inference_ablation_v2"
CHECKPOINT = D / "eventnet_dual" / "joint_rests" / "models" / "mixed5" / "dual" / "selected.pt"


class AttentionOff(DualEventNet):
    def event_interaction(self, features, indices, batches, **kwargs):
        return features


def main():
    cv2.setNumThreads(1)
    protocol = dict(driver=sha(Path(__file__)), evaluator=sha(Path(mixed.__file__)),
                    checkpoint=sha(CHECKPOINT), arms=["sei_on", "sei_off"],
                    intervention="same checkpoint; replace event_interaction with identity at inference",
                    support=load(D / "manifest.json")["supports"]["OLiMPiC"]["77142"][:5],
                    threshold=.25)
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "protocol.json").exists():
        assert load(OUT / "protocol.json") == protocol
    else:
        save(OUT / "protocol.json", protocol)
    for arm in ("sei_on", "sei_off"):
        target = OUT / "models" / arm / "selected.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(CHECKPOINT, target)
        assert sha(target) == protocol["checkpoint"]
    mixed.OUT = OUT
    mixed.ARMS = ("sei_on", "sei_off")
    mixed.BUILDERS = {"sei_on": DualEventNet, "sei_off": AttentionOff}
    data = mixed.rp.Data()
    mixed.evaluate(data, {}, sha(OUT / "protocol.json"), require_lmx=False)
    save(OUT / "complete.json", dict(protocol=sha(OUT / "protocol.json"),
                                      scores=sha(OUT / "scores.csv"),
                                      pages=sha(OUT / "pages.csv"), complete=True))


if __name__ == "__main__":
    main()
