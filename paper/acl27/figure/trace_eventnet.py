"""Extract detector response maps for Figure 3. Requires local CUDA weights and caches.

No training or threshold selection. Use the same unshifted path as the VSM run.
Refuse to export unless the kept events match the frozen experiment.
"""
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from acl_cohorts import OL, load, sha
from acl_ol_memory import Context
from eventnet_predict_dual import setup, support_ids, header_memory
from eventnet_predict_repaired import checkpoint
from eventnet_replay_controls import model, SEED, DEST
from staff_query_model import predict_strip, WIDTH

BASE = DEST / "joint_rests"
OUT = HERE / "EventNet_responses.npz"


def stitch(trace):
    """Remove the overlapping eight columns on each side as in predict_strip."""
    assert WIDTH == 256 and trace["confidence"].shape[1:] == (32, 64)
    assert np.array_equal(trace["starts"], np.arange(0, int(trace["width"]), WIDTH-64))
    inner = trace["confidence"][:, :, 8:-8]
    return np.concatenate(inner, axis=1)[:, :(int(trace["width"])+3)//4].copy()


@torch.inference_mode()
def capture():
    protocol = load(BASE / "protocol.json")
    data = setup()
    targets = data.man["tests"][OL]
    assert len(targets) == 34
    data.prepare(targets)
    support = support_ids(data, 5)
    assert support == protocol["support"] and protocol["threshold"] == .25
    bank = header_memory(data, support, targets, False)
    maps = {}
    for arm in ("grammar", "dual"):
        folder = BASE / "predictions/main/mixed5" / arm
        spec = load(folder / "read.json")
        path, _ = checkpoint("joint5", arm)
        assert sha(path) == spec["checkpoint"]
        assert spec["protocol"] == sha(BASE / "protocol.json")
        assert spec["reads"]["vsm"]["sha"] == sha(folder / "vsm.json")
        archived = load(folder / "vsm.json")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        assert weights["threshold"] == .25 and weights["step"] == 120
        net = model(arm, SEED).eval()
        net.load_state_dict(weights["model"], strict=True)
        context = Context(net)
        total, maxdiff = 0, 0.
        for key in targets:
            events = []
            for (_, staff, pixels, _), header in data.cache[key]:
                context.c, context.k = bank[key, staff]
                trace = {}
                detections = predict_strip(net, pixels, header[None], trace=trace.update)
                heat = stitch(trace)
                maps[f"{arm}_{key}_{staff}"] = heat
                for score, pitch, duration, x, y, attributes in detections:
                    if score >= .25:
                        assert float(heat[y//4, x//4]) == score
                        events.append([score, pitch, str(duration), staff, x, y, attributes])
            assert len(events) == len(archived[key]), (key, arm, len(events), len(archived[key]))
            for event, original in zip(events, archived[key], strict=True):
                assert event[1:] == original[1:], (key, arm, event, original)
                maxdiff = max(maxdiff, abs(event[0] - original[0]))
            total += len(events)
        print(arm, len(targets), "systems,", total, "events, maximum score difference", maxdiff)
        assert maxdiff < 1e-5
        maps[arm+"_checkpoint"] = spec["checkpoint"]
        maps[arm+"_predictions"] = spec["reads"]["vsm"]["sha"]
        maps[arm+"_max_score_difference"] = maxdiff
    np.savez_compressed(OUT, **maps)
    print(OUT.name, sha(OUT))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required for verification.")
    capture()
