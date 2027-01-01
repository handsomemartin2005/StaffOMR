"""Cross encoder inference with and without the retrieved header prior."""
from collections import Counter
from pathlib import Path

import cv2
import torch

from acl_cohorts import D, save, sha
from divisi_fixed_candidates import ARMS, blocks, network, weights, coordinates
from divisi_same_encoder import rp
from eval_divisi_same_encoder import panels
from score_divisi_binding import count
from summarize_eventnet_dual import write
from acl_transfer import load


BASE = D / "eventnet_dual" / "binding"
OUT = D / "eventnet_dual" / "binding" / "no_hvsm_factorial"
TEST_ARMS = ("cnn_cnn", "swap", "dual", "modern_modern")


@torch.inference_mode()
def no_hvsm_predictions(data, ids, points, banks, arm):
    zeros = {key: (clef * 0, key_signature * 0)
             for key, (clef, key_signature) in banks.items()}
    batches = list(blocks(data, ids, zeros, points))
    checkpoint = weights(arm)
    model_file = network(arm, checkpoint).cuda().eval()
    prediction = {}
    # decode installs the same Context used in the archived comparison.
    from divisi_fixed_candidates import decode
    prediction = decode(model_file, batches, points)
    del model_file, batches
    return prediction, sha(checkpoint)


def aggregate(reference, predictions):
    counts = Counter(matched=0, pitch=0, duration=0, joint=0, proposals=0)
    for sample_id, item in reference.items():
        assignment = dict(load(BASE / "main" / "matches.json")[sample_id])
        gold = item["items"]
        pred = predictions[sample_id]
        pairs = {"repeat": [], "simul": []}
        local = count(gold, pred, assignment, pairs)
        counts.update({key: local[key] for key in ("matched", "pitch", "duration", "joint", "proposals")})
    return counts


def score_row(arm, prior, checkpoint, counts):
    n = counts["matched"]
    return dict(arm=arm, hvsm=prior, checkpoint=checkpoint, matched=n,
                pitch=counts["pitch"], duration=counts["duration"], joint=counts["joint"],
                pitch_acc=100 * counts["pitch"] / n,
                duration_acc=100 * counts["duration"] / n,
                joint_acc=100 * counts["joint"] / n,
                proposals=counts["proposals"])


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    data = rp.Data()
    main_panel = next(record for record in panels(data) if record[0] == "main")
    _, tab, ids, pools = main_panel
    points = coordinates("main", ids, pools[5])
    expected = load(BASE / "main" / "points.json")
    assert {i: [tuple(x) for x in v] for i, v in points.items()} == {
        i: [tuple(x) for x in v] for i, v in expected.items()
    }
    banks = rp.header_memory(data, pools[5], ids, False)
    reference = load(BASE / "reference" / "main.json")
    with_rows = []
    without_rows = []
    for arm in TEST_ARMS:
        checkpoint = weights(arm)
        with_prior = load(BASE / "main" / f"{arm}.json")
        with_counts = aggregate(reference, with_prior)
        with_rows.append(score_row(arm, 1, sha(checkpoint), with_counts))
        without, digest = no_hvsm_predictions(data, ids, points, banks, arm)
        assert digest == sha(checkpoint)
        assert without.keys() == reference.keys()
        assert all([tuple(e[:3]) for e in without[i]] == points[i] for i in ids)
        without_counts = aggregate(reference, without)
        without_rows.append(score_row(arm, 0, digest, without_counts))
        print(arm, "HVSM", round(with_rows[-1]["pitch_acc"], 3),
              round(with_rows[-1]["duration_acc"], 3), "zeroed",
              round(without_rows[-1]["pitch_acc"], 3),
              round(without_rows[-1]["duration_acc"], 3), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "scores.csv", with_rows + without_rows)
    protocol = dict(driver=sha(Path(__file__)),
                    binding_protocol=sha(BASE / "protocol.json"),
                    panel="frozen OLiMPiC fixed 10 pages",
                    test_pages=len({row["page"] for row in tab.values()}),
                    support_pages=5, view_count=1,
                    arms=list(TEST_ARMS),
                    metric="Attribute accuracy on the common RT-DETR-L matched positions",
                    inference_change="Set retrieved clef and key vote tensors to zero; keep checkpoints, candidate positions, DINO header tokens, DPGL, threshold, and one-view decoding fixed.",
                    checkpoints={arm: sha(weights(arm)) for arm in TEST_ARMS},
                    scores=sha(OUT / "scores.csv"))
    save(OUT / "protocol.json", protocol)
    save(OUT / "complete.json", dict(protocol=sha(OUT / "protocol.json"),
                                      scores=sha(OUT / "scores.csv")))


if __name__ == "__main__":
    main()
