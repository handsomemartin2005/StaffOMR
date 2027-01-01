"""Score the OLiMPiC header controls with their training encoders and direct votes."""
from pathlib import Path
from unittest.mock import patch

import cv2
import torch

import divisi_review_train as review
import divisi_same_encoder as hom
import divisi_smax
from divisi_same_encoder import OL, SEED, THRESHOLD, load, rows, rp, save, sha
from eval_divisi_same_encoder import panels
from eventnet_rest_eval import tally
from run_eventnet_dual import configure

# Evaluation with a different feature pipeline must not reuse the legacy cache.
OUT = hom.OUT / "review_controls/evaluation_smax"
ARMS = review.ARMS


def checkpoint(arm, shots):
    base = review.BASE / arm
    if shots == 5:
        return base / "models" / "mixed5" / arm / "selected.pt"
    return base / OL / f"{SEED}_480" / arm / "source" / "selected.pt"


def evaluate(arm, shots, data, tab, ids, support):
    path = checkpoint(arm, shots)
    run, = rows(review.BASE / arm / ("training.csv" if shots else "sources.csv"), 1)
    assert run["arm"] == arm and run["checkpoint"] == sha(path)
    assert float(run["threshold"]) == THRESHOLD
    dest = OUT / str(shots) / arm
    predfile = dest / "events.json"
    record = dest / "result.json"
    protocol = dict(
        checkpoint=run["checkpoint"], encoder=type(data.enc).__name__, threshold=THRESHOLD,
        shots=shots, views=4 if shots == 0 else 1, manifest=data.man["frozen"],
        vote=sha(Path(divisi_smax.__file__)), driver=sha(Path(__file__)), bank=support,
    )
    if not record.exists():
        bank = divisi_smax.retrieve_smax(data, support, ids)
        model = review.build(arm, SEED)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        # The common evaluation cut can differ from a source model's validation cut.
        assert ck["threshold"] == float(run.get("validation_cut", run["threshold"]))
        assert ck["step"] == (120 if shots else 1200)
        model.load_state_dict(ck["model"], strict=True)
        raw = rp.with_memory(model.eval(), data, ids, bank, shots == 0)[-1]
        pred = {i: [e for e in events if e[0] >= THRESHOLD] for i, events in raw.items()}
        counts = tally(tab, pred, data, [])
        save(predfile, pred)
        save(record, dict(**protocol, predictions=sha(predfile), pages=counts))
    info = load(record)
    assert all(info[k] == value for k, value in protocol.items())
    assert info["predictions"] == sha(predfile)
    pages = info["pages"].values()
    matches = sum(v["matches"] for v in pages)
    reference = sum(v["reference"] for v in pages)
    predicted = sum(v["predicted"] for v in pages)
    assert len(pages) == 10 and reference == 1798
    print("main", shots, arm, matches, predicted, reference,
          round(200 * matches / (predicted + reference), 3), flush=True)


@torch.inference_mode()
def main():
    configure()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for arm in ARMS:
        encoder = review.ENCODERS[arm]
        cfg = load(review.BASE / arm / "review_config.json")
        assert cfg["input_features"] == encoder.__name__ and cfg["seed"] == SEED
        # Data constructs the encoder once and caches its output for each staff.
        with patch.object(review.transfer, "Headers", encoder):
            data = rp.Data()
        assert type(data.enc) is encoder
        panel, tab, ids, pools = next(panels(data))
        assert panel == "main" and len(ids) == 34
        for shots in (0, 5):
            evaluate(arm, shots, data, tab, ids, pools[shots])


if __name__ == "__main__":
    main()
