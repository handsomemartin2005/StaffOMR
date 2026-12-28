"""Score the frozen similarity-weight variants on the complete OLiMPiC test."""
import csv
import sys
from pathlib import Path

import cv2
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "tools"))
from acl_ol_memory import retrieve
from acl_cohorts import OL, ROOT, load, save, sha
from eventnet_replay_dev import rp, model, DEST
from eventnet_source_rest_fit import folder, SOURCE
from run_eventnet_dual import configure
from evaluate_eventnet_dual import prepare as prepare_main_extra
from eventnet_dual_panels import rows as panel_rows
from eventnet_dual_supplement import cache as cache_supplement

OUT = Path(__file__).resolve().parent
SEED = 77142
WEIGHTS = ("current", "direct", "squared", "fixed")


def memory_variants(data, support, targets):
    # Reuse the project implementation and preserve its exact top-5 retrieval.
    from run import variants
    return variants(data, support, targets)


def main():
    cv2.setNumThreads(1)
    configure()
    data = rp.Data()
    panels = prepare_main_extra(data)
    main, extra = panels["main"], panels["extra"]
    supplemental = panel_rows()
    other = [r for r in supplemental if r["panel"] in ("new42", "other")]
    ids = main + extra + cache_supplement(data, other)
    assert len(ids) == len(set(ids)) == 1493
    assert sum(data.gold(i).total() for i in ids) == 95369
    manifest = load(ROOT / "outputs/ten_per_dataset/manifest.json")
    zero_support = data.man["folds"][OL]["train"]["480"]
    five_support = sum(data.man["supports"][OL][str(SEED)][:5], [])
    assert len(zero_support) == 480 and len(five_support) == 14
    out_rows = []
    for shots, support, ckpt_path in (
        (0, zero_support, folder("dual") / "selected.pt"),
        (5, five_support, DEST / "joint_rests/models/mixed5/dual/selected.pt"),
    ):
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        net = model("dual", SEED).cuda().eval()
        net.load_state_dict(checkpoint["model"])
        assert checkpoint["threshold"] == .25
        banks = memory_variants(data, support, ids)
        base = None
        for weight in WEIGHTS:
            raw = rp.with_memory(net, data, ids, banks[weight], shots == 0)[-1]
            metrics, pages = rp.score(data.rows, raw, data.gold, .25)
            assert metrics["reference"] == 95369 and len(pages) == 407
            row = dict(shots=shots, weight=weight, **metrics,
                       checkpoint=sha(ckpt_path), manifest=sha(ROOT / "outputs/ten_per_dataset/manifest.json"),
                       protocol=sha(ROOT / "outputs/acl_transfer/eventnet_dual/joint_rests/protocol.json"))
            out_rows.append(row)
            save(OUT / f"full_{shots}_{weight}.json", dict(row=row, pages=pages))
            if weight == "current":
                base = metrics
            print(shots, weight, metrics["matches"], metrics["predicted"],
                  metrics["reference"], round(metrics["event_f1"], 5), flush=True)
        del net
        torch.cuda.empty_cache()
    path = OUT / "full_scores.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    save(OUT / "full_protocol.json", dict(
        script=sha(Path(__file__)), source=sha(OUT / "run.py"),
        checkpoint_protocol=sha(ROOT / "outputs/acl_transfer/eventnet_dual/joint_rests/protocol.json"),
        manifest=sha(ROOT / "outputs/ten_per_dataset/manifest.json"),
        rows=sha(path), pages=len(ids), systems=sum(len(data.cache[i]) for i in ids),
        reference_events=95369, weights=list(WEIGHTS), seeds=[SEED],
    ))


if __name__ == "__main__":
    main()
