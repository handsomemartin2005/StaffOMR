"""Score source-rest plus target-rest module checkpoints on all 407 pages.

Zero-shot rows reuse the already audited source-rest panel predictions.
Five-shot rows load the existing target-rest checkpoints and the same VSM /
view schedule as the main OLiMPiC evaluation.
"""
from collections import Counter
from pathlib import Path

import torch

from acl_cohorts import D, OL, ROOT, load, save, sha
from acl_transfer import Data, score
from eventnet_dual_panels import SPEC, rows as members
from eventnet_source_replay import cache, header_memory, with_memory
from run_eventnet_dual import DEST, SEED, stage
from run_divisi_module_recheck import BUILDERS, build as build_ablation
from run_divisi_module_baseline import build as build_baseline

ARMS = ("full_sr", *BUILDERS)
PANELS = ("main", "extra", "new42", "other")
EXPECTED = {"main": (10, 34, 1798), "extra": (50, 191, 12976),
            "new42": (116, 451, None), "other": (231, 817, None)}
BASE_RESULT = D / "eventnet_dual" / "module_ablation" / "recovered" / "full_test" / "results.json"
TARGET_ROOT = D / "eventnet_dual" / "module_ablation" / "rechecked_target_rest" / "short"
SOURCE_REST_BASELINE = D / "eventnet_dual" / "source_rests" / "training" / OL / f"{SEED}_480" / "dual" / "source"
OUT = D / "eventnet_dual" / "module_ablation" / "target_only_diagnostic" / "independent_panels"


def target_stage(arm: str) -> Path:
    return TARGET_ROOT / arm / OL / f"{SEED}_480" / arm / "shot5_rest"


def source_stage(arm: str) -> Path:
    if arm == "full_sr":
        return SOURCE_REST_BASELINE
    return D / "eventnet_dual" / "module_ablation" / "rechecked" / "short" / arm / OL / f"{SEED}_480" / arm / "source"


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    data = Data()
    groups = {name: [r for r in members() if r["panel"] == name] for name in PANELS}
    assert sum(len({r["page"] for r in rows}) for rows in groups.values()) == 407
    fold = data.man["folds"][OL]
    source_support = fold["train"]["480"]
    target_support = sum(data.man["supports"][OL][str(SEED)][:5], [])
    results, predictions = {}, {}
    for arm in ARMS:
        factory = build_baseline if arm == "full_sr" else build_ablation
        for shots in (0, 5):
            folder = source_stage(arm) if shots == 0 else target_stage(arm)
            train = load(folder / "result.json")
            checkpoint = folder / "selected.pt"
            assert train["checkpoint"] == sha(checkpoint)
            if shots == 0:
                assert train["updates"] == 1200 and train["threshold"] == 0.25
                support = source_support
            else:
                assert train["parent_sha256"] == sha(source_stage(arm) / "selected.pt")
                assert train["mode"] == "shot5_rest" and train["updates"] == 120
                assert train["threshold"] == 0.25
                support = target_support
            model = factory(arm, SEED).eval()
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            counts = Counter()
            details = {}
            for name in PANELS:
                rows = groups[name]
                model_data = Data()
                if all(row["id"] in model_data.rows for row in rows):
                    ids = [row["id"] for row in rows]
                    model_data.prepare(ids)
                else:
                    ids = cache(model_data, rows)
                assert len(ids) == EXPECTED[name][1]
                bank = header_memory(model_data, support, ids, False)
                original = model.pitch_distribution
                try:
                    views = with_memory(model, model_data, ids, bank, shots == 0)
                finally:
                    model.pitch_distribution = original
                prediction = views[-1] if shots == 0 else views[0]
                total, per_page = score(model_data.rows, prediction, model_data.gold, train["threshold"])
                expected_pages, expected_systems, expected_reference = EXPECTED[name]
                assert len(per_page) == expected_pages
                assert len(prediction) == expected_systems
                assert total["reference"] == expected_reference if expected_reference is not None else total["reference"] > 0
                counts.update({key: total[key] for key in ("matches", "predicted", "reference")})
                details[name] = {"total": total, "pages": per_page}
                path = OUT / f"{arm}_shot{shots}_{name}.json"
                save(path, prediction)
                predictions[path.name] = sha(path)
            f1 = 200 * counts["matches"] / (counts["predicted"] + counts["reference"])
            results[f"{arm}/shot{shots}"] = {
                "matches": counts["matches"], "predicted": counts["predicted"],
                "reference": counts["reference"], "event_f1": f1,
                "threshold": train["threshold"], "checkpoint": sha(checkpoint),
                "source_checkpoint": train.get("parent_sha256"), "panels": details,
            }
            print(arm, shots, round(f1, 4), flush=True)
            del model
            torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "driver": sha(Path(__file__)), "manifest": sha(ROOT / "outputs/acl_transfer/manifest.json"),
        "panels": sha(SPEC), "source_recheck": sha(BASE_RESULT),
        "target_rest_support": sha(D / "eventnet_dual" / "rest_repair" / "support5.json"),
        "seed": SEED, "source_systems": 480, "target_systems": len(target_support),
        "updates": {"source": 1200, "target": 120}, "adaptation": "target only diagnostic",
        "views": {"0": "four shifted VSM views", "5": "single VSM view"},
        "source_checkpoint": {arm: sha(source_stage(arm) / "selected.pt") for arm in ARMS},
        "target_checkpoint": {arm: sha(target_stage(arm) / "selected.pt") for arm in ARMS},
        "event_f1": "pooled Event-F1 over 407-page OLiMPiC test",
    }
    save(OUT / "results.json", {"protocol": protocol, "results": results, "predictions": predictions})


if __name__ == "__main__":
    main()
