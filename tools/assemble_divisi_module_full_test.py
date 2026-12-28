"""Re-score persisted module-ablation predictions and freeze their audit."""
from collections import Counter
from pathlib import Path

from acl_cohorts import ROOT, load, save, sha
from acl_transfer import Data, score
from eventnet_dual_panels import SPEC, rows as panel_rows
from run_eventnet_dual import DEST, SEED, stage
from run_divisi_module_ablation import BUILDERS
from run_divisi_module_baseline import build as build_baseline


ARMS = ("full_sr", *BUILDERS)
PANELS = ("main", "extra", "new42", "other")
OUT = DEST / "module_ablation" / "recovered" / "full_test"


def main():
    data = Data()
    groups = {name: [r for r in panel_rows() if r["panel"] == name] for name in PANELS}
    results, pred_hashes = {}, {}
    for shots in (0, 5):
        for arm in ARMS:
            merged = Counter()
            detail = {}
            for panel in PANELS:
                rows = groups[panel]
                data.rows.update({r["id"]: r for r in rows})
                predictions_path = OUT / f"{arm}_shot{shots}_{panel}.json"
                predictions = load(predictions_path)
                threshold = load(stage(arm, shots, False) / "result.json")["threshold"]
                counts, pages = score(data.rows, predictions, data.gold, threshold)
                detail[panel] = dict(total=counts, pages=pages)
                merged.update({k: counts[k] for k in ("matches", "predicted", "reference")})
                pred_hashes[predictions_path.name] = sha(predictions_path)
            assert merged["reference"] == 95369
            checkpoint = stage(arm, shots, False) / "selected.pt"
            results[f"{arm}/shot{shots}"] = dict(
                matches=merged["matches"], predicted=merged["predicted"], reference=merged["reference"],
                event_f1=200*merged["matches"]/(merged["predicted"]+merged["reference"]),
                threshold=load(stage(arm, shots, False) / "result.json")["threshold"],
                checkpoint=sha(checkpoint), panels=detail)
            print(arm, shots, round(results[f"{arm}/shot{shots}"]["event_f1"], 4), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(driver=sha(Path(__file__)), manifest=sha(ROOT / "outputs/acl_transfer/manifest.json"),
                    panels=sha(SPEC), seed=SEED, shots=[0, 5],
                    views={"0": "four shifted VSM views", "5": "single VSM view"},
                    models={f"{a}/{k}": sha(stage(a, k, False) / "selected.pt") for a in ARMS for k in (0, 5)},
                    metric="pooled Event-F1 over fixed 407-page OLiMPiC test")
    save(OUT / "results.json", dict(protocol=protocol, results=results, predictions=pred_hashes))
    save(OUT / "complete.json", dict(protocol=sha(OUT / "results.json"), predictions=pred_hashes))


if __name__ == "__main__":
    main()
