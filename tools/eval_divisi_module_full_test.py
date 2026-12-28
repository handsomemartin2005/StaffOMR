"""Score matched module ablations on the complete 407-page OLiMPiC test."""
from collections import Counter
from pathlib import Path

import torch

from acl_cohorts import OL, ROOT, load, save, sha
from acl_transfer import Data, score
from eventnet_dual_panels import SPEC, rows as members
from eventnet_source_replay import cache, header_memory, with_memory
from run_eventnet_dual import DEST, SEED, stage
from run_divisi_module_ablation import BUILDERS, build as build_ablation
from run_divisi_module_baseline import build as build_baseline


ARMS = ("full_sr", *BUILDERS)
PANELS = ("main", "extra", "new42", "other")
EXPECTED = {"main": (10, 34, 1798), "extra": (50, 191, 12976),
            "new42": (116, 451, None), "other": (231, 817, None)}
OUT = DEST / "module_ablation" / "recovered" / "full_test"


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    data = Data()
    groups = {name: [r for r in members() if r["panel"] == name] for name in PANELS}
    assert sum(len({r["page"] for r in rows}) for rows in groups.values()) == 407
    all_ids, totals, pages, hashes = {}, {}, {}, {}
    baseline_data = Data()
    fold = data.man["folds"][OL]
    for shots in (0, 5):
        support = (fold["train"]["480"] if shots == 0 else
                   sum(data.man["supports"][OL][str(SEED)][:shots], []))
        all_ids[shots] = {}
        for arm in ARMS:
            factory = build_baseline if arm == "full_sr" else build_ablation
            folder = stage(arm, shots, False)
            result = load(folder / "result.json")
            checkpoint = folder / "selected.pt"
            assert result["checkpoint"] == sha(checkpoint)
            net = factory(arm, SEED).eval()
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            net.load_state_dict(state["model"])
            threshold = float(result["threshold"])
            counts = Counter()
            detail = {}
            model_data = Data() if arm != ARMS[0] else baseline_data
            for name in PANELS:
                rows = groups[name]
                if all(r["id"] in model_data.rows for r in rows):
                    ids = [r["id"] for r in rows]
                    model_data.prepare(ids)
                else:
                    ids = cache(model_data, rows)
                assert len(ids) == EXPECTED[name][1]
                bank = header_memory(model_data, support, ids, False)
                views = with_memory(net, model_data, ids, bank, shots == 0)
                pred = views[-1] if shots == 0 else views[0]
                total, per_page = score(model_data.rows, pred, model_data.gold, threshold)
                pages_expected, systems_expected, refs_expected = EXPECTED[name]
                assert len(per_page) == pages_expected
                assert total["reference"] == refs_expected if refs_expected is not None else total["reference"] > 0
                counts.update({k: total[k] for k in ("matches", "predicted", "reference")})
                detail[name] = dict(total=total, pages=per_page)
                path = OUT / f"{arm}_shot{shots}_{name}.json"
                save(path, pred)
                hashes[path.name] = sha(path)
                all_ids[shots].setdefault(arm, []).extend(ids)
            assert len(set(all_ids[shots][arm])) == 1493
            total_f1 = 200 * counts["matches"] / (counts["predicted"] + counts["reference"])
            totals[f"{arm}/shot{shots}"] = dict(matches=counts["matches"], predicted=counts["predicted"],
                                                  reference=counts["reference"], event_f1=total_f1,
                                                  threshold=threshold, checkpoint=sha(checkpoint), panels=detail)
            del net
            torch.cuda.empty_cache()
            print(arm, shots, round(total_f1, 4), flush=True)
    assert all(v["reference"] == 95369 for v in totals.values())
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(driver=sha(Path(__file__)), manifest=sha(ROOT / "outputs/acl_transfer/manifest.json"),
                    panels=sha(SPEC),
                    seed=SEED, shots=[0, 5], support="fixed whole-page source and target sets",
                    views={"0": "four shifted VSM views", "5": "single VSM view"},
                    models={f"{a}/{k}": sha(stage(a, k, False) / "selected.pt") for a in ARMS for k in (0, 5)},
                    recovered_source_rests=sha(ROOT / "outputs/acl_transfer/eventnet_dual/source_rests/labels.json"),
                    event_f1="pooled event counts over 407 pages")
    save(OUT / "results.json", dict(protocol=protocol, results=totals, predictions=hashes))
    save(OUT / "complete.json", dict(protocol=sha(OUT / "results.json"), predictions=hashes))


if __name__ == "__main__":
    main()
