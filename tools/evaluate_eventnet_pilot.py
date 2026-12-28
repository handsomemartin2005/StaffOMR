"""Audit the fixed main panel and evaluate only the validation-selected run on extra pages."""
from collections import Counter
from pathlib import Path
import csv
import torch
from acl_cohorts import D, O, OL, SHOTS, load, save, sha
from acl_ol_adapt_v2 import prepare_panels
from acl_transfer import Data, score
from run_eventnet_modern_pilot import BASE, CONTROL, HYBRID, build


ARMS = {"grammar": CONTROL, "grammar_modern": BASE, "hybrid": HYBRID}
DEST = D / "eventnet_comparison"


def select(base, arm):
    # No target validation: all adaptations inherit the same final source checkpoint.
    candidates = []
    for path in (base / OL).glob(f"*_480/{arm}/source/result.json"):
        r = load(path)
        assert r["selected"] == r["curve"][-1]["step"] == 1200
        assert r["checkpoint"] == sha(path.parent / "selected.pt")
        candidates.append((r["curve"][-1]["val_event_f1"], -r["seed"]))
    val, neg_seed = max(candidates)
    return dict(seed=-neg_seed, validation=val, complete=len(candidates))


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    selected = {arm: select(base, arm) for arm, base in ARMS.items()}
    print("Selection", selected, flush=True)
    assert len({s["seed"] for s in selected.values()}) == 1
    data = Data()
    main_ids, extra = prepare_panels(data)
    frozen = O / "ten_per_dataset/manifest.json"
    expected = Counter((p["page"], i["image_sha256"], i["reference_sha256"])
                       for p in load(frozen)["pages"] if p["dataset"] == OL for i in p["items"])
    assert expected == Counter((r["page"], r["image_sha256"], r["reference_sha256"])
                               for r in (data.rows[i] for i in main_ids))
    works = {data.rows[i]["work"] for i in main_ids}
    extra_works = {data.rows[i]["work"] for i in extra}
    assert not works & extra_works and len(extra_works) == 50
    cfg = dict(selected=selected, frozen=sha(frozen), manifest=sha(D/"manifest.json"),
               extra=sha(D/"replication/manifest.json"), evaluator=sha(Path(__file__)),
               precision=torch.get_float32_matmul_precision(),
               protocols={a: sha(b/"protocol.json") for a, b in ARMS.items()})
    out = DEST / "selection.json"
    if out.exists():
        assert load(out) == cfg
    else:
        save(out, cfg)
    rows, streams = [], {}
    for arm, base in ARMS.items():
        seed = selected[arm]["seed"]
        root = base / OL / f"{seed}_480" / arm
        src = load(root / "source/result.json")
        assert src["train"] == data.man["folds"][OL]["train"]["480"]
        assert src["validation"] == data.man["folds"][OL]["val"]
        model = build(arm, seed)
        for k in [0] + SHOTS:
            mode = f"shot{k}" if k else "source"
            folder = root / mode
            r = load(folder / "result.json")
            assert r["protocol_sha256"] == cfg["protocols"][arm]
            assert r["seed"] == seed and r["mode"] == mode and r["arm"] == arm
            assert r["updates"] == (120 if k else 1200) and r["batch"] == 24
            assert r["threshold"] == src["threshold"] and r["seen_inputs"] == len(r["train"])
            assert r["parameters"] == sum(p.numel() for p in model.parameters())
            if k:
                assert r["train"] == sum(data.man["supports"][OL][str(seed)][:k], [])
                support = {data.rows[i]["work"] for i in r["train"]}
                assert len(support) == k and not support & (works | extra_works)
                assert r["parent_sha256"] == src["checkpoint"] and not r["validation"]
            pair = [r[key] for key in ("train", "validation", "sample_stream", "lr", "batch", "updates")]
            assert streams.setdefault(k, pair) == pair
            ck = folder / "selected.pt"
            assert sha(ck) == r["checkpoint"]
            pred = load(folder / f"{OL}_predictions.json")
            assert set(pred) == set(main_ids)
            total, pages = score(data.rows, pred, data.gold, r["threshold"])
            main = r["results"][OL]
            assert main["total"] == total and main["pages"] == pages
            assert len(pages) == 10 and total["reference"] == 1798
            dest = DEST / arm / mode
            if not (dest / "extra.json").exists():
                state = torch.load(ck, map_location="cpu", weights_only=True)
                assert state["threshold"] == r["threshold"]
                model.load_state_dict(state["model"])
                pred = data.predict(model, extra)
                assert set(pred) == set(extra)
                save(dest / "predictions.json", pred)
                total, pages = score(data.rows, pred, data.gold, r["threshold"])
                empty = sum(not any(e[0] >= r["threshold"] for e in es) for es in pred.values())
                save(dest / "extra.json", dict(checkpoint=r["checkpoint"], total=total, pages=pages,
                     predictions=sha(dest / "predictions.json"), empty=empty))
            ext = load(dest / "extra.json")
            assert ext["checkpoint"] == r["checkpoint"] and ext["predictions"] == sha(dest / "predictions.json")
            assert len(ext["pages"]) == 50 and ext["total"]["reference"] == 12976
            print(arm, mode, *(round(panel["total"]["event_f1"], 3) for panel in (main, ext)), flush=True)
            for name, panel in [("main", main), ("extra", ext)]:
                rows.append(dict(panel=name, arm=arm, shots=k, seed=seed, threshold=r["threshold"],
                                 parameters=r["parameters"], empty=panel["empty"], **panel["total"],
                                 checkpoint=r["checkpoint"], sample_stream=r["sample_stream"]))
    with (DEST / "scores.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
