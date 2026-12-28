"""Complete the 0/5-page by 1/4-view comparisons for the two fixed transfer panels."""
import os
from collections import Counter
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import cv2
import torch

import acl_rescore as sc
from acl_cohorts import D, DO, KO, O, ROOT, load, save, sha
from acl_transfer import Data
from divisi_smax import retrieve_smax
from evaluate_eventnet_dual import SHIFT, with_memory
from eventnet_dual_domains import build, source

OUT = O / "divisi_matched_views"
BUDGET = O / "acl_budget_01a2b129"
MAIN = O / "divisi_smax_01a2b09b"
FIELDS = ("reference", "predicted", "matches", "pitch_matches", "duration_matches", "edit", "tokens")


def score(predictions, refs, threshold):
    pages = {}
    for page, ref in refs.items():
        events, seq = Counter(), []
        for system in ref["systems"]:
            kept = [e for e in predictions[system] if e[0] >= threshold]
            events.update(sc.token(e[1], e[2]) for e in kept)
            seq.extend(sc.seq_from_events(kept))
        c = Counter(sc.counts(events, sc.gold(ref["systems"][0])))
        assert c["reference"] == ref["events"]
        c.update(tokens=len(ref["tokens"]), edit=sc.distance(seq, ref["tokens"]))
        pages[page] = {k: c[k] for k in FIELDS}
    total = sc.flatten(sum((Counter(row) for row in pages.values()), Counter()))
    return dict(pages=pages, total={k: total[k] for k in (*FIELDS, "event_f1", "pitch_f1", "duration_f1", "ser")})


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    assert SHIFT == (0, 49, 98, 147)
    data = Data()
    files = [Path(__file__).resolve(), D / "manifest.json", BUDGET / "plan.json",
             O / "ten_per_dataset/manifest.json", MAIN / "domains.py"]
    files += [ROOT / "tools" / (name + ".py") for name in (
        "acl_rescore", "divisi_smax", "acl_ol_shift_consensus", "evaluate_eventnet_dual",
        "staff_query_model", "acl_transfer", "eventnet_dual_control")]
    protocol = dict(files={str(p.relative_to(ROOT)): sha(p) for p in files},
                    shifts=SHIFT, retrieval="s_max", torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(), runs={})
    summary = {}
    for ds in (DO, KO):
        plan = load(BUDGET / "plan.json")[ds]
        ids = data.man["tests"][ds]
        data.prepare(ids)
        ref_path = O / "divisi_final_audit" / f"{ds}_reference_check.json"
        refs = load(ref_path)
        assert len(refs) == 10 and sorted(sum((v["systems"] for v in refs.values()), [])) == sorted(ids)
        for pg, r in refs.items():
            assert all(data.rows[i]["page"] == pg and data.rows[i]["reference_sha256"] == r["reference"]
                       for i in r["systems"])
        for shots in (5, 0):
            ck = (BUDGET / ds / "5/dual/adapt.pt" if shots else
                  source(ds, "dual", plan["seed"]) / "selected.pt")
            folder = ck.parent if shots else O / "acl_cross_01a2b129/matched" / ds / "0/dual"
            cfg = load(folder / "result.json")
            threshold = cfg["threshold"]
            old_path = MAIN / f"{ds}{shots}.json"
            old = load(old_path)
            assert sha(ck) == old["checkpoint"] and set(old["predictions"]) == set(ids)
            support = sum(plan["groups"][:5], [])
            if shots:
                assert support == cfg["support"] and cfg["seed"] == plan["seed"]
            use_target = bool(shots and ds == KO)
            bank_ids = support if use_target else data.man["folds"][ds]["train"]["480"]
            label = f"{ds}_{shots}p"
            print(label, "systems", len(ids), "threshold", threshold, "bank", len(bank_ids), flush=True)
            protocol["runs"][label] = dict(
                checkpoint=str(ck.relative_to(ROOT)), checkpoint_sha256=sha(ck), seed=plan["seed"],
                threshold=threshold, bank="target" if use_target else "source", bank_ids=bank_ids,
                tests=ids, refs_sha256=sha(ref_path), archive_sha256=sha(old_path))
            state = torch.load(ck, weights_only=True, map_location="cpu")
            net = build("dual", plan["seed"])
            net.load_state_dict(state.get("model", state))
            memory = retrieve_smax(data, bank_ids, ids)
            # The first view of the five-page pass checks the published single-view result.
            # For zero-shot the full four-view predictions already exist.
            views = with_memory(net.eval(), data, ids, memory, bool(shots))
            if not shots:
                views = (views[0], old["predictions"])
            for n, pred in zip((1, 4), views, strict=True):
                assert set(pred) == set(ids)
                key = f"{label}_{n}v"
                result = score(pred, refs, threshold)
                if n == (1 if shots else 4):
                    archive = load(O / "divisi_smax_ablation/ser" / f"{ds}{shots}.json")
                    assert result["pages"] == archive, (key, "page mismatch")
                    assert all(result["total"][k] == old["total"][k] for k in FIELDS)
                result["origin"] = "archived" if not shots and n == 4 else "inference"
                summary[key] = result["total"]
                print(key, result["total"], flush=True)
                save(OUT / f"{key}.json", dict(**result, predictions=pred))
            save(OUT / "protocol.json", protocol)
    save(OUT / "summary.json", summary)


if __name__ == "__main__":
    run()
