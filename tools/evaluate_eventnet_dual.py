"""Matched raw EventNet, support memory, and full-system OLiMPiC evaluations.

Reuse every prior prediction available for the short baseline. One inference
of each missing setting. The unshifted HVSM result is view 0 of the same pass.
"""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from acl_cohorts import D, O, OL, ROOT, SHOTS, load, save, sha
from acl_ol_adapt_v2 import prepare_panels
from acl_ol_header_fusion import DEST as HEAD, KeyNet, read as read_headers, training_set
from acl_ol_memory import Context, retrieve
from acl_ol_shift_consensus import SHIFT, combine, RESULT as SHIFT_DIR
from acl_transfer import Data, CUTS, score, predict_strip
from run_eventnet_dual import DEST, SEED, SOURCES, REF, build, configure, stage, verify

ARMS = ("grammar", "grammar_modern", "dual")
PANELS = {"main": (10, 34, 1798), "extra": (50, 191, 12976)}


def csv_out(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def prepare(data):
    main, extra = prepare_panels(data)
    frozen = load(O / "ten_per_dataset/manifest.json")
    expected = Counter((p["page"], r["image_sha256"], r["reference_sha256"])
                       for p in frozen["pages"] if p["dataset"] == OL for r in p["items"])
    assert expected == Counter((r["page"], r["image_sha256"], r["reference_sha256"])
                               for r in (data.rows[i] for i in main))
    panels = {"main": main, "extra": extra}
    works = set()
    for name, ids in panels.items():
        pages, count, refs = PANELS[name]
        assert len({data.rows[i]["page"] for i in ids}) == pages
        assert len(ids) == len(set(ids)) == count
        assert sum(data.gold(i).total() for i in ids) == refs
        group = {data.rows[i]["work"] for i in ids}
        assert not group & works and len(group) == (8 if name == "main" else 50)
        works.update(group)
    ids = sum(data.man["supports"][OL][str(SEED)][:50], [])
    assert len({data.rows[i]["page"] for i in ids}) == 50
    assert not {data.rows[i]["work"] for i in ids} & works
    return panels


def header_memory(data, support, targets, hybrid):
    votes = retrieve(data, support, targets)
    if not hybrid:
        return votes
    # Reuse the frozen 500-step CNN+BiGRU reader for this exact support set.
    base = HEAD / str(SEED)
    training = load(base / "training.json")
    assert training["support"] == support
    assert training_set(data, support)[2] == training["used"]
    path = base / "bigru.pt"
    assert sha(path) == training["bigru"]["hash"]
    net = KeyNet().cuda()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    reader = read_headers(net.eval(), data, targets)
    assert reader.keys() == votes.keys()
    return {ij: tuple(.5 * a + .5 * b for a, b in zip(v, reader[ij])) for ij, v in votes.items()}


@torch.inference_mode()
def with_memory(model, data, targets, memory, shifted):
    model.eval()
    context = Context(model)
    single, multi = {}, {}
    for i in targets:
        single[i], multi[i] = [], []
        for (_, j, im, _), header in data.cache[i]:
            context.c, context.k = memory[i, j]
            views = []
            for s in SHIFT if shifted else (0,):
                image = np.pad(im, ((0, 0), (s, 0))) if s else im
                views.append([[conf, p, str(d), int(j), x-s, y, a]
                              for conf, p, d, x, y, a in predict_strip(model, image, header[None])
                              if x >= s])
            single[i].extend(views[0])
            if shifted:
                multi[i].extend(combine(views))
    return (single, multi) if shifted else (single,)


def freeze(out, arms, jobs):
    reference = configure()
    proto = load(HEAD / "protocol.json")
    assert proto["main"] == reference["manifest"] and proto["extra"] == reference["extra"]
    assert proto["steps"] == 500 and proto["arms"][proto["primary"]] == [.5, .5]
    for k, name in [("script", "acl_ol_header_fusion"), ("memory", "acl_ol_memory"),
                    ("model", "staff_full_header")]:
        assert proto[k] == sha(ROOT / f"tools/{name}.py")
    shifted = load(SHIFT_DIR / "protocol.json")
    assert shifted["script"] == sha(ROOT / "tools/acl_ol_shift_consensus.py")
    assert list(SHIFT) == shifted["offsets"]
    cfg = dict(evaluation=sha(Path(__file__)), reference=sha(REF / "selection.json"),
               panels=sha(ROOT / "tools/acl_ol_adapt_v2.py"), seed=SEED, arms=list(arms),
               jobs=[list(j) for j in jobs], metric="Event-F1", header=sha(HEAD / "protocol.json"),
               reader=sha(HEAD / str(SEED) / "bigru.pt"), views=sha(SHIFT_DIR / "protocol.json"),
               checkpoints={f"{arm}/{k}/{long}":sha(stage(arm, k, long) / "selected.pt")
                            for arm in arms for k, long in jobs})
    path = out / "protocol.json"
    if path.exists():
        assert load(path) == cfg, "Changed evaluation protocol"
    else:
        save(path, cfg)
        (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())


def sources(data, arm):
    src = stage(arm, 0)
    fold = data.man["folds"][OL]
    r = verify(src, arm, fold["train"]["480"], 1200)
    assert r["validation"] == fold["val"]
    p = load(src / "selected_validation.json")
    assert set(p) == set(fold["val"])
    f, t = max((score(data.rows, p, data.gold, c)[0]["event_f1"], c) for c in CUTS)
    assert (f, t) == (r["curve"][-1]["val_event_f1"], r["threshold"])
    return r


def record(data, panels, paths, name, base, totals, pages, keys, expected=None):
    for panel, path in paths.items():
        pred = load(path)
        assert set(pred) == set(panels[panel])
        t = base["threshold"]
        total, per_page = score(data.rows, pred, data.gold, t)
        if expected:
            assert total == expected["total"] and per_page == expected["pages"]
        empty = sum(not any(e[0] >= t for e in events) for events in pred.values())
        assert (len(per_page), len(pred), total["reference"]) == PANELS[panel]
        row = {**base, "setting": name, "panel": panel}
        identity = (base["arm"], base["steps"], base["shots"], panel, name)
        assert identity not in keys
        keys.add(identity)
        totals.append(dict(**row, **total, empty=empty, path=path.relative_to(ROOT).as_posix(),
                           sha256=sha(path)))
        pages.extend(dict(**row, page=k, **v) for k, v in per_page.items())
        print(base["arm"], base["shots"], base["steps"], name, panel,
              *(round(total[key + "_f1"], 3) for key in ["event", "pitch", "duration"]), flush=True)


def run(arms=ARMS, jobs=None, out=DEST / "eval", builder=build):
    if jobs is None:
        jobs = [(k, False) for k in [0] + SHOTS] + [(50, True)]
    freeze(out, arms, jobs)
    data = Data()
    panels = prepare(data)
    targets = panels["main"] + panels["extra"]
    src = {a: sources(data, a) for a in arms}
    totals, pages, keys = [], [], set()
    for k, long in jobs:
        ids = (sum(data.man["supports"][OL][str(SEED)][:k], []) if k
               else data.man["folds"][OL]["train"]["480"])
        steps = 720 if long else (120 if k else 0)
        case = "full" if long else (f"shot{k}" if k else "source")
        anchor = load(stage("grammar", k, long) / "result.json")
        memory = None
        for arm in arms:
            folder = stage(arm, k, long)
            r = verify(folder, arm, ids, steps, stage(arm, 0)) if k else src[arm]
            shared = ("train", "validation", "sample_stream", "batch", "lr", "updates", "locations", "staves")
            if arm.endswith("_sr"):
                # Source-rest ablations add the audited source-only rest labels.
                shared = tuple(key for key in shared if key != "locations")
            assert all(r[key] == anchor[key] for key in shared)
            model = builder(arm, SEED)
            state = torch.load(folder / "selected.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            assert state["threshold"] == r["threshold"] == src[arm]["threshold"]
            assert r["parameters"] == sum(p.numel() for p in model.parameters())
            info = dict(arm=arm, shots=k, steps=steps, seed=SEED, parameters=r["parameters"],
                        threshold=r["threshold"], support_systems=len(ids) if k else 0,
                        source_validation=src[arm]["curve"][-1]["val_event_f1"],
                        checkpoint=r["checkpoint"], sample_stream=r["sample_stream"])
            dest = out / arm / case
            log = dest / "hashes.json"
            hashes = load(log) if log.exists() else {}

            def add(name, paths, expected=None):
                for panel, path in paths.items():
                    digest = sha(path)
                    assert hashes.setdefault(f"{name}/{panel}", digest) == digest
                record(data, panels, paths, name, info, totals, pages, keys, expected)
                save(log, hashes)

            add("raw", {"main": folder / f"{OL}_predictions.json"}, r["results"][OL])
            if arm in SOURCES and not long:
                path = REF / arm / case / "predictions.json"
                prior = load(path.parent / "extra.json")
                assert prior["checkpoint"] == r["checkpoint"] and prior["predictions"] == sha(path)
                add("raw", {"extra": path}, prior)
            else:
                path = dest / "raw_extra.json"
                if not path.exists():
                    save(path, data.predict(model, panels["extra"]))
                add("raw", {"extra": path})
            # Existing source-only VSM for zero shot and same-support VSM for
            # low budgets. The long configuration uses the frozen HVSM reader.
            names = (["hvsm", "hvsm4"] if long else ["vsm", "vsm4"] if k == 0 else ["vsm"])
            paths = {n: {p: dest / f"{n}_{p}.json" for p in panels} for n in names}
            if not all(p.exists() for group in paths.values() for p in group.values()):
                if memory is None:
                    memory = header_memory(data, ids, targets, long)
                results = with_memory(model, data, targets, memory, len(names) > 1)
                for name, pred in zip(names, results):
                    for panel, path in paths[name].items():
                        save(path, {i:pred[i] for i in panels[panel]})
            for name in names:
                add(name, paths[name])
        csv_out(out / "scores.csv", totals)
        csv_out(out / "pages.csv", pages)
    expected = sum(3 if long or k == 0 else 2 for k, long in jobs) * len(arms)
    assert len(totals) == expected * 2 and len(pages) == expected * 60
    print("Verified", len(totals), "scores and", len(pages), "page records", flush=True)


if __name__ == "__main__":
    run()
