"""Apply the existing four offsets to the frozen 5-page checkpoints.

This is a post-hoc inference control. The original endpoints are left intact.
Both adaptation regimes, all five networks and both splits are mandatory.
The unshifted view is a cross-check, never a new single-view measurement.
"""
from collections import Counter, defaultdict
from pathlib import Path
import platform
import time

import cv2
import torch

from acl_cohorts import ROOT, load, save, sha, validate
from acl_ol_shift_consensus import SHIFT
from eventnet_replay_dev import (
    DEST, MODELS, SEED, PANELS, freeze, weight, model, rp, sc, fresh, COUNTS,
)
from summarize_eventnet_dual import (
    EVENT, TEST, index, numbers, total, metrics, rows, write,
)

OUT = DEST / "five_views"
PANELS_ALL = (*PANELS, *TEST)
REGIMES = ("mixed", "target")
THRESHOLD = 0.25


def original_pages():
    """Get previously scored counts for offset zero without rerunning adaptation."""
    previous = rows(DEST / "replay_dev/pages.csv", 3750)
    previous += [dict(r, mode="mixed") for r in rows(DEST / "replay_controls/pages.csv", 8140)
                 if r["shots"] == "5"]
    previous += [dict(r, mode="target") for r in rows(DEST / "sequence/matched/pages.csv", 24420)
                 if r["setting"] == "5_120_vsm"]
    assert len(previous) == 7820
    return index(previous, "panel", "arm", "mode", "page")


def lock_protocol(data):
    dev, support, tag = freeze(data)
    assert list(SHIFT) == [0, 49, 98, 147]
    panels = dict(dev)
    source = rp.members()
    panels.update({p: [r for r in source if r["panel"] == p] for p in TEST})
    examples = [r for pp in panels.values() for r in pp]
    assert len(examples) == len({r["id"] for r in examples}) == 2931
    assert len({r["page"] for r in examples}) == 782
    assert len({r["work"] for r in examples}) == 200
    assert len(support) == 14 and len({data.rows[i]["work"] for i in support}) == 5
    assert not {data.rows[i]["work"] for i in support} & {r["work"] for r in examples}
    old = load(DEST / "replay_dev/protocol.json")
    assert tag == sha(DEST / "replay_dev/protocol.json")
    parents = {}
    for name in ("replay_dev", "replay_controls", "sequence/matched"):
        base = DEST / name
        marker = load(base / "complete.json")
        for item in ("scores", "pages"):
            assert marker[item] == sha(base / (item + ".csv"))
        parents[name] = sha(base / "complete.json")
    cfg = dict(
        driver=sha(Path(__file__)), dev=tag, parents=parents, seed=SEED,
        support=support, models=MODELS, modes=list(REGIMES), threshold=THRESHOLD,
        support_pages=5, adaptation_steps=120, additional_training_steps=0,
        views=list(SHIFT), checkpoints=old["checkpoints"], panels=list(PANELS_ALL),
        code={f: sha(ROOT / "tools" / (f + ".py")) for f in (
            "eventnet_replay_dev", "eventnet_replay_controls", "eventnet_source_replay",
            "acl_ol_shift_consensus", "evaluate_eventnet_dual", "eventnet_dual",
            "eventnet_attribute_swap", "eventnet_dual_control", "score_eventnet_budgets",
        )},
        primary="Mixed dual minus mixed CNN Event-F1 with four shifted views, fixed 10 pages.",
        secondary="Same comparison over 407 test pages and 375 dev pages separately. "
                  "Compare mean, swapped, direct replacement, target-only, single view and zero support.",
        selection="Exploratory. Evaluate all fixed cells once. No threshold or view selection.",
        cache="The unshifted output is checked against the old single-view counts at every page.",
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), python=platform.python_version(),
        precision=torch.get_float32_matmul_precision(), opencv=cv2.__version__,
    )
    target = OUT / "protocol.json"
    if target.exists():
        assert load(target) == cfg, "Five-page protocol changed"
    else:
        save(target, cfg)
    return panels, support, sha(target)


def cell(data, ids, group, bank, name, regime, arm, prior, protocol):
    key = dict(panel=name, arm=arm, mode=regime)
    path = OUT / name / regime / (arm + ".json")
    meta = path.with_suffix(".counts.json")
    origin = weight(arm, regime)
    ident = dict(protocol=protocol, checkpoint=sha(origin), **key)
    if not meta.exists():
        net = model(arm, SEED)
        state = torch.load(origin, map_location="cpu", weights_only=True)
        assert state["threshold"] == THRESHOLD and state["step"] == 120
        net.load_state_dict(state["model"])
        single, multi = rp.with_memory(net, data, ids, bank, True)
        del net
        assert single.keys() == multi.keys() == group.keys()
        # Include low confidence votes inside the original fusion algorithm.
        # Apply the inherited threshold only to its output.
        output = {i: [e for e in notes if e[0] >= THRESHOLD] for i, notes in multi.items()}
        _, first = rp.score(group, single, data.gold, THRESHOLD)
        drift = {pg: numbers(v, EVENT) for pg, v in first.items()
                 if numbers(v, EVENT) != numbers(prior[name, arm, regime, pg], EVENT)}
        details, issues = fresh(output, THRESHOLD, group)
        if issues:
            save(path.with_suffix(".errors.json"), issues)
            raise RuntimeError(f"LMX scoring failed for {name}, {regime}, {arm}: {issues[:3]}")
        counts = defaultdict(Counter)
        for i, values in details.items():
            counts[group[i]["page"]].update(values)
        counts = {pg: numbers(v, COUNTS) for pg, v in counts.items()}
        _, gold = rp.score(group, output, data.gold, THRESHOLD)
        assert gold.keys() == counts.keys() == first.keys()
        assert all(numbers(gold[pg], EVENT) == numbers(v, EVENT) for pg, v in counts.items())
        save(path, output)
        save(meta, dict(**ident, predictions=sha(path), counts=counts, offset_zero_differences=drift))
    record = load(meta)
    assert all(record[k] == v for k, v in ident.items()) and record["predictions"] == sha(path)
    counts = record["counts"]
    assert counts.keys() == {r["page"] for r in group.values()}
    for pg, values in counts.items():
        ref = prior[name, arm, regime, pg]
        assert all(values[f] == int(ref[f]) for f in ("reference", "inputs", "tokens"))
    c = total(counts.values(), COUNTS)
    assert c["inputs"] == len(ids)
    return (dict(**key, checkpoint=ident["checkpoint"], predictions=record["predictions"],
                 page_drift=len(record["offset_zero_differences"]), pages=len(counts), **c, **metrics(c)),
            [dict(**key, page=pg, **v, **metrics(v)) for pg, v in counts.items()])


@torch.inference_mode()
def run():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    cv2.setNumThreads(1)
    rp.setup()
    data = rp.Data()
    panels, support, protocol = lock_protocol(data)
    prior = original_pages()
    scores, pages = [], []
    prepared = {}
    for name in PANELS_ALL:
        if name == "main":
            prepared = rp.prepare(data)
        group = {r["id"]: r for r in panels[name]}
        for i, r in group.items():
            validate(r)
            sc.R[i] = r
            assert sha((ROOT / r["reference"]).with_suffix(".lmx")) == r["lmx_sha256"]
        ids = prepared.get(name) or rp.cache(data, list(group.values()))
        assert set(ids) == group.keys()
        bank = rp.header_memory(data, support, ids, False)
        print("Prepared", name, len(group), "systems", flush=True)
        for regime in REGIMES:
            for arm in MODELS:
                t = time.monotonic()
                score, block = cell(data, ids, group, bank, name, regime, arm, prior, protocol)
                scores.append(score)
                pages.extend(block)
                write(OUT / "scores.csv", scores)
                write(OUT / "pages.csv", pages)
                print(len(scores), "/ 70", name, regime, arm, round(score["event_f1"], 4),
                      "SER", round(score["ser"], 4), "drift", score["page_drift"],
                      "seconds", round(time.monotonic() - t, 2), flush=True)
        for i in ids:
            data.cache.pop(i)
    assert len(scores) == 70 and len(pages) == 7820
    assert index(pages, "panel", "arm", "mode", "page").keys() == prior.keys()
    save(OUT / "complete.json", dict(protocol=protocol, scores=sha(OUT / "scores.csv"),
                                    pages=sha(OUT / "pages.csv")))


if __name__ == "__main__":
    run()
