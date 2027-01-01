"""Train Divisi or its CNN control on the registered printed-score folds."""
import argparse
from collections import Counter
from unittest.mock import patch

import cv2
import torch
from filelock import FileLock

import acl_transfer as transfer
import eventnet_source_replay as replay
import eventnet_source_rest_fit as source_rests
from acl_cohorts import D, O, OL, DO, KO, load, save, sha
from divisi_smax import retrieve_smax
from evaluate_eventnet_dual import with_memory
from eventnet_rest_fit import support_labels
from run_eventnet_dual import DEST, build, stage, verify

TARGETS = (OL, DO, KO)
MANIFEST = D / "manifest.json"
PLAN = O / "acl_budget_01a2b129/plan.json"


def split(manifest, target):
    plan = load(PLAN)[target]
    fold = manifest["folds"][target]
    source = fold["train"]["480"]
    validation = fold["val"]
    support = sum(plan["groups"][:5], [])
    test = manifest["tests"][target]
    rows = manifest["rows"]
    all_ids = source + validation + support + test
    counts = Counter(rows[i]["dataset"] for i in source)
    assert len(set(all_ids)) == len(all_ids)
    assert sorted(counts.values()) == [160, 160, 160]
    assert all(rows[i]["dataset"] != target for i in source + validation)
    assert all(rows[i]["dataset"] == target for i in support + test)
    assert all(not rows[i]["test"] for i in source + validation + support)
    assert all(rows[i]["test"] for i in test)
    pages = {rows[i]["page"] for i in test}
    support_pages = {rows[i]["page"] for i in support}
    assert len(pages) == 10 and len(support_pages) == 5 and not pages & support_pages
    print(f"{target}: 480 source systems, {len(validation)} validation systems, "
          f"{len(support)} support systems on five pages, {len(test)} test systems on ten pages")
    return plan["seed"], source, validation, support, test


def check():
    manifest = load(MANIFEST)
    assert sha(O / "ten_per_dataset/manifest.json") == manifest["frozen"]
    assert sha(MANIFEST) == load(DEST / "supplement/manifest.json")["source"]
    for target in TARGETS:
        split(manifest, target)
    panel = load(O / "divisi_msu_bench/main10_locked_manifest.json")
    assert len({q["id"] for q in panel["questions"]}) == 11
    assert len({p["song_id"] for p in panel["page_units"]}) == 10
    print("MSU-Bench: 11 fixed questions on ten pages")


def train_source(data, folder, arm, seed, source, validation, labels):
    configuration = folder.parents[3] / "protocol.json"
    protocol = dict(manifest=sha(MANIFEST), plan=sha(PLAN), seed=seed, steps=1200,
                    precision=torch.get_float32_matmul_precision(),
                    rest_labels=sha(source_rests.BASE / "labels.json") if labels else None)
    if configuration.exists():
        if load(configuration) != protocol:
            raise ValueError(f"Incompatible source protocol in {configuration}")
    else:
        save(configuration, protocol)
    training = data.training

    def source_entries(ids):
        assert ids == source
        entries, headers = training(ids)
        if labels:
            entries = source_rests.augment(entries, labels)
        return entries, headers

    with patch.object(transfer, "build", build), patch.object(data, "training", source_entries):
        transfer.train(data, folder, arm, seed, source, validation, [], 1200)
    result = load(folder / "result.json")
    assert result["protocol_sha256"] == sha(configuration)
    assert result["train"] == source and result["validation"] == validation
    assert result["checkpoint"] == sha(folder / "selected.pt")
    assert result["arm"] == arm and result["seed"] == seed and result["selected"] == 1200
    return result


@torch.inference_mode()
def evaluate(data, target, arm, seed, folder, bank_ids, test, shots):
    state = torch.load(folder / "selected.pt", map_location="cpu", weights_only=True)
    model = build(arm, seed)
    model.load_state_dict(state["model"])
    data.prepare(test)
    memory = retrieve_smax(data, bank_ids, test)
    predictions = with_memory(model, data, test, memory, shifted=shots == 0)[-1]
    total, pages = transfer.score(data.rows, predictions, data.gold, state["threshold"])
    assert len(pages) == 10 and total["reference"] == transfer.TOTAL[target]
    save(folder / "fixed_predictions.json", predictions)
    save(folder / "fixed_scores.json", dict(total=total, pages=pages))
    print(f"{target} {arm}, {shots} shots: Event-F1 {total['event_f1']:.2f}")


def run(target, arm, msu_source):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest" if target == OL else "high")
    cv2.setNumThreads(1)
    data = transfer.Data()
    seed, source, val, support, test = split(data.man, target)
    if msu_source:
        folder = stage(arm, 0)
        train_source(data, folder, arm, seed, source, val, {})
        verify(folder, arm, source, 1200)
        return

    folder = DEST / "fixed_runs" / target / f"{seed}_480" / arm
    labels, extra = {}, {}
    if target == OL:
        labels = source_rests.additions(data, source)
        ids, extra, _ = support_labels(data.man, 5)
        assert ids == support and sum(map(len, extra.values())) == 46

    parent = folder / "source"
    train_source(data, parent, arm, seed, source, val, labels)
    evaluate(data, target, arm, seed, parent, source, test, 0)
    protocol = folder / "adaptation.json"
    config = dict(parent=sha(parent / "selected.pt"), support=support, steps=replay.STEPS,
                  target_rests=extra)
    if protocol.exists() and load(protocol) != config:
        raise ValueError(f"Incompatible adaptation protocol in {protocol}")
    save(protocol, config)
    adapted = folder / "mixed5"
    labels.update(extra)
    training = data.training

    def mixed_entries(ids):
        entries, headers = training(ids)
        if labels:
            entries = source_rests.augment(entries, labels)
        return entries, headers

    with patch.object(data, "training", mixed_entries):
        replay.fit(data, arm, 5, {0: source, 5: support}, sha(protocol),
                   origin=parent / "selected.pt", folder=adapted, target=target, seed=seed)
    evaluate(data, target, arm, seed, adapted, source if target == DO else support, test, 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Verify split files without training")
    action.add_argument("--target", choices=TARGETS, help="Run the fixed zero- and five-page protocol")
    action.add_argument("--msu-source", action="store_true", help="Prepare the original source for MSU-Bench")
    parser.add_argument("--arm", choices=("dual", "grammar"), default="dual")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    if args.check:
        check()
    else:
        with FileLock(str(DEST / "train_divisi.lock"), timeout=0):
            run(args.target or OL, args.arm, args.msu_source)
