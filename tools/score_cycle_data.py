"""Freeze ten score systems and cache training detections for the score-cycle pilot."""
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/score_cycle_ten"
SEED = 20261202


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def load(path):
    return path.read_text(encoding="utf-8-sig")


def relative(path):
    return path.relative_to(ROOT).as_posix()


def manifest():
    location = OUT / "split.json"
    if location.exists():
        return json.loads(load(location))
    rng = random.Random(SEED)
    rows = list(csv.DictReader(load(ROOT / "outputs/rebuttal_20261025/G0/evaluation_manifest.csv").splitlines()))
    test = []
    for domain in ["olimpic", "debussy"]:
        groups = defaultdict(list)
        for row in rows:
            if row["dataset"] == domain:
                groups[row["document_id"]].append(row)
        for group in rng.sample(sorted(groups), 5):
            row = rng.choice(groups[group])
            name = row["sample_id"]
            if domain == "olimpic":
                folder = next(ROOT.glob("outputs/public_olimpic_test50*_v2_1_sam2_box_positive/" + name))
                shapes = folder / "symbols/symbols_v2_1_shapes.json"
                baseline = ROOT / "outputs/rebuttal_20261025/B2/adapted/olimpic" / name / "rigor.musicxml"
                reference = baseline.with_name("reference.musicxml")
            else:
                folder = ROOT / "outputs/sam2_staff_aware_probe_support_filter" / name
                shapes = folder / "symbols/shapes.json"
                baseline = ROOT / "outputs/rebuttal_20261025/B3/variants/full" / name / "score.musicxml"
                reference = ROOT / row["gold"]
            image = ROOT / row["image"]
            assert all(p.is_file() for p in (shapes, baseline, reference, image))
            assert hashlib.sha256(image.read_bytes()).hexdigest() == row["image_sha256"]
            test.append(dict(name=name, domain=domain, group=group, image=relative(image),
                             shapes=relative(shapes), baseline=relative(baseline), reference=relative(reference),
                             image_sha256=row["image_sha256"]))
    source = ROOT / "data/ijcv_samples/olimpic-synthetic-train1000-flat"
    source_groups = defaultdict(list)
    for row in json.loads(load(source / "manifest.json"))["rows"]:
        group = row["source_path"].split("/")[1]
        if group not in {r["group"] for r in test}:
            source_groups[group].append(row["sample"])
    group_ids = sorted(source_groups)
    rng.shuffle(group_ids)
    cutoff = max(1, len(group_ids) // 6)
    splits = {"test": test}
    hashes = {row["image_sha256"] for row in test}
    for title, ids, count in [("validation", group_ids[:cutoff], 24), ("train", group_ids[cutoff:], 160)]:
        pool = [(group, name) for group in ids for name in source_groups[group]]
        rng.shuffle(pool)
        items = []
        for group, name in pool:
            image = source / (name + ".png")
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in hashes:
                continue
            hashes.add(digest)
            items.append(dict(group=group, name=name, image=relative(image), image_sha256=digest,
                              reference=relative(image.with_suffix(".musicxml"))))
            if len(items) == count:
                break
        assert len(items) == count
        splits[title] = items
    save(location, splits)
    return splits


def cache_training(test_control=False):
    from export_deim_predictions import load_deim_model, predict_with_metadata, load_class_names
    splits = manifest()
    folder = ROOT / ".local-tools/DEIM-main"
    config = folder / "configs/deim_dfine/deim_symbol_v2_all400_rule.yml"
    weights = ROOT / "outputs/v2_deim_continue400_epoch399_sample/best_stg1_epoch399_ap03967.pth"
    model = load_deim_model(folder, config, weights, "cuda")
    classes = load_class_names(None, "base")
    rows = splits["test"] if test_control else splits["train"] + splits["validation"]
    for i, row in enumerate(rows):
        dest = OUT / "detections" / (row["name"] + ".json")
        if not dest.exists():
            _, symbols, _ = predict_with_metadata(model, ROOT / row["image"], "cuda", 0.05, 0.5, 3500,
                                                   classes, inference_mode="auto", resize_mode="auto")
            save(dest, symbols)
        if i % 20 == 0:
            print("detections", i + 1, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-control", action="store_true")
    cache_training(parser.parse_args().test_control)
