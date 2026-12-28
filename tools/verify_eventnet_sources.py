"""Verify local, frozen prediction files down to their per-system counts.

Only requires standard Python. Intended for the original workspace. The
portable bundle can verify page and work counts without the private inputs.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path

from summarize_eventnet_dual import (DATA, EVENT, ENDPOINT, RAW, TEST, SHOTS, load,
                                     index, numbers, rows, sha, total, write)

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"


def check_olimpic():
    base = DATA / "supplement"
    scored = base / "scored"
    path = scored / "protocol.json"
    config = load(path)
    spec = load(base / "manifest.json")
    assert config["manifest"] == sha(base / "manifest.json") == load(DATA / "audit.json")["manifest"]
    assert not spec["potential_overlap"]
    for name, digest in config["code"].items():
        assert sha(scored / name) == digest
    for name, digest in load(base / "eventnet/protocol.json")["models"].items():
        assert sha(TOOLS / (name+".py")) == digest
    assert load(base / "zeus/protocol.json")["panels"] == config["manifest"]
    members = defaultdict(dict)
    ref_counts = {}
    for r in spec["rows"]:
        members[r["panel"]][r["id"]] = r["page"]
        for src in ("image", "reference"):
            assert sha(ROOT/r[src]) == r[src+"_sha256"]
        assert sha((ROOT/r["reference"]).with_suffix(".lmx")) == r["lmx_sha256"]
    assert sum(map(len, members.values())) == 1609
    assert set(members) == {*TEST, "dev30"}
    keys = ("panel", "case", "arm", "setting")
    page_table = index(rows(scored/"pages.csv", 29540), *keys, "page")
    sources, problems = [], []
    for row in rows(scored/"scores.csv", 210):
        key = tuple(row[k] for k in keys)
        panel, case, arm, method = key
        if panel == "test":
            continue
        file = scored.joinpath(*key).with_suffix(".json")
        obj = load(file)
        signature = obj["source"]
        assert signature["protocol"] == sha(path)
        assert signature["sha256"] == sha(ROOT/signature["file"])
        assert obj["systems"].keys() == members[panel].keys()
        assert total(obj["systems"].values()) == numbers(row) == numbers(obj["results"])
        pages = defaultdict(Counter)
        for i, item in obj["systems"].items():
            assert item["inputs"] == 1
            c = item["reference"], item["tokens"]
            assert ref_counts.setdefault(i, c) == c
            pages[members[panel][i]].update(numbers(item))
        for page, counts in pages.items():
            assert counts == numbers(page_table[*key, page])
        problems.extend([[*key, *failure] for failure in obj["failures"]])
        sources.append(dict(**dict(zip(keys,key)), systems=len(obj["systems"]),
                            predictions=signature["sha256"], scored=sha(file)))
    assert sorted(problems) == sorted(load(scored/"failures.json"))
    assert len(sources) == 175 and sum(r["systems"] for r in sources) == 56315
    write(DATA/"source_checks.csv", sources)
    print("Verified 175 original prediction / score pairs, 56,315 per-system records, 1,609 distinct inputs.")


def check_fixed():
    dest = DATA/"domains"
    cfg = load(dest/"protocol.json")
    assert cfg["fixed"] == sha(ROOT/"outputs/ten_per_dataset/manifest.json")
    assert cfg["imported_ol"] == sha(DATA/"training.csv")
    assert all(sha(TOOLS/(k+".py")) == h for k,h in cfg["code"].items())
    fixed = load(dest/"fixed/protocol.json")
    assert fixed["code"] == sha(TOOLS/"eventnet_dual_fixed.py")
    assert fixed["domains"] == sha(dest/"protocol.json") and fixed["inputs"] == cfg["fixed"]
    runs = index(rows(DATA/"training.csv", 28), "arm", "shots", "steps")
    for key, item in runs.items():
        folder = ROOT / item["path"]
        assert sha(folder/"selected.pt") == item["checkpoint"]
        assert load(folder/"result.json")["sample_stream"] == item["sample_stream"]
    ol_raw = index([r for r in rows(DATA/"budgets.csv") if
                    r["shots"]=="0" and r["setting"]=="raw" and r["panel"]=="main"], "arm")
    folds = index(rows(dest/"scores.csv", 24), "dataset", "arm")
    for (name, arm), row in folds.items():
        if name=="OLiMPiC":
            folder = ROOT / runs[arm, "0", "0"]["path"]
            assert numbers(row, EVENT)==numbers(ol_raw[arm,], EVENT)
        else:
            domain = "MUSCIMA++" if name=="Debussy" else name
            base = DATA.parent/"runs" if arm=="grammar" else dest
            folder = base / domain / (row["seed"]+"_480") / arm / "source"
        assert sha(folder/"selected.pt") == row["checkpoint"]
        assert sha(folder/(name+"_predictions.json")) == row["predictions"]
    for row in rows(dest/"fixed/scores.csv", 12):
        assert sha(dest/"fixed"/row["dataset"]/(row["arm"]+".json")) == row["sha256"]
        ref = folds[row["domain"], row["arm"]]
        assert row["checkpoint"] == ref["checkpoint"] and row["threshold"] == ref["threshold"]
    print("Verified 28 OLiMPiC checkpoints, 36 fixed panel predictions and source-checkpoint links.")


def check_dev():
    base = DATA/"rhythm_dev"
    cfg = load(base/"directions.json")
    spec = load(base/"development.json")
    last = load(base/"dev120/manifest.json")
    assert cfg["development"] == sha(base/"development.json") == last["dev"]
    assert cfg["last"] == sha(base/"dev120/manifest.json")
    assert cfg["code"] == last["decision"] == sha(TOOLS/"diagnose_eventnet_rhythm.py")
    assert last["checkpoint"] == sha(base/"rhythm.pt") == load(base/"fit.json")["checkpoint"]
    assert last["rhythm"] == sha(base/"rhythm_protocol.json")
    assert load(base/"groups_protocol.json")["code"] == sha(TOOLS/"eventnet_rhythm_groups.py")
    unique = set()
    for panel, items in [("dev30",spec["dev30"]), ("dev70",spec["dev70"]), ("dev120",last["rows"])]:
        for r in items:
            assert r["id"] not in unique
            unique.add(r["id"])
            assert sha(ROOT/r["image"]) == r["image_sha256"]
            assert sha(ROOT/r["reference"]) == r["reference_sha256"]
        for arm in ("dual","shared"):
            root = base / panel / arm
            original = DATA/"supplement/eventnet/dev30/fifty"/arm if panel=="dev30" else root
            edits = load(root/"edits.json")
            assert edits["source"] == sha(original/"hvsm4.json")
            assert edits["model"] == last["checkpoint"]
            if (root/"rhythm.json").exists():
                assert edits["result"] == sha(root/"rhythm.json")
    assert len(unique) == 1438
    print("Verified 1,438 development inputs and six frozen edit logs.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--olimpic-only", action="store_true")
    args = parser.parse_args()
    check_olimpic()
    check_dev()
    if not args.olimpic_only:
        check_fixed()
