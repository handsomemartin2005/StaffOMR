"""Verify the paired data, budget, checkpoints and event predictions, without fitting."""
import ast
from collections import Counter, defaultdict
import csv
from pathlib import Path

import cv2
import torch

from acl_cohorts import D, O, OL, ROOT, SHOTS, load, save, sha
from eventnet_dual_control import SharedReadout
from eventnet_dual import DualEventNet
from eventnet_dual_panels import ARMS, BASE, CASES, SEED, SPEC, rows
from eventnet_modern import replace_visual_stem
from evaluate_eventnet_dual import HEAD, csv_out
from run_eventnet_dual import DEST, REF, SOURCES, configure, stage, verify
from staff_query_model import EventNet


def costs():
    """Count registered conv/linear/matmul operations for one synthetic tile."""
    from torch.utils.flop_counter import FlopCounterMode
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    x, header = torch.rand(1, 1, 128, 256), torch.rand(1, 8, 384)
    idx = torch.tensor([[0, 16, 4*n] for n in range(16)])
    results = {}
    for arm in ARMS:
        if arm in ("dual", "shared"):
            model = (DualEventNet if arm == "dual" else SharedReadout)()
        else:
            model = EventNet(phase_film=True, sparse_events=True, pitch_grammar=True, aligned_native=True)
            if arm == "grammar_modern":
                model = replace_visual_stem(model)
        model.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as meter:
            heat, _, grid, detail = model(x, header, True, native=x)
            model.event_attributes(grid, idx, detail)
        assert tuple(heat.shape) == (1, 32, 64)
        n = sum(p.numel() for p in model.parameters())
        assert n == load(stage(arm, 0) / "result.json")["parameters"]
        results[arm] = dict(parameters=n, registered_flops=meter.get_total_flops(),
                            ops={str(k):v for k, v in meter.get_flop_counts()["Global"].items()})
    assert results["dual"]["parameters"] == results["shared"]["parameters"]
    return results


def driver_check():
    old = REF / "snapshot/acl_transfer.py"
    new = ROOT / "tools/acl_transfer.py"
    for base in SOURCES.values():
        prior = load(base / "protocol.json")
        assert sha(old) == prior["transfer"]
        assert sha(ROOT / "tools/staff_query_model.py") == prior["staff_model"]
        assert sha(ROOT / "tools/eventnet_modern.py") == prior["model"]

    def body(p):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        return [ast.dump(node) for node in tree.body
                if not (isinstance(node, ast.ImportFrom) and node.module == "eventnet_modern")
                and not (isinstance(node, ast.FunctionDef) and node.name == "build")]

    assert body(old) == body(new)
    for rel, expected in load(D / "runs/protocol.json")["code"].items():
        if Path(rel).name != "acl_transfer.py":
            assert sha(ROOT / rel) == expected
    return dict(pilot=sha(old), current=sha(new), identical_except_factory_and_import=True)


def training_check(m):
    prior = configure()
    assert prior["precision"] == "highest"
    fold = m["folds"][OL]
    targets = [r for r in rows() if r["panel"] != "dev30"]
    assert len(targets) == 1493
    assert not load(SPEC)["potential_overlap"]
    assert {r["id"] for r in targets if r["panel"] == "main"} == set(m["tests"][OL])
    src = fold["train"]["480"]
    assert len(fold["val"]) == 19
    domain = Counter(m["rows"][i]["dataset"] for i in src)
    assert domain == {"GrandStaff-LMX":160, "Kozeluh":160, "DoReMi":160}
    for i in src + fold["val"]:
        assert m["rows"][i]["dataset"] != OL
    units = m["supports"][OL][str(SEED)]
    assert len(units) == len(set(m["rows"][i]["page"] for i in sum(units, []))) == 50
    support_works = {m["rows"][i]["work"] for i in sum(units, [])}
    assert not support_works & {r["work"] for r in rows()}
    assert len(support_works) == 50
    full_library = (ROOT / ".local-tools/olimpic-1.0-synthetic/samples.train.txt").read_text().splitlines()
    for g in units:
        page = m["rows"][g[0]]["page"]
        prefix = ".local-tools/olimpic-1.0-synthetic/"
        assert {m["rows"][i]["image"] for i in g} == {
            prefix + name + ".png" for name in full_library if name.rsplit("-s", 1)[0] == page}
    train_rows = []
    for k, steps in [(0, 0)] + [(k, 120) for k in SHOTS] + [(50, 720)]:
        ids = sum(units[:k], []) if k else src
        anchor = None
        for arm in ARMS:
            folder = stage(arm, k, steps == 720)
            a = verify(folder, arm, ids, steps or 1200, stage(arm, 0) if k else None)
            assert a["threshold"] == .25
            match = [a[x] for x in ("sample_stream", "locations", "staves", "lr", "batch",
                                     "updates", "validation", "train", "targets")]
            if anchor is None:
                anchor = match
            assert anchor == match
            assert a["validation"] == ([] if k else fold["val"])
            if arm not in SOURCES or steps == 720:
                protocol = folder.parents[3]
                info = load(protocol / "protocol.json")
                assert info["precision"] == "highest" and info["manifest"] == sha(D / "manifest.json")
                for py, h in info["code"].items():
                    assert sha(protocol / "snapshot" / py) == h == sha(ROOT / "tools" / py)
            train_rows.append(dict(arm=arm, shots=k, steps=steps, inputs=len(ids),
                                   source=not k, updates=a["updates"], lr=a["lr"],
                                   batch=a["batch"], parameters=a["parameters"], locations=a["locations"],
                                   staves=a["staves"], sample_stream=a["sample_stream"], seconds=a["seconds"],
                                   threshold=a["threshold"], checkpoint=a["checkpoint"],
                                   source_validation=a["curve"][-1].get("val_event_f1"),
                                   path=folder.relative_to(ROOT).as_posix()))
    csv_out(DEST / "training.csv", train_rows)
    return train_rows


def budget(m):
    budget = load(D / "zeus_replication/budget_audit.json")
    index = ROOT / budget["train_list"]
    options = ROOT / budget["options"]
    assert sha(index) == budget["train_sha256"] and sha(options) == budget["options_sha256"]
    entries = index.read_text().splitlines()
    assert len(set(entries)) == len(entries) == budget["grandstaff_images"] == 41598
    assert load(options)["train"] == "data/grandstaff-lmx-train"
    assert load(options)["max_predict_length"] == 700
    assert load(BASE / "zeus/protocol.json")["model_options"] == sha(options)
    reader = load(HEAD / str(SEED) / "training.json")
    assert reader["bigru"]["hash"] == sha(HEAD / str(SEED) / "bigru.pt")
    assert load(HEAD / "protocol.json")["steps"] == 500
    sizes = {}
    for label, (k, steps) in CASES.items():
        s = sum(m["supports"][OL][str(SEED)][:k], [])
        source = (D / "ol_adapt_v2/zeus720" / str(SEED) if steps == 720 else
                  D / "zeus" / OL / (f"{SEED}_{k}" if k else "zero"))
        r = load(source / "result.json")
        assert r["support"] == s and r.get("steps", r.get("updates")) == steps
        assert r["weights"] == sha(source / "readout.npz") == load(BASE / "zeus/protocol.json")["weights"][label]
        if steps == 720:
            assert s == reader["support"]
        sizes[label] = dict(support=len(s), eventnet=480 + len(s), zeus=len(entries) + len(s),
                            percent=100 * (480 + len(s)) / (len(entries) + len(s)))
    return dict(source_list=sha(index), reader_crops=len(reader["used"]), reader_steps=500,
                reader_parameters=reader["bigru"]["parameters"], sizes=sizes)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate_views(training):
    lookup = {(r["arm"], r["shots"], r["steps"]): r for r in training}
    grouped = defaultdict(dict)
    for folder in ("eval", "control", "supplement/eventnet"):
        records = csv_rows(DEST / folder / "scores.csv")
        assert len(records) == {"eval":96, "control":32, "supplement/eventnet":96}[folder]
        for r in records:
            panel, arm = r["panel"], r["arm"]
            name = r["setting"]
            if "case" in r:
                k, steps = CASES[r["case"]]
                result = load((ROOT / r["path"]).parent / "result.json")
                assert result["protocol"] == sha(DEST / folder / "protocol.json")
                assert result["hashes"][name] == r["sha256"]
                assert result["checkpoint"] == lookup[arm, k, steps]["checkpoint"]
            else:
                k, steps = int(r["shots"]), int(r["steps"])
                info = lookup[arm, k, steps]
                assert info["checkpoint"] == r["checkpoint"]
                assert info["sample_stream"] == r["sample_stream"]
                assert int(r["seed"]) == SEED
            assert sha(ROOT / r["path"]) == r["sha256"]
            assert float(r["threshold"]) == .25
            key = (panel, arm, k, steps)
            assert name not in grouped[key]
            grouped[key][name] = r
    report = []
    for (panel, arm, k, steps), group in grouped.items():
        mem = "hvsm" if steps == 720 else "vsm"
        assert set(group) == ({"raw", mem} if steps == 120 else {"raw", mem, mem+"4"})
        raw, adjusted = [load(ROOT / group[key]["path"]) for key in ("raw", mem)]
        assert raw.keys() == adjusted.keys()
        same = changed = 0
        for i in raw:
            a, b = [[e for e in v[i] if e[0] >= .25] for v in (raw, adjusted)]
            assert len(a) == len(b)
            for p, q in zip(a, b):
                # Confidence, duration, staff, x, y, rest, type, dots, ratio, grace.
                assert (p[0], p[2:6], p[6][:4], p[6][6:]) == (q[0], q[2:6], q[6][:4], q[6][6:])
                same += 1
                changed += int(p[1] != q[1])
        assert same == int(group["raw"]["predicted"]) == int(group[mem]["predicted"])
        report.append(dict(panel=panel, arm=arm, shots=k, steps=steps, inputs=len(raw),
                           paired_candidates=same, changed_written_pitch=changed))
    assert len(report) == 92
    csv_out(DEST / "memory_audit.csv", report)
    return dict(groups=len(report), candidates=sum(r["paired_candidates"] for r in report),
                changed_written_pitch=sum(r["changed_written_pitch"] for r in report))


def main():
    m = load(D / "manifest.json")
    assert m["frozen"] == sha(O / "ten_per_dataset/manifest.json")
    training = training_check(m)
    data = dict(code=sha(Path(__file__)), manifest=sha(SPEC), drivers=driver_check(),
                checkpoints=len(training), budget=budget(m), opencv=cv2.__version__,
                synthetic_tile_cost=costs())
    print(data, flush=True)
    if len(csv_rows(BASE / "eventnet/scores.csv")) == 96:
        data["single_view"] = validate_views(training)
        print(data["single_view"], flush=True)
        save(DEST / "audit.json", data)
    else:
        print("Waiting for the remaining panels before checking the single-view pairs")


if __name__ == "__main__":
    main()
