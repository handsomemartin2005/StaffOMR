"""Evaluate three further fixed panels, without any additional training.

FP-GrandStaff uses the leave-GrandStaff-out checkpoint. The other two panels
use the same four-print-domain model as the handwriting transfer evaluation,
with standard print preprocessing. DeepScoresV2 measures point localization.
"""
from collections import Counter
from pathlib import Path

import cv2
import torch

from acl_cohorts import GS, MU, ROOT, O, load, pixels, save, sha, validate
from acl_transfer import Data, counts, token, metrics
from eventnet_dual_control import build
from eventnet_dual_domains import CONFIG, OUT, ARMS, source
from evaluate_eventnet_dual import csv_out
from score_folds import krn, kern_events
from staff_query_data import strips
from staff_query_model import predict_strip

SYMBOLS = "DeepScoresV2"
ADDITIONAL = {"FP-GrandStaff": GS, "Polish Scores": MU, SYMBOLS: MU}
DEST = OUT / "fixed"


def locate(points, boxes):
    """Maximum bipartite matching. A prediction can hit one visible notehead."""
    links = [[j for j, (left, top, right, bottom) in enumerate(boxes)
              if left <= x <= right and top <= y <= bottom] for x, y in points]
    owner = {}

    def augment(i, seen):
        for j in links[i]:
            if j not in seen:
                seen.add(j)
                if j not in owner or augment(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    for i in range(len(points)):
        augment(i, set())
    return Counter(predicted=len(points), reference=len(boxes), matches=len(owner))


def compare(item, notes):
    if item["format"] == "symbols":
        boxes = [r["bbox"] for r in load(ROOT / item["reference"]) if r["label"].startswith("notehead")]
        return locate([(x, y) for p, _, x, y in notes if p != "R"], boxes)
    assert item["format"] == "ekern"
    text = (ROOT / item["reference"]).read_text(encoding="utf-8-sig")
    gold, hidden = kern_events(krn(text))
    assert all(p != "unresolved" and d >= 0 for p, d in gold)
    out = counts(Counter(token(p, d) for p, d, _, _ in notes), gold)
    out["hidden"] = hidden
    return out


def measure(counter):
    if "hidden" in counter:
        return dict(metric="event_f1", hidden=counter["hidden"], **metrics(counter))
    total = counter["reference"] + counter["predicted"]
    return dict(metric="notehead_center_f1", reference=counter["reference"], predicted=counter["predicted"],
                matches=counter["matches"], center_f1=200 * counter["matches"] / total)


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    cfg = load(CONFIG)
    assert cfg["opencv"] == cv2.__version__ and cfg["precision"] == torch.get_float32_matmul_precision()
    assert all(sha(ROOT / "tools" / (name+".py")) == h for name, h in cfg["code"].items())
    manifest = O / "ten_per_dataset/manifest.json"
    assert sha(manifest) == cfg["fixed"]
    data = Data()
    keys = []
    for name, domain in ADDITIONAL.items():
        seed = cfg["selected"][domain]["seed"]
        for arm in ARMS:
            model = source(domain, arm, seed)
            r = load(model / "result.json")
            assert sha(model / "selected.pt") == r["checkpoint"] and r["selected"] == 1200
            assert r["protocol_sha256"] == sha(model.parents[3] / "protocol.json")
            keys.append(dict(dataset=name, domain=domain, arm=arm, seed=seed, threshold=r["threshold"],
                             checkpoint=r["checkpoint"], stream=r["sample_stream"]))
    lock = dict(code=sha(Path(__file__)), domains=sha(CONFIG), eKern=sha(O/"external_comparison_v1/score.py"),
                normalizer=sha(ROOT/"tools/rebuttal_metrics.py"), models=keys, inputs=sha(manifest),
                rule="non-rest center inside notehead rectangle, maximum one-to-one matching",
                target_data="no fine-tuning, source-only threshold, raw print preprocessing")
    path = DEST / "protocol.json"
    if path.exists():
        assert load(path) == lock
    else:
        save(path, lock)
    results, pages = [], []
    for name, domain in ADDITIONAL.items():
        rows = [p for p in load(manifest)["pages"] if p["dataset"] == name]
        assert len(rows) == 10 and all(len(p["items"]) == 1 for p in rows)
        fold = data.man["folds"][domain]
        seen = {data.rows[i]["pixels"] for i in fold["train"]["480"] + fold["val"]}
        images, items, vectors = {}, {}, {}
        for r in rows:
            item = r["items"][0]
            validate(item)
            im = ROOT / item["image"]
            assert pixels(im) not in seen
            pic = strips(im, True, False, True)
            items[r["page"]] = item
            images[r["page"]] = pic
            vectors[r["page"]] = data.enc([a for a, _ in pic]) if pic else []
        runs = [s for s in keys if s["dataset"] == name]
        assert len({r["stream"] for r in runs}) == 1
        for r in runs:
            dst = DEST / name / (r["arm"] + ".json")
            if not dst.exists():
                root = source(domain, r["arm"], r["seed"])
                net = build(r["arm"], r["seed"])
                ck = torch.load(root / "selected.pt", map_location="cpu", weights_only=True)
                assert ck["threshold"] == r["threshold"]
                net.load_state_dict(ck["model"])
                net.eval()
                predictions = {}
                for page, pic in images.items():
                    notes = []
                    for (block, (left, mid, scale, warp)), vec in zip(pic, vectors[page], strict=True):
                        assert warp is None
                        for c, p, d, x, y, _ in predict_strip(net, block, vec[None]):
                            if c >= r["threshold"]:
                                notes.append([p, str(d), left+x/scale, mid+(y-64)/scale])
                    predictions[page] = notes
                save(dst, dict(protocol=sha(path), model=r, notes=predictions))
            record = load(dst)
            assert record["protocol"] == sha(path) and record["model"] == r
            assert record["notes"].keys() == items.keys()
            counts_total = Counter()
            for page, notes in record["notes"].items():
                c = compare(items[page], notes)
                counts_total.update(c)
                pages.append(dict(**r, page=page, staves=len(images[page]), **measure(c)))
            summary = measure(counts_total)
            results.append(dict(**r, pages=10, empty=sum(not x for x in record["notes"].values()),
                                sha256=sha(dst), **summary))
            print(name, r["arm"], summary, flush=True)
    assert len(results) == 12 and len(pages) == 120
    for filename, table in [("scores", results), ("pages", pages)]:
        columns = dict.fromkeys(k for row in table for k in row)
        csv_out(DEST / (filename+".csv"), [{**columns, **r} for r in table])
    save(DEST / "complete.json", dict(protocol=sha(path), scores=sha(DEST/"scores.csv"),
                                     pages=sha(DEST/"pages.csv")))


if __name__ == "__main__":
    run()
