"""Prepare only OLiMPiC development data for a post-study rhythm experiment.

Reuse the 30 previous development pages. The other set contains every system
of every *other* development work. Neither group is in the 407-page test.
"""
from pathlib import Path

import cv2
import torch

from acl_cohorts import D, OL, ROOT, T, load, pixels, save, sha
from acl_transfer import Data
from evaluate_eventnet_dual import header_memory, with_memory
from eventnet_dual_control import build
from eventnet_dual_panels import BASE, CORPUS, SEED, SPEC, rows
from eventnet_dual_supplement import cache, setup
from run_eventnet_dual import DEST, stage, verify

OUT = DEST / "rhythm_dev"
DEV = OUT / "development.json"
MODELS = ("dual", "shared")


def prepare():
    from check_works import signatures
    original = load(D / "manifest.json")
    frozen = rows()
    known = [r for r in frozen if r["panel"] == "dev30"]
    seen = {r["work"] for r in known}
    test = {r["work"] for r in frozen if r["panel"] != "dev30"}
    support = sum(original["supports"][OL][str(SEED)], [])
    fold = original["folds"][OL]
    train = fold["train"]["480"] + fold["val"] + support
    forbidden = {original["rows"][i]["work"] for i in support}
    titles, passages, images = {}, set(), set()
    for i in train:
        r = original["rows"][i]
        a, b = signatures(r)
        titles.update({x:i for x in a})
        passages.update(b)
        images.add(r["pixels"])
    dev = CORPUS / "samples.dev.txt"
    all_ids = dev.read_text().split()
    assert len(all_ids) == len(set(all_ids)) == 1438
    assert {r["image"] for r in known} <= {
        (CORPUS / (i + ".png")).relative_to(ROOT).as_posix() for i in all_ids}
    new, reviewed = [], []
    for stem in all_ids:
        work = stem.split("/")[1]
        assert work not in forbidden | test
        if work in seen:
            continue
        im = CORPUS / (stem + ".png")
        xml = CORPUS / (stem + ".musicxml")
        r = dict(id=stem.replace("/", "_"), work=work, page=stem.rsplit("-s", 1)[0],
                 panel="dev70", dataset=OL, test=True, image=im.relative_to(ROOT).as_posix(),
                 reference=xml.relative_to(ROOT).as_posix(), image_sha256=sha(im),
                 reference_sha256=sha(xml), lmx_sha256=sha(xml.with_suffix(".lmx")))
        a, b = signatures(r)
        assert not b & passages and pixels(im) not in images
        for title in a & titles.keys():
            # Same short title, distinct catalogue entries, composers and works.
            source = original["rows"][titles[title]]
            assert (work, title, source["work"]) == ("5653497", "heimkehr", "6598318")
            assert any(x.startswith("brahms johannes ") for x in a)
            assert any(x.startswith("faltis evelyn ") for x in signatures(source)[0])
            reviewed.append(r["id"])
        new.append(r)
    assert len(reviewed) == 7
    assert len({r["work"] for r in new}) == 70
    assert len({r["page"] for r in new}) == 225 and len(new) == 866
    plans = dict(driver=sha(Path(__file__)), source=sha(SPEC), split=sha(dev),
                 overlap_checker=sha(T / "check_works.py"), support=support, seed=SEED,
                 title_only=dict(title="Heimkehr", support="Faltis", dev="Brahms",
                                 retained=reviewed), dev30=known, dev70=new)
    if DEV.exists():
        assert load(DEV) == plans
    else:
        save(DEV, plans)
    return plans


def baseline(panel, arm):
    if panel == "dev30":
        return BASE / "eventnet/dev30/fifty" / arm / "hvsm4.json"
    assert panel == "dev70"
    return OUT / panel / arm / "hvsm4.json"


def run():
    cv2.setNumThreads(1)
    setup()
    m = prepare()
    records = m["dev70"]
    support = m["support"]
    print("Development split checked. Reusing 116, adding 866 systems.", flush=True)
    data = Data()
    ids = cache(data, records)
    memory = header_memory(data, support, ids, True)
    for arm in MODELS:
        w = stage(arm, 50, True)
        info = verify(w, arm, support, 720, stage(arm, 0))
        assert info["threshold"] == .25
        for panel in ("dev30", "dev70"):
            dst = baseline(panel, arm)
            if panel == "dev30":
                audit = load(BASE / "scored/dev30/fifty" / arm / "hvsm4.json")
                assert sha(dst) == audit["source"]["sha256"]
                assert info["checkpoint"] == load(dst.parent / "result.json")["checkpoint"]
                continue
            meta = dict(checkpoint=info["checkpoint"], dev=sha(DEV),
                        original=sha(BASE / "eventnet/protocol.json"), threshold=.25)
            if not dst.exists():
                model = build(arm, SEED)
                model.load_state_dict(torch.load(w / "selected.pt", weights_only=True,
                                                 map_location="cpu")["model"])
                _, votes = with_memory(model, data, ids, memory, True)
                assert set(votes) == set(ids)
                save(dst, {i:[e for e in votes[i] if e[0] >= .25] for i in ids})
                save(dst.parent / "result.json", dict(**meta, choices=sha(dst)))
            assert load(dst.parent / "result.json") == dict(**meta, choices=sha(dst))
            print(arm, panel, len(load(dst)), "predictions locked", flush=True)


if __name__ == "__main__":
    run()
