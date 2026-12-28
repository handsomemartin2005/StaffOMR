"""Freeze supplementary OLiMPiC panels without changing the 10-page test.

Only the unscored systems are sent to the models. The first 225 systems are
reused from the two original panels. Page and work IDs follow the official
image paths, including on the main panel, which uses different internal IDs.
"""
from collections import Counter
from pathlib import Path
from acl_cohorts import D, O, OL, T, ROOT, load, pixels, save, sha, validate


BASE = D / "eventnet_dual" / "supplement"
CORPUS = ROOT / ".local-tools/olimpic-1.0-synthetic"
PRIOR_DEV = D / "ol_adapt_v2/hvsm_gate/dev30/manifest.json"
SPEC = BASE / "manifest.json"
ARMS = ["grammar", "grammar_modern", "shared", "dual"]
CASES = {"zero": [0, 0], "five": [5, 120], "fifty": [50, 720]}
SEED = 77142


def freeze():
    from check_works import signatures
    main = load(D / "manifest.json")
    extra = load(D / "replication/manifest.json")
    dev = load(PRIOR_DEV)
    assert main["frozen"] == sha(O / "ten_per_dataset/manifest.json")
    assert extra["main"] == sha(D / "manifest.json")
    assert extra["split"] == sha(CORPUS / "samples.test.txt")
    assert dev["split"] == sha(CORPUS / "samples.dev.txt")
    assert sha(PRIOR_DEV) == load(PRIOR_DEV.parents[1] / "sum_page/protocol.json")["dev"]
    test = (CORPUS / "samples.test.txt").read_text().split()
    assert len(test) == len(set(test)) == 1493
    existing = {"main": [main["rows"][i] for i in main["tests"][OL]],
                "extra": extra["rows"], "dev30": dev["rows"]}
    lookup, works = {}, set()
    for panel, members in existing.items():
        for r in members:
            validate(r)
            path = (ROOT / r["image"]).relative_to(CORPUS).with_suffix("").as_posix()
            assert path not in lookup and path.split("/")[1] == r["work"]
            lookup[path] = (panel, r["id"])
            if panel != "dev30":
                works.add(r["work"])
                assert path in test
    assert len(works) == 58
    official_dev = (CORPUS / "samples.dev.txt").read_text().split()
    dev_paths = [s for s in official_dev if s in lookup]
    assert len(dev_paths) == 116
    dev_pages = {s.rsplit("-s", 1)[0] for s in dev_paths}
    assert set(dev_paths) == {s for s in official_dev if s.rsplit("-s", 1)[0] in dev_pages}
    training = main["folds"][OL]
    used = training["train"]["480"] + training["val"] + sum(main["supports"][OL][str(SEED)], [])
    titles, passages, seen, train_works = set(), set(), set(), set()
    for i in used:
        r = main["rows"][i]
        a, b = signatures(r)
        titles.update(a)
        passages.update(b)
        seen.add(r["pixels"])
        if r["dataset"] == OL:
            train_works.add(r["work"])
    rows, flags = [], []
    for stem in test + dev_paths:
        work = stem.split("/")[1]
        panel, i = lookup.get(stem, ("other" if work in works else "new42", stem.replace("/", "_")))
        img = CORPUS / (stem + ".png")
        ref = CORPUS / (stem + ".musicxml")
        row = dict(id=i, work=work, page=stem.rsplit("-s", 1)[0], dataset=OL, test=True,
                   panel=panel, image=img.relative_to(ROOT).as_posix(),
                   reference=ref.relative_to(ROOT).as_posix(), image_sha256=sha(img),
                   reference_sha256=sha(ref), lmx_sha256=sha(ref.with_suffix(".lmx")))
        a, b = signatures(row)
        overlap = dict(image=pixels(img) in seen, work=work in train_works,
                       title=bool(a & titles), passages=len(b & passages))
        if any(overlap.values()):
            flags.append(dict(id=i, work=work, **overlap))
        rows.append(row)
    groups = {panel: [r for r in rows if r["panel"] == panel] for panel in
              ["main", "extra", "other", "new42", "dev30"]}
    assert len(set(r["id"] for r in rows)) == len(rows)
    sizes = {name: [len({r["work"] for r in g}), len({r["page"] for r in g}), len(g)]
             for name, g in groups.items()}
    assert sizes["new42"] == [42, 116, 451] and sizes["dev30"] == [30, 30, 116]
    assert len(set(r["work"] for r in rows)) == 130
    assert len(set(r["page"] for r in rows)) == 437
    assert sum(s[1] for s in sizes.values()) == 437
    assert not train_works & {r["work"] for r in rows}
    spec = dict(runner=sha(Path(__file__)), signature=sha(T / "check_works.py"),
                source=sha(D / "manifest.json"), extra=sha(D / "replication/manifest.json"),
                dev=sha(PRIOR_DEV), split=extra["split"], seed=SEED,
                arms=ARMS, cases=CASES, primary="event_f1", secondary="LMX SER",
                zero=["raw", "vsm", "vsm4"], five=["raw", "vsm"],
                fifty=["raw", "hvsm", "hvsm4"], baseline="Zeus-GrandStaff",
                sizes=sizes, potential_overlap=flags, rows=rows)
    if SPEC.exists():
        assert load(SPEC) == spec
    else:
        save(SPEC, spec)
    print("Works / pages / systems:", sizes, "overlap flags", len(flags), flush=True)


def rows():
    m = load(SPEC)
    assert m["runner"] == sha(Path(__file__)) and m["source"] == sha(D / "manifest.json")
    assert m["extra"] == sha(D / "replication/manifest.json") and m["dev"] == sha(PRIOR_DEV)
    assert m["split"] == sha(CORPUS / "samples.test.txt")
    return m["rows"]


if __name__ == "__main__":
    freeze()
