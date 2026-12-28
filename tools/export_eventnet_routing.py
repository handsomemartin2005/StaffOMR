"""Audit the two additional readouts and release anonymized paired counts."""
import gzip
import json
from pathlib import Path
import shutil
import tempfile

from export_eventnet_rest import (DATA, DEV, OUT, PREDS, ROOT, checked, digest_table, get_members, group,
                                   index, load, metrics, numbers, recount_predictions, rows, rr, sha, total)
import recount_routing as routing


TRAIN = DATA/"routing"
BASE = TRAIN/"evaluation"


def verify():
    cfg = load(TRAIN/"protocol.json")
    study = load(BASE/"protocol.json")
    checked(TRAIN/"trained.json",dict(protocol="protocol.json",sources="sources.csv",training="training.csv"))
    assert study["trained"] == sha(TRAIN/"trained.json")
    for doc,name in ((cfg,"eventnet_routing_fit"), (study,"eventnet_routing_eval")):
        assert doc["driver"] == sha(ROOT/"tools"/(name+".py"))
        assert all(sha(ROOT/"tools"/(k+".py")) == v for k,v in doc["code"].items())
        assert doc["seed"] == 77142 and doc["threshold"] == .25
    assert cfg["precision"]=="highest"
    prior = load(OUT/"rest_protocol.json")
    assert cfg["parents"] == dict(source=prior["source"]["training"],mixed5=prior["joint"]["training"])
    src = index(prior["source"]["fits"],"arm")["dual",]
    joint = index(prior["joint"]["fits"],"arm")["dual",]
    assert cfg["source_stream"] == src["stream"] and cfg["mixed_stream"] == joint["stream"]
    assert cfg["mixed_labels"] == joint["labels"]
    models = {}
    for r in rows(TRAIN/"sources.csv",2):
        a = r["arm"]
        assert a in routing.NEW and a not in models
        root = TRAIN/"OLiMPiC/77142_480"/a/"source"
        assert sha(root/"selected.pt")==r["checkpoint"] and sha(root/"result.json")==r["result"]
        meta = load(root/"result.json")
        assert meta["selected"] == meta["updates"] == 1200 and meta["batch"]==24
        assert meta["checkpoint"]==r["checkpoint"] and meta["protocol_sha256"]==sha(TRAIN/"protocol.json")
        assert float(r["validation_cut"])==meta["threshold"] and meta["locations"]==int(src["locations"])
        assert r["stream"]==src["stream"] and r["parameters"]=="393050"
        models[a] = dict(source=r)
    for r in rows(TRAIN/"training.csv",2):
        a = r["arm"]
        root = TRAIN/"models/mixed5"/a
        assert r["arm"] in models and "joint5" not in models[a]
        assert sha(root/"selected.pt")==r["checkpoint"] and r["original"]==joint["checkpoint"]
        assert r["parent"]==models[a]["source"]["checkpoint"]
        assert all(r[f]==joint[f] for f in ("labels","stream","steps","source_tiles","target_tiles",
                                           "threshold","target_rest_draws","support","recovered"))
        v = load(root/"result.json")
        assert v["protocol"] == sha(TRAIN/"protocol.json") and len(v["losses"])==120
        assert r=={k:str(v) for k,v in v["info"].items()}
        models[a]["joint5"] = r
    for f in ("page_counts.json.gz","rest_counts.json.gz"):
        assert sha(OUT/f)==prior["inputs"][f]
    cfg["training_inputs"] = cfg.pop("inputs")
    return dict(**cfg,fits=models,training_digest=study["trained"],evaluation_digest=sha(BASE/"complete.json"),
                layout=["page",*rr.FIELDS],
                note="In replay metadata original points to the reference dual joint checkpoint, "
                     "parent points to the actual trained source weights. Two new fits per arm.")


def build(cfg):
    ledger = json.loads(gzip.decompress((OUT/"page_counts.json.gz").read_bytes()))
    systems,gold,pages = get_members(ledger["references"])
    fields = ("panel","recipe","arm","setting")
    scores = index(digest_table(BASE,"scores"),*fields)
    by_panel = group(digest_table(BASE,"pages"),*fields)
    assert scores.keys()==by_panel.keys() and len(scores)==44
    assert sum(map(len,by_panel.values()))==4756
    result = {}
    for (p,recipe,arm,view),r in scores.items():
        ck = cfg["fits"][arm][recipe]["checkpoint"]
        path = BASE/"predictions"/p/recipe/arm
        manifest = load(path/"read.json")
        assert manifest["protocol"]==sha(BASE/"protocol.json") and ck==manifest["checkpoint"]==r["checkpoint"]
        assert [manifest[k] for k in fields[:3]]==[p,recipe,arm]
        item = manifest["reads"][view]
        file = path/(view+".json")
        assert sha(file) == r["predictions"] == item["sha"]
        recalc = recount_predictions(load(file),systems[p],gold,.25)
        block = by_panel[p,recipe,arm,view]
        assert len(recalc)==len(block)==len(item["counts"])==int(r["pages"])
        c=total(block,rr.FIELDS)
        assert c==numbers(r,rr.FIELDS)
        assert all(abs(float(r[k])-v)<1e-8 for k,v in metrics(c).items())
        key=("dev" if p in DEV else "test", recipe,arm,view)
        unit=result.setdefault(key,dict(key=list(key),checkpoint=ck,threshold=.25,pages=[]))
        for t in block:
            page=t["page"]
            u=pages[page]
            assert numbers(t,rr.FIELDS)==item["counts"][page]
            assert numbers(t,PREDS)==numbers(recalc[u],PREDS)
            unit["pages"].append([u,*[int(t[k]) for k in rr.FIELDS]])
    for b in result.values():
        b["pages"].sort()
    print("Verified 44 prediction archives against reference events",flush=True)
    return dict(cells=[result[key] for key in sorted(result)])


def export():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    cfg = verify()
    data = build(cfg)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for f in ("page_counts.json.gz","rest_counts.json.gz"):
            shutil.copyfile(OUT/f,tmp/f)
        raw=json.dumps(data,separators=(",",":"),allow_nan=False).encode("utf-8")
        (tmp/"routing_counts.json.gz").write_bytes(gzip.compress(raw,mtime=0))
        cfg["inputs"]={f.name:sha(f) for f in sorted(tmp.glob("*.json.gz"))}
        (tmp/"routing_protocol.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        tables = routing.run(tmp,write=True)
        previous=index(rows(OUT/"rest_repair.csv",178),"panel","recipe","setting","arm","labels")
        for r in tables["routing.csv"]:
            if r["arm"] in routing.OLD:
                ref=previous[r["panel"],"mixed5" if r["recipe"]=="joint5" else "source",
                             r["setting"],r["arm"],r["labels"]]
                for k,v in r.items():
                    if k not in ("recipe","parameters","sei_reads"):
                        assert str(v)==ref[k], (k,v,ref[k])
        for f in ("routing_protocol.json","routing_counts.json.gz",*tables):
            shutil.copyfile(tmp/f,OUT/f)
    routing.run()


if __name__=="__main__":
    export()
