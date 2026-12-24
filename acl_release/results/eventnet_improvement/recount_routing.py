"""Rebuild the equal-parameter readout comparison with Python 3.10+."""
import argparse
import gzip
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("eventnet_rest_recount", HERE/"recount_rests.py")
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)
require = rr.require
NEW = ("late_mean","swap")
OLD = ("grammar","grammar_modern","shared","dual")
VIEWS = ("vsm","vsm4")
PANELS = (("test","source"),("test","joint5"),("dev","joint5"))


def read_cells(data, refs, new):
    arms = NEW if new else OLD
    wanted = {(split,recipe,a,v) for split,recipe in PANELS for a in arms for v in VIEWS}
    result = {}
    for b in data["cells"]:
        key = tuple(b["key"])
        if not new and key[1] not in ("source","joint5"):
            continue
        require(key in wanted and key not in result, "Invalid readout condition")
        require(b["threshold"]==.25 and len(b["checkpoint"])==64, "Invalid endpoint")
        items = {}
        for u,*vals in b["pages"]:
            require(u not in items and refs[u][0] in rr.SUBSETS[key[0]],"Unexpected page")
            require(len(vals)==len(rr.FIELDS)+(0 if new else len(rr.REST)), "Invalid page fields")
            row = items[u] = dict(zip(rr.FIELDS,vals[:len(rr.FIELDS)],strict=True))
            rr.verify_page(row,refs[u])
        require(set(items)=={u for u,v in refs.items() if v[0] in rr.SUBSETS[key[0]]},"Missing page")
        result[key] = b["checkpoint"], items
    require(result.keys()==wanted,"Missing readouts")
    if new:
        require(sum(len(v) for _,v in result.values())==4756,"Incomplete routing counts")
    return result


def recount(source, prior, refs, cfg):
    old = read_cells(prior,refs,False)
    extra = read_cells(source,refs,True)
    require(set(cfg["fits"])==set(NEW),"Incomplete new fits")
    for arm,fit in cfg["fits"].items():
        init = fit["source"]
        joint = fit["joint5"]
        require(init["checkpoint"]==joint["parent"] and init["parameters"]=="393050","Wrong fit lineage")
        require(init["stream"]==cfg["source_stream"] and joint["labels"]==cfg["mixed_labels"] and
                joint["stream"]==cfg["mixed_stream"],"Different sampling or replay labels")
        for s,r in PANELS:
            for v in VIEWS:
                require(extra[s,r,arm,v][0]==fit[r]["checkpoint"],"Different trained weights")
    full = {**old, **extra}
    table,paired = [],[]
    for split,recipe in PANELS:
        labels = "joint" if recipe=="joint5" else "repaired"
        for panel in (("main","test") if split=="test" else ("dev",)):
            for view in VIEWS:
                goals = {}
                counted = {}
                for arm in (*OLD,*NEW):
                    ck,units = full[split,recipe,arm,view]
                    for u,row in units.items():
                        reference = row["reference_rest"]
                        require(goals.setdefault(u,reference)==reference,"Different rest references")
                    meta = dict(recipe=recipe, setting=view, arm=arm, labels=labels,
                                parameters={"grammar":357442,"grammar_modern":380794}.get(arm,393050),
                                sei_reads=2 if arm in (*NEW,"dual") else 1, threshold=.25, checkpoint=ck)
                    result = counted[arm] = rr.summary(units,refs,panel,meta)
                    table.append(result[0])
                for a in (*NEW,"shared","grammar","grammar_modern"):
                    paired.append(rr.compare("dual_minus_"+a,counted["dual"],counted[a]))
                paired.append(rr.compare("late_mean_minus_shared",counted["late_mean"],counted["shared"]))
    require(len(table)==len(paired)==60,"Unexpected table length")
    return {"routing.csv":table,"routing_paired.csv":paired}


def run(folder=HERE, write=False):
    cfg = json.loads((folder/"routing_protocol.json").read_bytes())
    files = ("routing_counts.json.gz","rest_counts.json.gz","page_counts.json.gz")
    require(set(cfg["inputs"])==set(files),"Unexpected input files")
    for name in files:
        require(rr.digest(folder/name)==cfg["inputs"][name],"Digest mismatch: "+name)
    new,prior,old = [json.loads(gzip.decompress((folder/f).read_bytes())) for f in files]
    result = recount(new,prior,old["references"],cfg)
    for name,table in result.items():
        f = folder/name
        content = rr.rc.csv_bytes(table)
        if write:
            f.write_bytes(content)
        require(f.read_bytes().replace(b"\r\n",b"\n")==content,"Changed table: "+name)
        print(name,len(table))
    print("Routing controls OK. Verified 4756 additional page records.")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    run(write=parser.parse_args().write)
