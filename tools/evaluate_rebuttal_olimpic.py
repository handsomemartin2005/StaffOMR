from __future__ import annotations

import contextlib
import importlib
import io
import sys
from collections import defaultdict
from xml.etree import ElementTree as ET

import Levenshtein
from apted import APTED, Config
from rebuttal_common import OUT, ROOT, manifest, read_json, relative, sha256, write_csv, write_json
from evaluate_olimpic_official_metrics import linearize_musicxml

sys.path.insert(0, str(ROOT / ".local-tools/olimpic-icdar24"))
from app.evaluation.TEDn_lmx_xml import TEDn_lmx_xml
from app.linearization.Linearizer import Linearizer
from app.symbolic.MxlFile import MxlFile
from zeus.ser_metric import tuplets_exceptions, tuplets_exception_re


def apted_distance(a, b, get_children, update_cost, insert_cost, remove_cost):
    # ElementTree leaves are falsy, while APTED uses node truthiness as a
    # sentinel check. Wrap elements so every actual node is truthy.
    class Node:
        def __init__(self, element):
            self.element = element
            self.children = [Node(child) for child in get_children(element)]
    class Costs(Config):
        valuecls = int
        def children(self, node):
            return node.children
        def rename(self, left, right):
            return update_cost(left.element, right.element)
        def insert(self, node):
            return insert_cost(node.element)
        def delete(self, node):
            return remove_cost(node.element)
    return APTED(Node(a), Node(b), Costs()).compute_edit_distance()


def main():
    items = [item for item in manifest() if item["dataset"] == "olimpic"]
    unified = ROOT / "outputs/ijcv_repro/unified_transfer_olimpic_test200"
    sources = {"rigor": unified / "staff.predicted.lmx", "zeus": unified / "zeus.predicted.lmx"}
    predictions = {method: path.read_text(encoding="utf-8").splitlines() for method, path in sources.items()}
    ted_module = importlib.import_module("app.evaluation.TEDn")
    # Use the official ZSS implementation. A tested APTED substitution agreed
    # on a pilot but differed on two of 200 RIGOR items with these asymmetric
    # node costs, so it is retained only as a diagnostic, never the final metric.
    print("Using original official ZSS TEDn for every prediction", flush=True)
    content = {(r["item_id"], r["method"]): r for r in read_json(OUT / "B2/per_item_results.json")}
    rows = []
    for i, item in enumerate(items):
        idx = int(item["sample_id"].split("_")[2])
        gold_path = (ROOT / item["gold"]).with_suffix(".lmx.txt")
        gold = gold_path.read_text(encoding="utf-8").split()
        xml = (ROOT / item["gold"]).read_text(encoding="utf-8")
        for method in ("rigor", "zeus", "smt"):
            conversion = "native_lmx"
            if method in predictions:
                pred = predictions[method][idx]
            else:
                adapted = OUT / "B2/adapted/olimpic" / item["sample_id"] / "smt.musicxml"
                try:
                    with contextlib.redirect_stderr(io.StringIO()):
                        pred = linearize_musicxml(adapted, Linearizer, MxlFile)
                    conversion = "kern_musicxml_lmx"
                except Exception as exc:
                    pred = ""
                    conversion = f"empty_after_structure_conversion_failure:{type(exc).__name__}"
            tokens = pred.split()
            gold_nt = [t for t in gold if t not in tuplets_exceptions and not tuplets_exception_re.match(t)]
            pred_nt = [t for t in tokens if t not in tuplets_exceptions and not tuplets_exception_re.match(t)]
            result = TEDn_lmx_xml(pred, xml, "lmx", errout=io.StringIO())
            row = {"item_id": item["item_id"], "method": method, "source_score_id": item["document_id"], "conversion": conversion, "SER_errors": Levenshtein.distance(gold, tokens), "SER_gold_tokens": len(gold), "SERnotuplets_errors": Levenshtein.distance(gold_nt, pred_nt), "SERnotuplets_gold_tokens": len(gold_nt), "TEDn_edit_cost": result.edit_cost, "TEDn_gold_cost": result.gold_cost, "predicted_tokens": len(tokens)}
            row.update({key: content[(item["item_id"], method)][key] for key in ("event_f1", "pitch_f1", "duration_f1", "matches", "predicted", "gold")})
            for name, numerator, denominator in [("SER", "SER_errors", "SER_gold_tokens"), ("SERnotuplets", "SERnotuplets_errors", "SERnotuplets_gold_tokens"), ("TEDn", "TEDn_edit_cost", "TEDn_gold_cost")]:
                row[name] = 100 * row[numerator] / row[denominator]
            rows.append(row)
        write_csv(OUT / "B2/olimpic_official_per_item.csv", rows)
        write_json(OUT / "B2/olimpic_official_progress.json", {"completed": i+1, "total":len(items)})
        if (i+1) % 10 == 0:
            print(f"Official OLiMPiC metrics {i+1}/{len(items)}", flush=True)
    summaries = []
    for method in ("rigor", "zeus", "smt"):
        group = [r for r in rows if r["method"] == method]
        summary = {"method": method, "items": len(group), "domain": "synthetic", "source_score_groups": len(set(r["source_score_id"] for r in group))}
        for name, num, den in [("SER", "SER_errors", "SER_gold_tokens"), ("SERnotuplets", "SERnotuplets_errors", "SERnotuplets_gold_tokens"), ("TEDn", "TEDn_edit_cost", "TEDn_gold_cost")]:
            summary[name] = 100*sum(r[num] for r in group)/sum(r[den] for r in group)
        summaries.append(summary)
    write_json(OUT / "B2/olimpic_official_per_item.json", rows)
    write_json(OUT / "B2/olimpic_official_summary.json", {"summaries": summaries, "implementation": "OLiMPiC official preprocessing, original ZSS optimizer and TEDn node costs", "SERnotuplets": "same 200 samples with tuplet tokens removed", "native_sources": {method: {"path":relative(path), "sha256":sha256(path)} for method,path in sources.items()}})
    write_csv(OUT / "B2/olimpic_official_summary.csv", summaries)
    print(summaries, flush=True)


if __name__ == "__main__":
    if "--verify-zss" in sys.argv:
        originals=[]
        comparison={(r["item_id"],r["method"]):r for r in read_json(OUT/"B2/olimpic_official_per_item.json")}
        texts=(ROOT/"outputs/ijcv_repro/unified_transfer_olimpic_test200/staff.predicted.lmx").read_text(encoding="utf-8").splitlines()
        for item in [i for i in manifest() if i["dataset"]=="olimpic"]:
            idx=int(item["sample_id"].split("_")[2])
            value=TEDn_lmx_xml(texts[idx],(ROOT/item["gold"]).read_text(encoding="utf-8"),"lmx",errout=io.StringIO())
            previous=comparison[(item["item_id"],"rigor")]
            originals.append({"item_id":item["item_id"],"zss_edit":value.edit_cost,"zss_gold":value.gold_cost,"apted_edit":previous["TEDn_edit_cost"],"apted_gold":previous["TEDn_gold_cost"],"equal":(value.edit_cost,value.gold_cost)==(previous["TEDn_edit_cost"],previous["TEDn_gold_cost"])})
            write_json(OUT/"A2/tedn_full_rigor_validation.json",originals)
        print("Original ZSS validated",len(originals),"mismatches",sum(not r["equal"] for r in originals),flush=True)
    else:
        main()
