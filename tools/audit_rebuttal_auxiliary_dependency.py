from __future__ import annotations
import argparse
import copy
from collections import Counter
from rebuttal_common import OUT,ROOT,manifest,read_json,relative,sha256,write_csv,write_json
from rebuttal_metrics import aggregate_counts,kern_events,multiset_counts,musicxml_element_events,xml_root
from run_rebuttal_cached_ablation import raw_shapes,prune_stage,MASK,install_relations
import run_abcd_module_ablation as backend
from run_debussy_sam2_selective_demo import fuse_mask_safe_residual


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    metadata=read_json(ROOT/"outputs/v2_1_scan_clef_roi_pseudo_ds/metadata.json")
    sources=sorted({row["source"] for row in metadata})
    source_rows=[]
    for source in sources:
        original=ROOT/source
        target=ROOT/"data/ijcv_samples/polish-scores-test24"/original.name
        source_rows.append({"source":source,"evaluation_image":relative(target),"sha256_identical":sha256(original)==sha256(target),"pseudo_crops":sum(row["source"]==source for row in metadata)})
    write_json(OUT/"A1/clef_roi_training_overlap.json",{"checkpoint":"outputs/v2_1_clef_roi_classifier_scan_pseudo/symbol_crop_classifier.pt","training":"54 pseudo-labelled crops; source images overlap five Polish test pages","sources":source_rows,"meaning":"Target images participated in this auxiliary head's training; do not describe that checkpoint as DeepScores-only. Dependency control separately tests whether its outputs change endpoint scores."})
    expected={(r["item_id"]):r for r in read_json(OUT/"B2/per_item_results.json") if r["method"]=="rigor"}
    selected=[i for i in manifest() if i["dataset"] in {"polish","debussy"}]
    if args.limit:
        selected=selected[:args.limit]
    rows=[]
    for item in selected:
        sample=item["sample_id"]
        if item["dataset"]=="polish":
            source=ROOT/f"outputs/ijcv_dwd_dataset_runs/polish_{sample.replace('_','')}_v2_1_sam2_neural_clef_roi_rl_balance_test24"
            shapes=read_json(source/"symbols/symbols_v2_1_shapes.json")
            params=read_json(source/"metrics/overrecognition_prune_balanced_report.json")["params"]
            gold=kern_events((ROOT/item["gold"]).read_text(encoding="utf-8"))[0]
        else:
            shapes=raw_shapes(sample)
            gold=musicxml_element_events(xml_root(ROOT/item["gold"]))
        removed={str(s["id"]) for s in shapes["symbols"] if s.get("source")=="neural_clef_roi_classifier" or (s.get("attributes") or {}).get("clef_roi") or str(s["id"]).startswith("clef_roi_")}
        for variant in ("full_frozen","exclude_clef_roi"):
            current=copy.deepcopy(shapes)
            if variant=="exclude_clef_roi":
                current["symbols"]=[s for s in current["symbols"] if str(s["id"]) not in removed]
                install_relations(current,[e for e in current["relations"] if str(e["source"]) not in removed and not any(str(t) in removed for t in e["targets"])])
            if item["dataset"]=="polish":
                notes=backend.build_note_objects(current)
                notes,_=backend.prune_notes(notes,params)
                final,_=backend.prune_shapes(current,notes)
            else:
                _,first=prune_stage(current)
                final,_=fuse_mask_safe_residual(first,read_json(MASK/sample/"symbols/staff_aware_shapes.json"))
                notes,final=prune_stage(final)
            semantics=backend.build_semantics(notes,final)
            tree=backend.semantic_to_musicxml(semantics)
            counts=multiset_counts(gold,musicxml_element_events(tree.getroot()))
            if variant=="full_frozen":
                assert counts=={key:expected[item["item_id"]][key] for key in counts},(item["item_id"],counts,expected[item["item_id"]])
            folder=OUT/"A1/auxiliary_control"/item["dataset"]/sample/variant
            write_json(folder/"semantics.json",semantics)
            backend.write_musicxml(folder/"score.musicxml",tree)
            rows.append({"item_id":item["item_id"],"dataset":item["dataset"],"variant":variant,"roi_symbols_removed":len(removed) if variant=="exclude_clef_roi" else 0,**counts,"event_f1":aggregate_counts([counts])["f1"]})
        write_json(OUT/"A1/auxiliary_dependency_per_item.json",rows)
        print(item["item_id"],rows[-2]["event_f1"],rows[-1]["event_f1"],len(removed),flush=True)
    summaries=[]
    for dataset in sorted({r["dataset"] for r in rows}):
        for variant in ("full_frozen","exclude_clef_roi"):
            group=[r for r in rows if r["dataset"]==dataset and r["variant"]==variant]
            summaries.append({"dataset":dataset,"variant":variant,"items":len(group),**aggregate_counts(group)})
    write_csv(OUT/"A1/auxiliary_dependency_per_item.csv",rows)
    write_csv(OUT/"A1/auxiliary_dependency_summary.csv",summaries)
    write_json(OUT/"A1/auxiliary_dependency_summary.json",{"scope":"Frozen frontend diagnostic: remove every clef ROI symbol before relation consumption and reconstruct with original backend; other detectors and masks fixed. This is not a retrospective source-only development certificate.","results":summaries})


if __name__=="__main__":
    main()
