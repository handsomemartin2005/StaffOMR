from __future__ import annotations

import argparse
import contextlib
import copy
import sys
import threading
import time
from pathlib import Path

import psutil
import torch

from rebuttal_common import OUT, ROOT, manifest, read_json, record_state, relative, sha256, write_csv, write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot-only",action="store_true")
    parser.add_argument("--wait-for-experiments",action="store_true")
    parser.add_argument("--extension",action="store_true",help="Fresh inference on the frozen X2 inputs, using the same Debussy configuration")
    parser.add_argument("--resume",action="store_true",help="Retain completed actual timing records and resume missing runs after re-warmup")
    args=parser.parse_args()
    job="X2/rigor" if args.extension else "B6"
    if args.wait_for_experiments:
        record_state(job,"queued_for_isolated_gpu")
        while True:
            active=[]
            for proc in psutil.process_iter(["pid","name","cmdline"]):
                command=" ".join(proc.info["cmdline"] or [])
                other_timing=args.extension and "run_rebuttal_timing.py" in command and "--extension" not in command
                if proc.pid != psutil.Process().pid and "python" in (proc.info["name"] or "").lower() and (other_timing or any(name in command for name in ("run_rebuttal_munglinker.py","run_rebuttal_cached_ablation.py","evaluate_rebuttal_olimpic.py","run_rebuttal_audiveris.py"))):
                    active.append(proc.pid)
            if not active:
                break
            time.sleep(10)
    sys.path.insert(0,str(ROOT/".local-tools/sam2-main"))
    import export_deim_predictions as detector
    import add_clef_roi_classifier_predictions as clef
    import infer_neural_symbols_v2 as frontend
    import refine_masks_sam2 as sam
    import run_abcd_module_ablation as backend
    from run_debussy_sam2_method_demo import attach_masks
    from run_debussy_sam2_selective_demo import fuse_mask_safe_residual
    from rebuttal_metrics import aggregate_counts, multiset_counts, musicxml_element_events, semantics_events, kern_events, xml_root
    from rebuttal_staff_runtime import install_archived_staff_recovery
    staff_runtime=install_archived_staff_recovery()
    torch.set_num_threads(4)
    config=ROOT/".local-tools/DEIM-main/configs/deim_dfine/deim_symbol_v2_expanded_clean_5070ti.yml"
    checkpoint=ROOT/"outputs/v2_deim_runs/v2_symbol_all_expanded_clean_5070ti/checkpoint0399.pth"
    clef_checkpoint=ROOT/"outputs/v2_1_clef_roi_classifier_scan_pseudo/symbol_crop_classifier.pt"
    sam_checkpoint=ROOT/"outputs/models/sam2/sam2.1_hiera_tiny.pt"
    sam_cfg="configs/sam2.1/sam2.1_hiera_t.yaml"
    out=OUT/job
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"staff_runtime_identity.json",staff_runtime)
    if args.resume and (out/"protocol.json").exists():
        write_json(out/"protocol_before_resume.json",read_json(out/"protocol.json"))
    load_times={}
    started=time.perf_counter()
    detector_model=detector.load_deim_model(ROOT/".local-tools/DEIM-main",config,checkpoint,"cuda")
    torch.cuda.synchronize()
    load_times["detector_seconds"]=time.perf_counter()-started
    started=time.perf_counter()
    clef_model=clef.load_classifier(clef_checkpoint,torch.device("cuda"))
    torch.cuda.synchronize()
    load_times["clef_seconds"]=time.perf_counter()-started
    started=time.perf_counter()
    predictor=sam.load_predictor(sam_checkpoint,sam_cfg,"cuda")
    torch.cuda.synchronize()
    load_times["sam2_seconds"]=time.perf_counter()-started
    detector.load_deim_model=lambda *a,**k:detector_model
    clef.load_classifier=lambda *a,**k:clef_model
    items={i["item_id"]:i for i in manifest()}
    probes=read_json(OUT/"G0/fixed_probe_ids.json")["baseline_smoke_and_timing"]
    selected=[items[key] for dataset in ("debussy","polish") for key in probes[dataset]]
    if args.extension:
        selected=read_json(OUT/"X2/evaluation_manifest.json")["items"]
    write_json(out/"protocol.json",{"items":[i["item_id"] for i in selected],"repetitions":3,"order":"per image alternating no-SAM2 / with-SAM2, reverse order for repeat 2","warmup":"one additional complete run per configuration on first fixed Debussy image; excluded from measurements","scope":"resident models; image reading, DEIM, clef ROI, staff/rule extraction, SAM2, shapes/relations, assembly and output serialization; debug overlays and mask writes included; scoring excluded","source":"fresh inference in every run; no prediction/mask caches","sam2":"Polish box-only; Debussy box-only plus method-aligned safe-residual matching submitted configurations","unit":"Polish image/page; Debussy system crop","load_times":load_times,"model_hashes":{relative(p):sha256(p) for p in (checkpoint,clef_checkpoint,sam_checkpoint)},"hardware":{"gpu":torch.cuda.get_device_name(),"cpu_logical":psutil.cpu_count(),"memory_total":psutil.virtual_memory().total},"driver_sha256":sha256(Path(__file__)),"config_sha256":sha256(config)})

    if args.extension:
        protocol=read_json(out/"protocol.json")
        protocol.update({"repetitions":1,"order":"frozen manifest order, with-SAM2 submitted configuration only","warmup":"none; extension is recognition evidence, not the B6 timing study","unit":"Debussy system crop","purpose":"frozen RIGOR versus Audiveris comparison on thirteen previously unrepresented source documents"})
        write_json(out/"protocol.json",protocol)

    def call(module, arguments):
        old=sys.argv
        sys.argv=[module.__file__,*map(str,arguments)]
        try:
            module.main()
        finally:
            sys.argv=old

    def run(item,with_sam,repetition):
        label="with_sam2" if with_sam else "no_sam2"
        folder=out/"runs"/item["dataset"]/item["sample_id"]/f"{label}_{repetition}"
        folder.mkdir(parents=True,exist_ok=True)
        image=ROOT/item["image"]
        row={"item_id":item["item_id"],"dataset":item["dataset"],"unit":"page_image" if item["dataset"]=="polish" else "system_crop","configuration":label,"repeat":repetition}
        sample=item["sample_id"]
        if args.extension:
            sample="test_0001"  # Same common frontend settings across original Debussy24.
        frozen=ROOT/(f"outputs/ijcv_dwd_dataset_runs/polish_{sample.replace('_','')}_v2_1_sam2_neural_clef_roi_rl_balance_test24" if item["dataset"]=="polish" else f"outputs/ijcv_repro/{'debussy_staff_smoke' if sample=='test_0000' else 'debussy_staff_transfer24'}/{sample}")
        original_detector=read_json(frozen/"deim/predictions.json")
        original_symbols=read_json(frozen/"symbols/symbols_v2.json")
        infer=original_detector["inference"]
        stop=threading.Event()
        peak=[0]
        def sample_memory():
            process=psutil.Process()
            while not stop.wait(.1):
                peak[0]=max(peak[0],process.memory_info().rss)
        watcher=threading.Thread(target=sample_memory,daemon=True)
        watcher.start()
        torch.cuda.reset_peak_memory_stats()
        def stage(name,function):
            torch.cuda.synchronize()
            start=time.perf_counter()
            value=function()
            torch.cuda.synchronize()
            row[name+"_seconds"]=time.perf_counter()-start
            return value
        with (folder/"run.log").open("w",encoding="utf-8") as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            torch.cuda.synchronize()
            begin=time.perf_counter()
            try:
                stage("detector",lambda:call(detector,["--config",config,"--checkpoint",checkpoint,"--input",image,"--out-json",folder/"detector.json","--overlay",folder/"detector.png","--device","cuda","--threshold",original_detector["threshold"],"--nms-iou",original_detector["nms_iou"],"--max-detections",2000 if item["dataset"]=="polish" else 1000,"--taxonomy","expanded_clean","--class-names-json",ROOT/"outputs/v2_deim_ds_all_expanded_clean/annotations/instances_train.json","--inference-mode",infer["requested_inference_mode"],"--resize-mode",infer["requested_resize_mode"],"--input-size",infer["input_size"]]))
                stage("clef_and_preprocess",lambda:call(clef,["--detector-json",folder/"detector.json","--input",image,"--classifier",clef_checkpoint,"--out-json",folder/"detector_clef.json","--device","cuda","--threshold",.4,"--min-margin",.03,"--roi-mode","fixed"]))
                stage("staff_and_symbol_fusion",lambda:call(frontend,["--input",image,"--detector-predictions",folder/"detector_clef.json","--bbox-format","xyxy","--min-confidence",.05,"--merge-rule-classes",",".join(original_symbols["stack"]["retained_rule_classes"]),"--fusion-preference",original_symbols["stack"]["fusion_preference_requested"],"--out-json",folder/"symbols.json","--overlay",folder/"symbols.png"]))
                payload=read_json(folder/"symbols.json")
                row["input_symbols"]=len(payload["symbols"])
                mask_payload=None
                if with_sam:
                    box_masks=stage("sam2_box",lambda:sam.refine_payload(predictor,payload,sam_checkpoint,sam_cfg,"box_only",folder/"sam2_box.json",folder/"box_masks"))
                    payload=attach_masks(payload,box_masks)
                    write_json(folder/"box_symbols.json",payload)
                    if item["dataset"]=="debussy":
                        staff_masks=stage("sam2_staff",lambda:sam.refine_payload(predictor,read_json(folder/"symbols.json"),sam_checkpoint,sam_cfg,sam.METHOD_STRATEGY,folder/"sam2_staff.json",folder/"staff_masks"))
                        mask_payload=attach_masks(read_json(folder/"symbols.json"),staff_masks)
                        write_json(folder/"staff_symbols.json",mask_payload)
                shapes=stage("shape_geometry",lambda:backend.extract_shapes(payload,folder/("box_symbols.json" if with_sam else "symbols.json")))
                mask_shapes=stage("staff_mask_geometry",lambda:backend.extract_shapes(mask_payload,folder/"staff_symbols.json")) if mask_payload else None
                def assemble():
                    notes=backend.build_note_objects(shapes)
                    params=dict(backend.PRESETS["balanced"])
                    if item["dataset"]=="polish":
                        params=read_json(frozen/"metrics/overrecognition_prune_balanced_report.json")["params"]
                    notes,_=backend.prune_notes(notes,params)
                    final_shapes,_=backend.prune_shapes(shapes,notes)
                    if item["dataset"]=="debussy":
                        if mask_shapes is not None:
                            final_shapes,_=fuse_mask_safe_residual(final_shapes,mask_shapes)
                        notes=backend.build_note_objects(final_shapes)
                        notes,_=backend.prune_notes(notes,params)
                        final_shapes,_=backend.prune_shapes(final_shapes,notes)
                    return backend.build_semantics(notes,final_shapes)
                semantics=stage("assembly",assemble)
                def serialize():
                    write_json(folder/"semantics.json",semantics)
                    backend.write_musicxml(folder/"score.musicxml",backend.semantic_to_musicxml(semantics))
                stage("serialization",serialize)
                torch.cuda.synchronize()
                row["end_to_end_seconds"]=time.perf_counter()-begin
            finally:
                stop.set()
                watcher.join()
        row["sam2_seconds"]=row.get("sam2_box_seconds",0)+row.get("sam2_staff_seconds",0)
        row["peak_process_rss_bytes"]=peak[0]
        row["peak_cuda_allocated_bytes"]=torch.cuda.max_memory_allocated()
        row["peak_cuda_reserved_bytes"]=torch.cuda.max_memory_reserved()
        gold=kern_events((ROOT/item["gold"]).read_text(encoding="utf-8"))[0] if item["dataset"]=="polish" else musicxml_element_events(xml_root(ROOT/item["gold"]))
        counts=multiset_counts(gold,semantics_events(folder/"semantics.json"))
        row.update(counts)
        row["event_f1"]=aggregate_counts([counts])["f1"]
        write_json(folder/"timing.json",row)
        return row

    if args.extension:
        rows=[]
        write_json(out/"extension_scope.json",{"comparison":"RIGOR versus Audiveris; frozen before new predictions","purpose":"directly test modular-system comparison on all 13 previously unrepresented source documents","configuration":"unchanged Debussy submitted pipeline; detector auto/640/1280 tiles, threshold .05, NMS .5, max detections 1000; same box+staff SAM2 and two-pass residual backend","repetitions":1,"timing_scope":"extension timing is not part of B6; no warmup; recognition evidence only"})
        for item in selected:
            record_state(job,"running",completed=len(rows),total=len(selected),current=item["item_id"])
            try:
                result=run(item,True,1)
                result["status"]="success"
            except Exception as exc:
                import traceback
                error_path=out/"runs"/item["dataset"]/item["sample_id"]/"with_sam2_1"/"failure.txt"
                error_path.write_text(traceback.format_exc(),encoding="utf-8")
                result={"item_id":item["item_id"],"dataset":item["dataset"],"configuration":"with_sam2","status":"pipeline_error","error":f"{type(exc).__name__}: {exc}"}
                write_json(error_path.with_suffix(".json"),result)
            rows.append(result)
            write_json(out/"per_run.json",rows)
            write_csv(out/"per_run.csv",rows)
            print(f"Extension {len(rows)}/{len(selected)}: {item['item_id']}",flush=True)
        record_state(job,"completed",items=len(rows))
        return

    warm=[]
    record_state("B6","warming_up")
    warmup_tag="warmup_resume" if args.resume else "warmup"
    for with_sam in (False,True):
        warm.append(run(selected[0],with_sam,warmup_tag))
        write_json(out/f"{warmup_tag}.json",warm)
    if args.pilot_only:
        record_state("B6","pilot_completed")
        return
    rows=read_json(out/"per_run.json") if args.resume and (out/"per_run.json").exists() else []
    already={(r["item_id"],r["repeat"],r["configuration"]) for r in rows}
    for item in selected:
        for repetition in range(1,4):
            for with_sam in ((False,True) if repetition%2 else (True,False)):
                if (item["item_id"],repetition,"with_sam2" if with_sam else "no_sam2") in already:
                    continue
                record_state("B6","running",completed_runs=len(rows),total_runs=36,current=item["item_id"],configuration="with_sam2" if with_sam else "no_sam2")
                rows.append(run(item,with_sam,repetition))
                write_json(out/"per_run.json",rows)
                write_csv(out/"per_run.csv",rows)
                print(f"Timing {len(rows)}/36: {rows[-1]['item_id']} {rows[-1]['configuration']} {rows[-1]['end_to_end_seconds']:.2f}s",flush=True)
    record_state("B6","completed",runs=len(rows))


if __name__=="__main__":
    main()
