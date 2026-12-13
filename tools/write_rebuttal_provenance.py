from __future__ import annotations
import inspect
from collections import Counter
from rebuttal_common import OUT,ROOT,manifest,read_json,record_state,relative,sha256,write_csv,write_json
import extract_symbol_shapes_v2_1 as relations
from prune_v2_1_overrecognition import PRESETS


def main():
    source_models={
        "DEIM-D-FINE":"outputs/v2_deim_runs/v2_symbol_all_expanded_clean_5070ti/checkpoint0399.pth",
        "SAM2.1-tiny":"outputs/models/sam2/sam2.1_hiera_tiny.pt",
        "clef-ROI":"outputs/v2_1_clef_roi_classifier_scan_pseudo/symbol_crop_classifier.pt",
        "OLiMPiC-crop-classifier":"outputs/symbol_crop_classifier/focus_note_acc_rest_scan_aug_1k_e4_grouped/symbol_crop_classifier.pt",
        "SMT":"outputs/ijcv_repro/models/smt-fp-grandstaff/model.safetensors",
        "Zeus":"outputs/ijcv_repro/models/zeus/extracted/zeus-grandstaff-lmx-1.0-2024-02-12.model/weights.h5",
        "Audiveris-default-English-OCR":".local-tools/audiveris/tessdata-4.1.0/eng.traineddata"}
    model_rows=[{"component":name,"path":path,"sha256":sha256(ROOT/path)} for name,path in source_models.items()]
    write_csv(OUT/"A1/model_identifiers.csv",model_rows)
    hash_by_name={r["component"]:r["sha256"] for r in model_rows}
    protocol=[]
    for dataset in ("polish","debussy","olimpic"):
        unit="page image" if dataset=="polish" else "system crop"
        preprocessing="locked shared PNG; Debussy autocontrast cutoff 1% + gamma 3" if dataset=="debussy" else "locked shared PNG; original file hash retained"
        for method in ("rigor","smt","zeus",*([] if dataset=="olimpic" else ["audiveris"])):
            checkpoint={"rigor":source_models["DEIM-D-FINE"],"smt":source_models["SMT"],"zeus":source_models["Zeus"],"audiveris":"Audiveris 5.10.2 bundled defaults with tessdata 4.1.0 default English OCR; language hash in B1_ocr/protocol.json"}[method]
            training={"rigor":"DeepScores detector (1362 train/352 validation images); SAM2 released foundation checkpoint; auxiliary clef ROI trained on 54 pseudo crops from 5 Polish test images; OLiMPiC uses a DeepScores crop classifier", "smt":"released SMT FP-GrandStaff checkpoint, native beKern vocabulary", "zeus":"released Zeus GrandStaff-LMX model; options.json: 400 epochs, seed 42, GrandStaff train/dev", "audiveris":"public application with bundled classifiers; no target fine-tuning in this run"}[method]
            output={"rigor":"semantics JSON -> corrected MusicXML" if dataset!="olimpic" else "frozen official-piano adapter -> native LMX","smt":"native beKern","zeus":"native LMX","audiveris":"all exported MXL segments"}[method]
            resize={"rigor":"DEIM 640, 1280 tiling / 25% overlap; Polish tile, Debussy auto; source run metadata per input", "smt":"model-native resize, per-input scale in original execution metadata; maximum generation length recorded", "zeus":"released options: image height 192, max_width 2000, max_predict_length 700", "audiveris":"public default internal page/grid analysis, exact shared input PNG; no custom image retuning"}[method]
            protocol.append({"dataset":dataset,"method":method,"input_unit":unit,"common_preprocessing":preprocessing,"model_and_checkpoint":checkpoint,"training":training,"model_preprocessing":resize,"output":output,"failure_policy":"all manifest IDs retained; errors produce empty predicted counts with full gold denominator; content and structural conversion statuses separate","intervention":"no manual correction of recognition output"})
    write_csv(OUT/"A1/baseline_protocol.csv",protocol)
    parameters=[]
    for name,param in inspect.signature(relations.build_relations).parameters.items():
        if param.default is inspect.Parameter.empty:
            continue
        parameters.append({"component":"relation_parser","parameter":name,"value":param.default,"selection_provenance":"historical selection provenance not established; current submitted configuration reproduced exactly; prospective rebuttal perturbation does not replace default","evidence":"tools/extract_symbol_shapes_v2_1.py; B3/summary.json; B4/protocol.json"})
    for name,value in PRESETS["balanced"].items():
        parameters.append({"component":"Debussy_postprocess","parameter":name,"value":value,"selection_provenance":"historical preset; used unchanged in all new controlled variants","evidence":"tools/prune_v2_1_overrecognition.py; B3/protocol.json"})
    parameters += [
        {"component":"detector","parameter":"checkpoint","value":source_models["DEIM-D-FINE"],"selection_provenance":"training data verified DeepScores; final checkpoint identity verified. Separate from auxiliary classifiers and reconstruction selection.","evidence":"outputs/v2_deim_ds_all_expanded_clean/summary.json; A1/model_identifiers.csv"},
        {"component":"clef_ROI","parameter":"training_images","value":"Polish test_0000 through test_0004","selection_provenance":"target images used for pseudo-label training; full 48-input exclusion control yields identical event counts","evidence":"A1/clef_roi_training_overlap.json; A1/auxiliary_dependency_summary.json"},
        {"component":"OLiMPiC_crop_fusion","parameter":"conditional_confidence/family_mass","value":"0.55/0.50","selection_provenance":"source-trained classifier; historical log explicitly compares and accepts settings using OLiMPiC test50/50b/50c/50d scores","evidence":"outputs/ijcv_repro/zero_shot_optimization_status_20260711.md"},
        {"component":"OLiMPiC_export","parameter":"note_confidence/rest_confidence/chord_x_tolerance","value":"0.69/0.80/8.0","selection_provenance":"accepted target-evaluation configuration recorded in optimization log","evidence":"outputs/ijcv_repro/zero_shot_optimization_status_20260711.md"},
        {"component":"Debussy_SAM2","parameter":"prompt/positive_contact_weight","value":"method_aligned/0.15","selection_provenance":"confirmed 8.985 submitted result; prompt and postprocess effects separated in new controls; historical source-only selection not established","evidence":"outputs/sam2_staff_aware_probe_support_filter; B5/summary.json"},
        {"component":"Debussy_input","parameter":"autocontrast/gamma","value":"cutoff=1 percent/gamma=3","selection_provenance":"fixed common preprocessing recorded in original manifest; origin of these settings not documented as source-only","evidence":"data/ijcv_samples/debussy-omr-transfer24/manifest.json"},
    ]
    write_csv(OUT/"A1/parameter_provenance.csv",parameters)
    inputs=manifest()
    enriched=[]
    for item in inputs:
        row=dict(item)
        if row["dataset"]=="polish":
            row.update(unit_type="page_image",selection_rule="complete 24-item public test split at dataset revision b3170c8b8f322885b566efe9e264af9328b5603f; all pixels and transcriptions matched",domain_type="public Polish page images",source_metadata="A1/polish_public_split_identity.json")
        elif row["dataset"]=="olimpic":
            row.update(document_id_status="verified official source score ID",domain_type="synthetic",selection_rule="first 200 entries of official synthetic test list, matching staged zzsi/olimpic records; not a mixed synthetic/scanned set",source_metadata="A1/olimpic_domain_identity.json")
        else:
            row.update(domain_type="scanned",sampling_frame_size=491,source_metadata="data/ijcv_samples/debussy-omr-transfer24/manifest.json")
        enriched.append(row)
    write_json(OUT/"A1/evaluation_manifest_enriched.json",{"items":enriched,"lock":"Original G0 IDs and image/gold hashes unchanged; source metadata enriched after verification"})
    write_csv(OUT/"A1/evaluation_manifest_enriched.csv",enriched)
    record_state("A1","audit_completed",items=248,detector_overlap_checked=1714,auxiliary_overlap="5 Polish test images; exclusion control preserves all 48 endpoints",target_parameter_selection="OLiMPiC target score selection documented; historical source-only claim not certified")
    record_state("B1","completed",items=48,scored=48,debussy_success=19,debussy_process_error=5,polish_success=24)
    print("Wrote model identities, baseline protocol, parameter provenance and enriched manifest",flush=True)


if __name__=="__main__":
    main()
