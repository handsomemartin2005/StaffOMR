"""Evaluate B1 and trained direction-three variants on the frozen page panel."""
import argparse
import csv
import hashlib
import json
import runpy
import sys
from collections import Counter
from pathlib import Path

import cv2
import torch

from evaluate_staff_query_b1 import DEST as BASELINE_DIR, anchors, event_token, measure, read_gold, summarize
from staff_query_b1 import B1Reader
from staff_query_accidental_state import B1AccidentalState
from staff_query_b1_refiner import B1DurationFusion, B1EventRefiner, B1PitchFusion, B1TupletDecoder, REFINER_DIR, refine_staff
from staff_query_clef_glyphs import B1ClefGlyphDecoder
from staff_query_data import OUT, ROOT, save
from staff_query_repaired import RepairedReader
from staff_query_stem_duration import B1StemDuration
from staff_query_native_pitch import B1NativePitch
from staff_query_pitch_agreement import PitchAgreement
from staff_query_key_correction import B1KeyCorrection
from staff_ten_per_dataset import MANIFEST, panel


def manuscript_gold():
    reference = {}
    audit = OUT / "selective_base/reference_consistency_audit.csv"
    with audit.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["dataset"] == "MUSCIMA++":
                reference.setdefault(row["page"], Counter())[
                    event_token(row["reviewed"], row["duration"])] += 1
    return reference


def evaluate(variants, output_dir=REFINER_DIR, *, allow_baseline_drift=False):
    agreement_name = "grandstaff_pitch_agreement"
    agreement_requested = agreement_name in variants
    model_variants = [name for name in variants if name != agreement_name]
    if agreement_requested and not {"grandstaff_staff_context_native_spans_pitch",
                                    "grandstaff_staff_context_expanded_spans_pitch"} <= set(model_variants):
        raise ValueError("Pitch agreement needs both trained expert pitch variants")
    proposal_variants = {"grandstaff_staff_context_jitter_proposals",
                         "grandstaff_staff_context_jitter_proposals_r15",
                         "grandstaff_staff_context_jitter_state_proposals_spans_pitch",
                         "grandstaff_staff_context_jitter_state_proposals_r15_spans_pitch"}
    joint_event_variants = {"grandstaff_staff_context_jitter_joint_event_only",
                            "grandstaff_staff_context_jitter_state_native_spans_pitch_joint_event",
                            "grandstaff_staff_context_jitter_joint_event_margin_only",
                            "grandstaff_staff_context_jitter_state_native_spans_pitch_joint_event_margin",
                            "grandstaff_staff_context_jitter_state_native_spans_pitch_joint_event_v2",
                            "grandstaff_staff_context_jitter_state_native_spans_pitch_joint_event_v2_t4",
                            "grandstaff_staff_context_jitter_state_native_spans_pitch_joint_event_v2_t6",
                            "grandstaff_staff_context_gs_joint_event_v3",
                            "grandstaff_staff_context_gs_joint_event_v4",
                            "grandstaff_staff_context_gs_joint_event_v5",
                            "grandstaff_staff_context_gs_joint_event_v6",
                            "grandstaff_staff_context_gs_joint_event_v7_static",
                            "grandstaff_staff_context_gs_joint_event_v8",
                            "grandstaff_staff_context_gs_joint_selector_v9",
                            "grandstaff_staff_context_gs_joint_selector_v10"}
    paths = {}
    for name in model_variants:
        if name == "grandstaff_staff_context_gs_joint_event_v3":
            paths[name] = REFINER_DIR / "grandstaff_refiner" / "joint_event_v3" / "best.pt"
        elif name == "grandstaff_staff_context_gs_joint_event_v4":
            paths[name] = REFINER_DIR / "joint_event_v4" / "best.pt"
        elif name == "grandstaff_staff_context_gs_joint_event_v5":
            paths[name] = REFINER_DIR / "joint_event_v5" / "best.pt"
        elif name == "grandstaff_staff_context_gs_joint_event_v6":
            paths[name] = REFINER_DIR / "joint_event_v6" / "best.pt"
        elif name == "grandstaff_staff_context_gs_joint_event_v7_static":
            paths[name] = REFINER_DIR / "joint_event_v7_static" / "best.pt"
        elif name == "grandstaff_staff_context_gs_joint_event_v8":
            paths[name] = REFINER_DIR / "joint_event_v8" / "best.pt"
        elif name == "grandstaff_staff_context_gs_joint_selector_v9":
            paths[name] = REFINER_DIR / "joint_event_v9_selector" / "best.pt"
        elif name == "grandstaff_staff_context_gs_joint_selector_v10":
            paths[name] = REFINER_DIR / "joint_event_v10_selector" / "best.pt"
        elif name in joint_event_variants:
            checkpoint_name = ("joint_event_v2_t4/best.pt" if name.endswith("_joint_event_v2_t4") else
                               "joint_event_v2_t6/best.pt" if name.endswith("_joint_event_v2_t6") else
                               "joint_event_v2/best.pt" if name.endswith("_joint_event_v2") else
                               "joint_event_margin_calibrated/best.pt" if name.endswith("_margin_only") or
                               name.endswith("_joint_event_margin") else "joint_event_full/best.pt")
            paths[name] = REFINER_DIR / "joint_event_jitter" / checkpoint_name
        elif name in proposal_variants:
            proposal_dir = ("jitter_proposals_r15" if name in {
                "grandstaff_staff_context_jitter_proposals_r15",
                "grandstaff_staff_context_jitter_state_proposals_r15_spans_pitch"} else
                "jitter_proposals")
            paths[name] = REFINER_DIR / proposal_dir / "proposals_rest_full/best.pt"
        else:
            folder = ("aligned_event_pitch_residual" if name.startswith("grandstaff_") and "_event_pitch_residual_" in name else
                      "aligned_event_pitch" if name.startswith("grandstaff_") and "_event_pitch_" in name else
                      "aligned_deep" if name.startswith("grandstaff_") and "_deep_" in name else
                      "aligned_onset" if name.startswith("grandstaff_") and "_onset_" in name else
                      "aligned_full" if name.startswith(("tuplets_", "grandstaff_")) else name)
            paths[name] = (REFINER_DIR / "grandstaff_refiner" / "event_pitch" / "best.pt"
                           if name.startswith("grandstaff_") and "_gs_event_pitch_" in name else
                           REFINER_DIR / "event_pitch_refiner" / folder / "best.pt"
                           if name.startswith("grandstaff_") and "_event_pitch_" in name else
                           REFINER_DIR / folder / "best.pt")
    models = {}
    tuplets = {}
    experts = {}
    expert_readers = {}
    pitch_fusion = {}
    duration_fusion = {}
    clefs = {}
    accidentals = {}
    stems = {}
    native_pitches = {}
    key_corrections = {}
    triplet_corrections = {}
    native_accidentals = set()
    joint_rhythm = set()
    ratios = set()
    group_ratios = set()
    native_rhythm = set()
    checkpoints = {}
    baseline_drift_pages = []
    for name, path in paths.items():
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = B1EventRefiner(**state["options"]).cuda().eval()
        model.load_state_dict(state["model"])
        models[name] = (model, state["threshold"])
        checkpoints[name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 threshold=state["threshold"], step=state["step"])
        if name.startswith("tuplets_"):
            tuplet_path = REFINER_DIR / "tuplets" / (name.removeprefix("tuplets_") + ".pt")
            decoder = B1TupletDecoder(tuplet_path)
            tuplets[name] = decoder
            checkpoints[name]["tuplet"] = dict(sha256=hashlib.sha256(tuplet_path.read_bytes()).hexdigest(),
                                                threshold=decoder.threshold, step=decoder.step)
        if name.startswith("grandstaff_"):
            mode = name.removeprefix("grandstaff_")
            alternate_engraving = mode.startswith("musescore_")
            mode = mode.removeprefix("musescore_")
            context_ablation = mode.removeprefix("staff_context_") if mode.startswith("staff_context_") else None
            context_experts = {
                "events": "staff_context_events",
                "events_phase": "events_phase",
                "no_confidence": "staff_context_events",
                "no_native": "staff_context_events",
                "tile_local": "staff_context_events",
                "native_heat": "staff_context_events_native_heat",
                "jitter": "staff_context_events_jitter",
                "jitter3": "staff_context_events_jitter3",
                "jitter_proposals": "staff_context_events_jitter",
                "jitter_proposals_r15": "staff_context_events_jitter",
                "jitter_state_proposals_spans_pitch": "staff_context_events_jitter",
                "jitter1_state_native_spans_pitch": "staff_context_events_jitter1",
                "jitter1_relation_state_native_spans_pitch": "staff_context_events_jitter1",
                "jitter1_relational_state_native_spans_pitch": "staff_context_events_jitter1",
                "jitter1_global_relation_state_native_spans_pitch": "staff_context_events_jitter1",
                "jitter1_onset_state_native_spans_pitch": "staff_context_events_jitter1",
                "onset_state_native_spans_pitch": "staff_context_events_jitter",
                "jitter_event_pitch_state_native_spans_pitch": "staff_context_events_jitter",
                "jitter_event_pitch_residual_state_native_spans_pitch": "staff_context_events_jitter",
                "gs_event_pitch_state_native_spans_pitch": "staff_context_events_jitter",
                "jitter_deep_state_native_spans_pitch": "staff_context_events_jitter",
                "jitter_state_proposals_r15_spans_pitch": "staff_context_events_jitter",
                "jitter_state": "staff_context_events_jitter",
                "jitter_local_spans_pitch": "staff_context_events_jitter",
                "jitter_state_native_spans_pitch": "staff_context_events_jitter",
                "jitter_state_native_spans_pitch_duration_multiwork_base": "staff_context_events_jitter",
                "jitter_state_native_spans_pitch_duration": "staff_context_events_jitter",
                "jitter_state_native_spans_pitch_duration_joint": "staff_context_events_jitter",
                "jitter_joint_event_only": "staff_context_events_jitter",
                "jitter_state_native_spans_pitch_joint_event": "staff_context_events_jitter",
                "jitter_joint_event_margin_only": "staff_context_events_jitter",
                "jitter_state_native_spans_pitch_joint_event_margin": "staff_context_events_jitter",
                "jitter_state_native_spans_pitch_joint_event_v2": "staff_context_events_jitter",
                "jitter_state_native_spans_pitch_joint_event_v2_t4": "staff_context_events_jitter",
                "jitter_state_native_spans_pitch_joint_event_v2_t6": "staff_context_events_jitter",
                "gs_joint_event_v3": "staff_context_events_jitter",
                "gs_joint_event_v4": "staff_context_events_jitter",
                "gs_joint_event_v5": "staff_context_events_jitter",
                "gs_joint_event_v6": "staff_context_events_jitter",
                "gs_joint_event_v7_static": "staff_context_events_jitter",
                "gs_joint_event_v8": "staff_context_events_jitter",
                "gs_joint_selector_v9": "staff_context_events_jitter",
                "gs_joint_selector_v10": "staff_context_events_jitter",
                "jitter_state_native_spans_pitch_triplet": "staff_context_events_jitter",
                "jitter_state_native_spans_pitch_triplet_groups": "staff_context_events_jitter",
                "jitter_proposals": "staff_context_events_jitter",
                "expanded": "staff_context_expanded",
                "expanded_spans": "staff_context_expanded",
                "expanded_spans_pitch": "staff_context_expanded",
                "jitter_tuplet_replay": "staff_context_events_jitter",
                "native_spans": "staff_context_events_jitter",
                "native_spans_pitch": "staff_context_events_jitter",
                "jitter3_native": "staff_context_events_jitter3",
                "native_spans_pitch_triplet": "staff_context_events_jitter",
                "native_spans_pitch_triplet_groups": "staff_context_events_jitter",
                "native_spans_pitch_calibrated": "staff_context_events_jitter",
                "native_spans_pitch_duration": "staff_context_events_jitter",
                "native_spans_pitch_base_duration": "staff_context_events_jitter",
                "parallel_spans_pitch": "staff_context_events_jitter",
                "evidence_spans_pitch": "staff_context_events_jitter",
                "rendered_span_control": "staff_context_events_jitter",
                "jitter2": "staff_context_events_jitter2",
                "jitter_all": "staff_context_events_jitter1_all",
                "wide2048_jitter1": "staff_context_events_wide2048_jitter1",
                "original_pixels": "staff_context_original_pixels",
                "original_pixels_disabled": "staff_context_original_pixels",
                "original_residual": "staff_context_original_residual",
                "original_residual_disabled": "staff_context_original_residual",
                "rhythm_residual": "staff_context_rhythm_residual",
            }
            if context_ablation is not None and context_ablation not in context_experts:
                raise ValueError(f"Unknown staff-context variant {name}")
            event_expert = context_experts.get(context_ablation)
            joint_event_only = context_ablation == "jitter_joint_event_only"
            if context_ablation == "jitter_all" and not (OUT / "grandstaff_source" / event_expert / "best.pt").is_file():
                # The first all-domain run used the unsuffixed jitter1 directory.
                event_expert = "staff_context_events_jitter1"
            if mode == "native_events":
                event_expert = mode
            if event_expert is not None and not joint_event_only:
                mode = "native_accidental"
            with_stems = mode.startswith("stem_")
            with_joint_rhythm = mode in ("duration_joint_control", "duration_joint_base")
            with_native_rhythm = with_joint_rhythm or mode in ("duration_native", "duration_native_control",
                                          "duration_multiwork", "duration_multiwork_control",
                                          "duration_multiwork_base") or context_ablation == (
                                              "jitter_state_native_spans_pitch_duration_multiwork_base")
            replay_duration = context_ablation in ("native_spans_pitch_duration", "native_spans_pitch_base_duration",
                                                   "jitter_state_native_spans_pitch_duration")
            keep_ratio_duration = context_ablation == "jitter_state_native_spans_pitch_duration_joint"
            replay_pitch = context_ablation in ("native_spans_pitch", "native_spans_pitch_calibrated", "parallel_spans_pitch",
                                                "evidence_spans_pitch", "expanded_spans_pitch",
                                                "native_spans_pitch_triplet", "native_spans_pitch_triplet_groups",
                                                "jitter_state_native_spans_pitch",
                                                "jitter_state_native_spans_pitch_duration_multiwork_base",
                                                "jitter_state_native_spans_pitch_duration",
                                                "jitter_state_native_spans_pitch_duration_joint",
                                                "jitter_state_native_spans_pitch_joint_event",
                                                "jitter_state_native_spans_pitch_joint_event_margin",
                                                "jitter_state_native_spans_pitch_joint_event_v2",
                                                "jitter_state_native_spans_pitch_triplet",
                                                "jitter_state_native_spans_pitch_triplet_groups",
                                                "jitter_state_proposals_r15_spans_pitch",
                                                "jitter_state_proposals_spans_pitch",
                                                "jitter1_state_native_spans_pitch",
                                                "jitter1_relation_state_native_spans_pitch",
                                                "jitter1_relational_state_native_spans_pitch",
                                                "jitter1_global_relation_state_native_spans_pitch",
                                                "jitter1_onset_state_native_spans_pitch",
                                                "onset_state_native_spans_pitch",
                                                "jitter_event_pitch_state_native_spans_pitch",
                                                "jitter_event_pitch_residual_state_native_spans_pitch",
                                                "gs_event_pitch_state_native_spans_pitch",
                                                "jitter_deep_state_native_spans_pitch",
                                                "jitter_local_spans_pitch") or replay_duration
            with_native_pitch = mode == "native_pitch" or replay_pitch
            with_key_correction = mode == "key_correction"
            with_native_accidental = mode == "native_accidental" or with_joint_rhythm or with_key_correction
            jitter1_pitch_variant = context_ablation in {
                "jitter1_state_native_spans_pitch", "jitter1_relation_state_native_spans_pitch",
                "jitter1_relational_state_native_spans_pitch",
                "jitter1_global_relation_state_native_spans_pitch"}
            jitter1_pitch_variant = jitter1_pitch_variant or context_ablation == "jitter1_onset_state_native_spans_pitch"
            onset_pitch_variant = context_ablation == "onset_state_native_spans_pitch"
            event_pitch_variant = context_ablation == "jitter_event_pitch_state_native_spans_pitch"
            event_pitch_variant = event_pitch_variant or context_ablation == "jitter_event_pitch_residual_state_native_spans_pitch"
            event_pitch_variant = event_pitch_variant or context_ablation == "gs_event_pitch_state_native_spans_pitch"
            with_group = (mode == "tuplet_group" or with_native_accidental or
                          (with_native_pitch and not jitter1_pitch_variant))
            with_ratio = mode == "tuplet_ratio" or with_native_rhythm or with_group
            with_accidentals = mode.startswith("accidental_") or with_stems or with_ratio or jitter1_pitch_variant
            fused = ((mode == "fused_pitch" or mode.startswith(("duration_", "tuplet_", "clef_"))
                      or with_accidentals) and not models[name][0].joint_event)
            variant = "events" if fused or mode == "direct_pitch" else mode
            if alternate_engraving:
                variant = "musescore_events"
            if event_expert is not None:
                variant = event_expert
            reader_key = (variant, context_ablation)
            expert_path = OUT / "grandstaff_source" / variant / "best.pt"
            if models[name][0].joint_event and hashlib.sha256(expert_path.read_bytes()).hexdigest() != state.get("expert_sha256"):
                raise ValueError(f"Joint-event checkpoint was trained with a different expert for {name}")
            if reader_key not in expert_readers:
                expert_readers[reader_key] = B1Reader(reader=RepairedReader(print_checkpoint=expert_path))
            experts[name] = expert_readers[reader_key]
            if context_ablation is not None:
                context_model = experts[name].reader.base.model
                context_model.staff_context = context_ablation != "tile_local"
                context_model.staff_context_confidence = context_ablation != "no_confidence"
                context_model.staff_context_native = context_ablation != "no_native"
                if context_ablation in ("original_pixels_disabled", "original_residual_disabled"):
                    context_model.original_staff_pixels = False
            checkpoints[name]["print_expert"] = dict(sha256=hashlib.sha256(expert_path.read_bytes()).hexdigest(),
                                                      threshold=experts[name].reader.base.threshold)
            if mode == "direct_pitch":
                pitch_fusion[name] = B1PitchFusion()
            if fused:
                gate = REFINER_DIR / "pitch_fusion/best.pt"
                pitch_fusion[name] = B1PitchFusion(gate)
                checkpoints[name]["pitch_fusion"] = dict(sha256=hashlib.sha256(gate.read_bytes()).hexdigest(),
                                                         threshold=pitch_fusion[name].threshold)
            if (mode.startswith("duration_") or keep_ratio_duration or context_ablation ==
                    "jitter_state_native_spans_pitch_duration_multiwork_base"):
                if with_native_rhythm:
                    special_base = context_ablation == "jitter_state_native_spans_pitch_duration_multiwork_base"
                    label = "base_duration" if special_base else (
                        "rendered_control" if mode.endswith("_control") else "aligned")
                    directory = REFINER_DIR / "native_rhythm"
                    if special_base or mode.startswith("duration_multiwork") or mode == "duration_joint_base":
                        directory /= "multiwork"
                    if mode in ("duration_multiwork_base", "duration_joint_base"):
                        label = "base_duration"
                    path = directory / label / "best.pt"
                    native_rhythm.add(name)
                elif keep_ratio_duration:
                    path = REFINER_DIR / "duration_fusion/jitter_state_keep_ratio/wide/best.pt"
                else:
                    path = REFINER_DIR / "duration_fusion" / mode.removeprefix("duration_") / "best.pt"
                use_refined = (with_joint_rhythm or keep_ratio_duration or context_ablation ==
                               "jitter_state_native_spans_pitch_duration_multiwork_base")
                duration_fusion[name] = B1DurationFusion(
                    path, use_refined=use_refined,
                    expert_checkpoint=expert_path if keep_ratio_duration else None)
                if keep_ratio_duration or context_ablation == "jitter_state_native_spans_pitch_duration_multiwork_base":
                    duration_fusion[name].apply_before_tuplets = True
                if with_joint_rhythm:
                    joint_rhythm.add(name)
                checkpoints[name]["duration_fusion"] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                                            threshold=duration_fusion[name].threshold,
                                                            use_refined=duration_fusion[name].use_refined)
            if mode.startswith(("tuplet_", "clef_")) or with_accidentals:
                label = mode.removeprefix("tuplet_") if mode.startswith("tuplet_") and not with_ratio else "marks"
                path = REFINER_DIR / "tuplet_marks" / (label + ".pt")
                ratio_path = path.with_name("ratio.pt") if with_ratio else None
                group_file = ("group_ratio_replay.pt" if context_ablation == "jitter_tuplet_replay"
                              else "group_ratio.pt")
                group_path = path.with_name(group_file) if with_group else None
                span_path = None
                if ((replay_pitch and not jitter1_pitch_variant) or
                        context_ablation in ("native_spans", "rendered_span_control", "expanded_spans")):
                    span_file = {"rendered_span_control": "rendered_span_control.pt",
                                 "parallel_spans_pitch": "parallel_spans.pt",
                                 "evidence_spans_pitch": "ratio_evidence_spans.pt"}.get(context_ablation, "native_spans.pt")
                    span_path = path.with_name(span_file)
                    if context_ablation.startswith("expanded_"):
                        span_path = path.parent / checkpoints[name]["print_expert"]["sha256"] / span_file
                tuplets[name] = B1TupletDecoder(path, ratio_path, group_path, expert_checkpoint=expert_path,
                                              native_span_checkpoint=span_path)
                if span_path is not None:
                    checkpoints[name]["native_spans"] = dict(
                        sha256=hashlib.sha256(span_path.read_bytes()).hexdigest(),
                        threshold=tuplets[name].native_threshold, step=tuplets[name].native_step)
                if context_ablation in ("native_spans_pitch_triplet", "native_spans_pitch_triplet_groups",
                                        "jitter_state_native_spans_pitch_triplet",
                                        "jitter_state_native_spans_pitch_triplet_groups"):
                    from staff_query_triplet_correction import B1TripletCorrection
                    directory = ("triplet_group_completion" if context_ablation.endswith("_groups")
                                 else "triplet_correction")
                    correction_path = REFINER_DIR / directory / "best.pt"
                    correction = B1TripletCorrection(correction_path, expert=expert_path, span=span_path)
                    triplet_corrections[name] = correction
                    checkpoints[name]["triplet_correction"] = dict(
                        sha256=hashlib.sha256(correction_path.read_bytes()).hexdigest(),
                        thresholds=correction.thresholds, step=correction.step)
                if replay_duration:
                    duration_name = "base.pt" if replay_duration else "best.pt"
                    duration_path = REFINER_DIR / "native_rhythm/multiwork/replayed_duration" / duration_name
                    duration_fusion[name] = B1DurationFusion(duration_path, use_refined=True,
                                                            expert_checkpoint=expert_path, span_checkpoint=span_path)
                    checkpoints[name]["duration_fusion"] = dict(
                        sha256=hashlib.sha256(duration_path.read_bytes()).hexdigest(),
                        threshold=duration_fusion[name].threshold, use_refined=True)
                checkpoints[name]["tuplet"] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                                    threshold=tuplets[name].threshold, step=tuplets[name].step)
                if ratio_path is not None:
                    if not with_native_rhythm and not with_group:
                        ratios.add(name)
                    checkpoints[name]["tuplet_ratio"] = dict(sha256=hashlib.sha256(ratio_path.read_bytes()).hexdigest(),
                                                              thresholds=tuplets[name].ratio_thresholds, step=tuplets[name].ratio_step)
                if group_path is not None:
                    if not with_native_pitch and not with_native_accidental:
                        group_ratios.add(name)
                    checkpoints[name]["group_ratio"] = dict(sha256=hashlib.sha256(group_path.read_bytes()).hexdigest(),
                                                             thresholds=tuplets[name].group_thresholds, step=tuplets[name].group_step)
            if mode.startswith("clef_") or with_accidentals:
                filename = "best.pt" if mode == "clef_glyph" else "inline.pt"
                path = REFINER_DIR / "clef_glyphs" / filename
                clefs[name] = B1ClefGlyphDecoder(path)
                checkpoints[name]["clef"] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                                  threshold=clefs[name].threshold, step=clefs[name].step)
            if with_accidentals:
                label = ("local" if context_ablation is not None and context_ablation.startswith("jitter_local") else
                         "state" if with_stems or with_ratio or jitter1_pitch_variant else
                         mode.removeprefix("accidental_"))
                directory = REFINER_DIR / "accidental_state"
                if (context_ablation is not None and
                        (context_ablation.startswith(("jitter_state", "jitter_local")) or
                         onset_pitch_variant or event_pitch_variant)):
                    directory /= "jitter"
                elif jitter1_pitch_variant:
                    directory /= "jitter1"
                filename = ("relation_state.pt" if context_ablation ==
                            "jitter1_relation_state_native_spans_pitch" else label + ".pt")
                if context_ablation == "jitter1_relational_state_native_spans_pitch":
                    filename = "relational_residual_state.pt"
                if context_ablation == "jitter1_global_relation_state_native_spans_pitch":
                    filename = "global_relational_state.pt"
                path = directory / filename
                residual_root = path.parent / "local" if label == "local" else path.parent
                residual_path = residual_root / "native/best.pt"
                residual = residual_path if with_native_accidental and residual_path.is_file() else None
                accidentals[name] = B1AccidentalState(
                    path, residual, expert_sha256=checkpoints[name]["print_expert"]["sha256"])
                checkpoints[name]["accidentals"] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                                         threshold=accidentals[name].threshold)
                if residual is not None:
                    native_accidentals.add(name)
                    checkpoints[name]["native_accidentals"] = dict(sha256=hashlib.sha256(residual.read_bytes()).hexdigest(),
                                                                   threshold=accidentals[name].residual.threshold)
                if with_key_correction:
                    key_path = REFINER_DIR / "key_correction/best.pt"
                    key_corrections[name] = B1KeyCorrection(key_path, accidentals[name].residual)
                    checkpoints[name]["key_correction"] = dict(sha256=hashlib.sha256(key_path.read_bytes()).hexdigest(),
                                                                 thresholds=key_corrections[name].thresholds)
            if with_stems:
                path = REFINER_DIR / "stem_duration" / (mode.removeprefix("stem_") + ".pt")
                stems[name] = B1StemDuration(path)
                checkpoints[name]["stem_duration"] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                                           threshold=stems[name].threshold)
            if with_native_pitch:
                digest = checkpoints[name]["print_expert"]["sha256"]
                directory = REFINER_DIR / "native_pitch"
                if replay_pitch:
                    directory /= digest
                path = directory / ("calibrated.pt" if context_ablation == "native_spans_pitch_calibrated" else "best.pt")
                native_pitches[name] = B1NativePitch(path, expert_sha256=digest)
                checkpoints[name]["native_pitch"] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                                           threshold=native_pitches[name].threshold,
                                                           step=native_pitches[name].step)
                if native_pitches[name].change_thresholds is not None:
                    checkpoints[name]["native_pitch"]["change_thresholds"] = native_pitches[name].change_thresholds.tolist()
    agreement = None
    if agreement_requested:
        digests = [checkpoints[name]["print_expert"]["sha256"] for name in
                   ("grandstaff_staff_context_native_spans_pitch",
                    "grandstaff_staff_context_expanded_spans_pitch")]
        pitch_paths = [REFINER_DIR / "native_pitch" / digest / "best.pt" for digest in digests]
        selection_path = REFINER_DIR / "pitch_agreement" / "best.pt"
        agreement = PitchAgreement(selection_path, pitch_paths)
        checkpoints[agreement_name] = dict(sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),
                                           threshold=agreement.threshold,
                                           pitch_sha256=[hashlib.sha256(path.read_bytes()).hexdigest()
                                                         for path in pitch_paths])
    manuscript = manuscript_gold()
    reader = B1Reader()
    use_weak = any(model.proposals for model, _ in models.values())
    use_rhythm_context = bool(tuplets) or any(model.rhythm_context for model, _ in models.values())
    rows = []
    totals = {}
    for page in panel():
        dataset, name = page["dataset"], page["page"]
        counts = {method: Counter() for method in ("B1", *models, *((agreement_name,) if agreement_requested else ()))}
        for index, item in enumerate(page["items"]):
            baseline, context, hand = reader.predict(ROOT / item["image"], return_context=True,
                                                     rhythm_context=use_rhythm_context)
            reference = read_gold(item, name, manuscript)
            previous = json.loads((BASELINE_DIR / "predictions" / dataset / name / f"{index:02}.json").read_bytes())
            if previous["item"] != item:
                raise ValueError(f"Baseline manifest differs on {dataset}/{name}/{index}")
            archived = previous["B1"]
            fields = ("staff", "x", "y", "pitch", "duration", "attributes")
            signature = lambda events: [tuple(event[k] for k in fields) for event in events]
            if signature(baseline) != signature(archived) and not allow_baseline_drift:
                raise ValueError(f"Baseline event replay differs on {dataset}/{name}/{index}")
            if signature(baseline) != signature(archived):
                baseline_drift_pages.append(dict(dataset=dataset, page=name, item=index,
                                                 live_events=len(baseline), archived_events=len(archived)))
            if use_weak:
                replayed, weak_context, _ = reader.predict(ROOT / item["image"], return_context=True,
                                                          include_weak=True)
                if signature(baseline) != signature(replayed):
                    raise ValueError(f"Weak-candidate extraction changed B1 on {dataset}/{name}/{index}")
            counts["B1"].update(measure(reference, baseline))
            if reference is not None:
                # With arbitrary pitched-note labels, only the original durations
                # and the note/rest split limit the achievable event matches.
                gold_by_duration = Counter()
                for (pitch, duration), count in reference.items():
                    gold_by_duration[(pitch == "R", duration)] += count
                proposals = Counter((e["pitch"] == "R", event_token(e["pitch"], e["duration"])[1])
                                    for e in baseline)
                counts["B1"]["pitch_oracle_matches"] += (gold_by_duration & proposals).total()
            predictions = {"B1": baseline}
            original_anchors = anchors(baseline)
            old_anchors = set(original_anchors)
            weak_anchors = (set(anchors([event for staff in weak_context for event in staff["events"]
                                         if not event["kept"]])) if use_weak else set())
            expert_contexts = {}
            for variant, (model, threshold) in models.items():
                inference_context = weak_context if model.proposals else context
                if variant in experts and not hand:
                    expert = experts[variant]
                    context_key = (expert, model.proposals)
                    if context_key not in expert_contexts:
                        _, expert_context, expert_hand = expert.predict(ROOT / item["image"], return_context=True,
                                                                         include_weak=model.proposals,
                                                                         capture_event_pitch=True,
                                                                         rhythm_context=bool(duration_fusion or tuplets))
                        if expert_hand:
                            raise ValueError(f"Print-expert routing differs on {dataset}/{name}/{index}")
                        expert_contexts[context_key] = expert_context
                    inference_context = expert_contexts[context_key]
                events = [event for staff in inference_context
                          for event in refine_staff(model, staff, hand, threshold, tuplets.get(variant),
                                                    pitch_fusion.get(variant), duration_fusion.get(variant),
                                                    clefs.get(variant), accidentals.get(variant), stems.get(variant),
                                                    native_pitches.get(variant), key_corrections.get(variant),
                                                    triplet_correction=triplet_corrections.get(variant),
                                                    record_pitch_support=agreement_requested and variant in {
                                                        "grandstaff_staff_context_native_spans_pitch",
                                                        "grandstaff_staff_context_expanded_spans_pitch"})]
                predictions[variant] = events
                if variant in experts and not hand:
                    counts[variant].update(measure(reference, events))
                    counts[variant]["candidate_delta"] += len(events) - len(baseline)
                    continue
                emitted = anchors(events)
                retained = [event for event, anchor in zip(events, emitted, strict=True)
                            if anchor in old_anchors]
                additions = set(emitted) - old_anchors
                if (anchors(retained) != original_anchors or len(additions) != len(events) - len(retained)
                        or additions - weak_anchors or (additions and not model.proposals)):
                    raise ValueError(f"Candidate mismatch on {dataset}/{name}/{index}")
                measured = measure(reference, events)
                counts[variant].update(measured)
                counts[variant]["added"] += len(additions)
                if model.proposals and reference is not None:
                    counts[variant]["addition_joint_matches"] += measured["joint"] - measure(reference, retained)["joint"]
                counts[variant]["changed"] += sum(old["pitch"] != new["pitch"]
                                                  for old, new in zip(baseline, retained, strict=True))
                counts[variant]["duration_changed"] += sum(old["duration"] != new["duration"]
                                                           for old, new in zip(baseline, retained, strict=True))
            if agreement_requested:
                primary_name = "grandstaff_staff_context_native_spans_pitch"
                secondary_name = "grandstaff_staff_context_expanded_spans_pitch"
                if primary_name in predictions and secondary_name in predictions:
                    primary = predictions[primary_name]
                    merged = agreement.merge(primary, predictions[secondary_name])
                    if anchors(primary) != anchors(merged) or any(
                            old["duration"] != new["duration"]
                            for old, new in zip(primary, merged, strict=True)):
                        raise ValueError("Pitch arbitration changed event positions or durations")
                    predictions[agreement_name] = merged
                    counts[agreement_name].update(measure(reference, merged))
            if "aligned_full" in predictions:
                fixed_pitches = [event["pitch"] for event in predictions["aligned_full"]]
                for variant, (model, _) in models.items():
                    if (model.rhythm_context or variant in tuplets) and variant not in experts and model.grammar and model.attention:
                        if [event["pitch"] for event in predictions[variant]] != fixed_pitches:
                            raise ValueError(f"Rhythm context changed pitch on {dataset}/{name}/{index}")
            if "grandstaff_events" in predictions:
                original = predictions["grandstaff_events"]
                for variant in pitch_fusion:
                    if experts[variant] is not experts["grandstaff_events"]:
                        continue
                    updated = predictions[variant]
                    fixed_duration = variant not in duration_fusion and variant not in tuplets
                    if anchors(original) != anchors(updated) or (fixed_duration and
                            [e["duration"] for e in original] != [e["duration"] for e in updated]):
                        raise ValueError(f"Pitch fusion changed event positions or durations on {dataset}/{name}/{index}")
            if "grandstaff_fused_pitch" in predictions:
                original = predictions["grandstaff_fused_pitch"]
                rhythmic = (set(duration_fusion) | (set(tuplets) & set(pitch_fusion))) - set(clefs)
                for variant in rhythmic:
                    if [e["pitch"] for e in original] != [e["pitch"] for e in predictions[variant]]:
                        raise ValueError(f"Duration fusion changed pitch on {dataset}/{name}/{index}")
            if "grandstaff_tuplet_marks" in predictions:
                reference_durations = [event["duration"] for event in predictions["grandstaff_tuplet_marks"]]
                for variant in clefs:
                    if (experts[variant] is experts["grandstaff_tuplet_marks"]
                            and variant not in stems and variant not in ratios and variant not in native_rhythm
                            and variant not in group_ratios and variant not in native_pitches
                            and variant not in native_accidentals
                            and [e["duration"] for e in predictions[variant]] != reference_durations):
                        raise ValueError(f"Clef conditioning changed durations on {dataset}/{name}/{index}")
            if "grandstaff_accidental_state" in predictions:
                reference_pitches = [event["pitch"] for event in predictions["grandstaff_accidental_state"]]
                for variant in stems:
                    if [e["pitch"] for e in predictions[variant]] != reference_pitches:
                        raise ValueError(f"Stem duration changed pitch on {dataset}/{name}/{index}")
            for variant in ratios | group_ratios:
                parent = ("grandstaff_tuplet_ratio" if variant in group_ratios else
                          variant.removesuffix("tuplet_ratio") + "accidental_state")
                if parent not in predictions:
                    continue
                original, updated = predictions[parent], predictions[variant]
                if anchors(original) != anchors(updated) or any(
                        a["pitch"] != b["pitch"] or a["attributes"][:3] != b["attributes"][:3]
                        or a["attributes"][4:] != b["attributes"][4:]
                        for a, b in zip(original, updated, strict=True)):
                    raise ValueError(f"Tuplet ratio changed other event attributes on {dataset}/{name}/{index}")
            if "grandstaff_tuplet_group" in predictions:
                original = predictions["grandstaff_tuplet_group"]
                for variant in set(native_pitches) | (native_accidentals - joint_rhythm):
                    if experts[variant] is not experts["grandstaff_tuplet_group"]:
                        continue
                    updated = predictions[variant]
                    if anchors(original) != anchors(updated) or any(
                            a["duration"] != b["duration"] or (a["pitch"] == "R") != (b["pitch"] == "R")
                            for a, b in zip(original, updated, strict=True)):
                        raise ValueError(f"Native pitch changed other event fields on {dataset}/{name}/{index}")
            if "grandstaff_tuplet_ratio" in predictions:
                original = predictions["grandstaff_tuplet_ratio"]
                for variant in native_rhythm - joint_rhythm:
                    updated = predictions[variant]
                    if anchors(original) != anchors(updated) or [e["pitch"] for e in original] != [e["pitch"] for e in updated]:
                        raise ValueError(f"Duration decoding changed event detection or pitch on {dataset}/{name}/{index}")
            if "grandstaff_native_accidental" in predictions:
                original = predictions["grandstaff_native_accidental"]
                for variant in joint_rhythm:
                    updated = predictions[variant]
                    if anchors(original) != anchors(updated) or any(
                            a["pitch"] != b["pitch"] or (duration_fusion[variant].keep_ratio and
                            a["attributes"][3] != b["attributes"][3])
                            for a, b in zip(original, updated, strict=True)):
                        raise ValueError(f"Joint duration decoding changed pitch or protected ratios on {dataset}/{name}/{index}")
            for span_variant in ("grandstaff_staff_context_native_spans", "grandstaff_staff_context_expanded_spans"):
                pitch_variant = span_variant + "_pitch"
                if not {span_variant, pitch_variant} <= predictions.keys():
                    continue
                before = predictions[span_variant]
                after = predictions[pitch_variant]
                if anchors(before) != anchors(after) or any(
                        a["duration"] != b["duration"] or a["attributes"][:4] != b["attributes"][:4]
                        or a["attributes"][5:] != b["attributes"][5:]
                        for a, b in zip(before, after, strict=True)):
                    raise ValueError(f"Pitch replay changed event positions or non-pitch attributes on {dataset}/{name}/{index}")
            if {"grandstaff_staff_context_expanded", "grandstaff_staff_context_expanded_spans"} <= predictions.keys():
                before = predictions["grandstaff_staff_context_expanded"]
                after = predictions["grandstaff_staff_context_expanded_spans"]
                if anchors(before) != anchors(after) or any(
                        a["pitch"] != b["pitch"] or a["attributes"][:3] != b["attributes"][:3]
                        or a["attributes"][4:] != b["attributes"][4:]
                        for a, b in zip(before, after, strict=True)):
                    raise ValueError(f"Span replay changed event positions or non-ratio attributes on {dataset}/{name}/{index}")
            pitch_baseline = "grandstaff_staff_context_native_spans_pitch"
            for triplet_variant in triplet_corrections:
                if pitch_baseline not in predictions:
                    continue
                before, after = predictions[pitch_baseline], predictions[triplet_variant]
                if anchors(before) != anchors(after) or any(
                        a["pitch"] != b["pitch"] or a["attributes"][:3] != b["attributes"][:3]
                        or a["attributes"][4:] != b["attributes"][4:]
                        for a, b in zip(before, after, strict=True)):
                    raise ValueError(f"Triplet correction changed non-ratio attributes on {dataset}/{name}/{index}")
            for duration_variant in ("grandstaff_staff_context_native_spans_pitch_duration",
                                     "grandstaff_staff_context_native_spans_pitch_base_duration"):
                if "grandstaff_staff_context_native_spans_pitch" not in predictions or duration_variant not in predictions:
                    continue
                before = predictions["grandstaff_staff_context_native_spans_pitch"]
                after = predictions[duration_variant]
                if anchors(before) != anchors(after) or any(
                        a["pitch"] != b["pitch"] or a["attributes"][0] != b["attributes"][0]
                        or (duration_fusion[duration_variant].keep_ratio and a["attributes"][3] != b["attributes"][3])
                        for a, b in zip(before, after, strict=True)):
                    raise ValueError(f"Duration replay changed event positions or pitch on {dataset}/{name}/{index}")
            save(output_dir / "predictions" / dataset / name / f"{index:02}.json", predictions)
        entry = totals.setdefault(dataset, dict(unit=page["unit"], pages=0, inputs=0,
                                               scores={method: Counter() for method in counts}))
        entry["pages"] += 1
        entry["inputs"] += len(page["items"])
        for method, values in counts.items():
            entry["scores"][method].update(values)
        rows.append(dict(dataset=dataset, page=name, scores={m: summarize(c) for m, c in counts.items()}))
        scores = {m: round(c["joint_f1"], 2) for m, c in rows[-1]["scores"].items() if "joint_f1" in c}
        print(dataset, name, scores or "No joint event reference", flush=True)
    for entry in totals.values():
        entry["scores"] = {m: summarize(c) for m, c in entry["scores"].items()}
    save(output_dir / "report.json",
         dict(manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
              checkpoints=checkpoints, datasets=totals, pages=rows,
              baseline_drift_pages=baseline_drift_pages))


def compare_external(output_dir=REFINER_DIR, *, allow_baseline_drift=False):
    """Replay all variants with the published comparison's visible-event references."""
    directory = ROOT / "outputs/external_comparison_v1"
    sys.path.insert(0, str(directory))
    read = runpy.run_path(str(directory / "score.py"))["read"]
    report = json.loads((output_dir / "report.json").read_bytes())
    frozen = {(p["dataset"], p["page"]): p["items"] for p in panel()}
    sources = json.loads((directory / "manifest.json").read_bytes())
    manuscript = manuscript_gold()
    with (directory / "per_image.csv").open(encoding="utf-8-sig", newline="") as handle:
        official = {(r["id"], r["method"]): r for r in csv.DictReader(handle)}
    predictions = {}
    oracle = {}
    baseline_drift = []
    for item in sources:
        dataset, page = item["dataset"], item["page"]
        index = next(i for i, source in enumerate(frozen[dataset, page])
                     if source["image_sha256"] == item["image_sha256"]
                     and source["reference_sha256"] == item["reference_sha256"])
        baseline = official[item["id"], "B1"]
        path = output_dir / "predictions" / dataset / page / f"{index:02}.json"
        versions = json.loads(path.read_bytes())
        gold = manuscript[page] if dataset == "MUSCIMA++" else read(directory / baseline["ref"])[0]
        counts = predictions.setdefault(dataset, {method: Counter() for method in versions})
        fixed_anchors = set(anchors(versions["B1"]))
        for method, events in versions.items():
            measured = measure(gold, events)
            if method == "B1":
                expected = [int(float(baseline[key])) for key in ("tp", "fp", "fn")]
                actual = [measured["joint"], measured["predicted"] - measured["joint"],
                          measured["gold"] - measured["joint"]]
                if actual != expected and not allow_baseline_drift:
                    raise ValueError(f"External baseline mismatch on {item['id']}: {actual} != {expected}")
                if actual != expected:
                    baseline_drift.append(dict(id=item["id"], live=actual, archived=expected))
                pred = Counter(event_token(event["pitch"], event["duration"]) for event in events)
                gold_rhythm = Counter()
                pred_rhythm = Counter()
                for (pitch, duration), count in gold.items():
                    gold_rhythm[(pitch == "R", duration)] += count
                for (pitch, duration), count in pred.items():
                    pred_rhythm[(pitch == "R", duration)] += count
                oracle.setdefault(dataset, Counter()).update(
                    gold=measured["gold"], predicted=measured["predicted"],
                    pitch=(gold_rhythm & pred_rhythm).total(), duration=measured["pitch"])
            elif len(events) > len(versions["B1"]):
                retained = [event for event, anchor in zip(events, anchors(events), strict=True)
                            if anchor in fixed_anchors]
                measured["added"] = len(events) - len(retained)
                measured["addition_joint_matches"] = measured["joint"] - measure(gold, retained)["joint"]
            counts[method].update(measured)
    report["external_protocol"] = {d: {m: summarize(c) for m, c in counts.items()}
                                   for d, counts in predictions.items()}
    report["external_protocol"]["MUSCIMA++"] = report["datasets"]["MUSCIMA++"]["scores"]
    report["external_baseline_drift"] = baseline_drift
    report["fixed_B1_oracle_f1"] = {d: {"pitch_only": 200*c["pitch"]/(c["gold"]+c["predicted"]),
                                      "duration_only": 200*c["duration"]/(c["gold"]+c["predicted"])}
                                    for d, c in oracle.items()}
    save(output_dir / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-only", action="store_true", help="Rescore existing frozen predictions")
    parser.add_argument("--output-dir", type=Path, default=REFINER_DIR,
                        help="Write this panel run separately from the existing report")
    parser.add_argument("--allow-baseline-drift", action="store_true",
                        help="Record archived-versus-live baseline differences and continue the fixed-panel run")
    parser.add_argument("variants", nargs="*",
                        default=["aligned_full", "aligned_no_attention", "aligned_no_grammar"])
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    if not arguments.external_only:
        with torch.inference_mode():
            evaluate(arguments.variants, arguments.output_dir,
                     allow_baseline_drift=arguments.allow_baseline_drift)
    compare_external(arguments.output_dir, allow_baseline_drift=arguments.allow_baseline_drift)
