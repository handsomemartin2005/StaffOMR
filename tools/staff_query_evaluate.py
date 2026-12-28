"""Transcribe images, freeze predictions, then evaluate with the existing event metric."""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import torch
import cv2
import numpy as np

from rebuttal_metrics import musicxml_element_events,multiset_counts,xml_root
from staff_query_data import CORPUS, OUT, ROOT, TYPES, RATIOS, strips, split, save
from staff_query_model import EventNet, Headers, predict_strip
from score_cycle_evaluate import write_csv


def score_xml(events):
    """Export each visible staff as a separate part. Full bar and voice inference is pending."""
    root=ET.Element("score-partwise",version="4.0")
    partlist=ET.SubElement(root,"part-list")
    for staff in sorted({e["staff"] for e in events} or {1}):
        tag="P"+str(staff)
        ET.SubElement(ET.SubElement(partlist,"score-part",id=tag),"part-name").text="Staff "+str(staff)
        bar=ET.SubElement(ET.SubElement(root,"part",id=tag),"measure",number="1")
        seq=sorted((e for e in events if e["staff"]==staff),key=lambda e:(e["x"],e["y"]))
        divisions=math.lcm(*(Fraction(e["duration"]).denominator for e in seq)) if seq else 1
        ET.SubElement(ET.SubElement(bar,"attributes"),"divisions").text=str(divisions)
        previous_x=-100
        for event in seq:
            note=ET.SubElement(bar,"note")
            p=event["pitch"]
            duration=Fraction(event["duration"])
            if not duration:
                ET.SubElement(note,"grace")
            if abs(event["x"]-previous_x)<4:
                ET.SubElement(note,"chord")
            else:
                previous_x=event["x"]
            if p=="R":
                ET.SubElement(note,"rest")
            else:
                pitch=ET.SubElement(note,"pitch")
                name,octave=p.split("@")
                ET.SubElement(pitch,"step").text=name[0]
                ET.SubElement(pitch,"alter").text=name[1:]
                ET.SubElement(pitch,"octave").text=octave
            if duration:
                ET.SubElement(note,"duration").text=str(int(duration*divisions))
            _,typ,dots,ratio,*_=event["attributes"]
            ET.SubElement(note,"type").text=TYPES[typ]
            for _ in range(dots):
                ET.SubElement(note,"dot")
            if ratio:
                tm=ET.SubElement(note,"time-modification")
                actual,normal=RATIOS[ratio]
                ET.SubElement(tm,"actual-notes").text=str(actual)
                ET.SubElement(tm,"normal-notes").text=str(normal)
    return ET.ElementTree(root)


class Transcriber:
    def __init__(self,with_hand=True,glimpse=None):
        self.glimpse=glimpse
        self.header=Headers()
        self.model=EventNet().cuda().eval()
        c=torch.load(OUT/"best.pt",weights_only=True,map_location="cuda")
        self.model.load_state_dict(c["model"])
        self.threshold=c["threshold"]
        self.hand=None
        if with_hand:
            hand=torch.load(OUT/"hand.pt",weights_only=True,map_location="cuda")
            self.hand=EventNet().cuda().eval()
            self.hand.load_state_dict(hand["model"])
            self.hand_threshold=hand["threshold"]

    @torch.inference_mode()
    def predict(self,image,trace_dir=None):
        if trace_dir is not None:
            if self.glimpse is not None:
                raise ValueError("Raw query tracing requires the baseline recognizer")
            trace_dir=Path(trace_dir)
            trace_dir.mkdir(parents=True,exist_ok=True)
        gray=cv2.imread(str(image),0)
        scanned=self.hand is not None and np.percentile(gray,75)<245
        model=self.hand if scanned else self.model
        threshold=self.hand_threshold if scanned else self.threshold
        staffs=strips(image,normalize_paper=True,track_lines=scanned,with_warp=self.glimpse is not None or trace_dir is not None)
        if self.glimpse is not None:
            from staff_query_glimpse import original_ink
            ink=original_ink(gray)
        events=[]
        if staffs:
            mem=self.header([im for im,_ in staffs])
            for i,(im,geometry) in enumerate(staffs):
                left,mid,scale=geometry[:3]
                if self.glimpse is None:
                    trace=None
                    if trace_dir is not None:
                        def trace(arrays):
                            offset=geometry[3]
                            np.savez_compressed(trace_dir/f"staff_{i+1:02}.npz",**arrays,
                                left=left,mid=mid,scale=scale,threshold=threshold,staff=i+1,
                                vertical=np.zeros(im.shape[1],dtype=np.float32) if offset is None else offset)
                    candidates=predict_strip(model,im,mem[i:i+1],trace=trace)
                else:
                    candidates=self.glimpse.strip(model,im,mem[i:i+1],threshold,ink,geometry,scanned)
                for conf,p,d,x,y,row in candidates:
                    if conf>=threshold:
                        events.append(dict(staff=i+1,x=x,y=y,source_x=x/scale+left,source_y=(y-64)/scale+mid,
                                           pitch=p,duration=str(d),confidence=conf,attributes=row))
        return events


def metric(path,reference):
    pred=musicxml_element_events(xml_root(path),implicit_rest=False)
    gold=musicxml_element_events(xml_root(reference),implicit_rest=False)
    return dict(gold=len(gold),predicted=len(pred),**{k:multiset_counts(gold,pred,k)["matches"]
                for k in ("joint","duration","pitch")})


def selection(include_confirmation=False):
    original=json.loads((ROOT/"outputs/score_cycle_ten/split.json").read_text())["test"]
    rows=[dict(r,suite="ten") for r in original]
    # Additional source documents come from the archived benchmark, fixed without scores.
    with (ROOT/"outputs/rebuttal_20261025/G0/evaluation_manifest.csv").open(encoding="utf-8-sig") as f:
        candidates=list(csv.DictReader(f))
    ids={r["group"] for r in original}
    rng=random.Random(650043)
    for domain,count in [("olimpic",40),("debussy",10)]:
        pool=[r for r in candidates if r["dataset"]==domain and r["document_id"] not in ids]
        for r in rng.sample(pool,count):
            name=r["sample_id"]
            if domain=="debussy":
                base=ROOT/"outputs/rebuttal_20261025/B3/variants/full"/name/"score.musicxml"
                ref=ROOT/r["gold"]
            else:
                base=ROOT/"outputs/rebuttal_20261025/B2/adapted/olimpic"/name/"rigor.musicxml"
                ref=base.with_name("reference.musicxml")
            rows.append(dict(name=name,domain=domain,group=r["document_id"],image=r["image"],
                             baseline=str(base.relative_to(ROOT)),reference=str(ref.relative_to(ROOT)),suite="extra50",
                             image_sha256=r["image_sha256"]))
    if include_confirmation:
        used={r["group"] for r in rows}
        for r in candidates:
            if r["dataset"]=="debussy" and r["document_id"] not in used:
                name=r["sample_id"]
                base=ROOT/"outputs/rebuttal_20261025/B3/variants/full"/name/"score.musicxml"
                rows.append(dict(name=name,domain="debussy",group=r["document_id"],image=r["image"],
                                 baseline=str(base.relative_to(ROOT)),reference=r["gold"],suite="confirmation",
                                 image_sha256=r["image_sha256"]))
        for sample in split()["holdout"]:
            path=CORPUS/sample
            if sample.split("/")[1] not in used:
                rows.append(dict(name=sample.replace("/","_"),domain="olimpic",group=sample.split("/")[1],
                                 image=str(path.with_suffix(".png").relative_to(ROOT)),reference=str(path.with_suffix(".musicxml").relative_to(ROOT)),
                                 baseline=None,suite="confirmation",image_sha256=hashlib.sha256(path.with_suffix(".png").read_bytes()).hexdigest()))
    return rows


def evaluate(print_only=False):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rows=selection(include_confirmation=not print_only)
    train_ids={s.split("/")[1] for s in split()["train"]}
    dev_ids={s.split("/")[1] for s in split()["validation"]}
    assert not (train_ids&dev_ids or (train_ids|dev_ids)&{r["group"] for r in rows})
    dest_root=OUT if print_only else OUT/"final"
    save(dest_root/"evaluation_manifest.json",rows)
    model=Transcriber(with_hand=not print_only)
    for r in rows:
        path=ROOT/r["image"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r["image_sha256"]
        events=model.predict(path)
        dest=dest_root/"predictions"/r["suite"]/r["name"]
        save(dest.with_suffix(".json"),events)
        score_xml(events).write(dest.with_suffix(".musicxml"),encoding="utf-8",xml_declaration=True)
    results=[]
    for r in rows:
        sources=[("staff_query",dest_root/"predictions"/r["suite"]/(r["name"]+".musicxml"))]
        if r["baseline"]:
            sources.insert(0,("rigor",ROOT/r["baseline"]))
        for name,source in sources:
            m=metric(source,ROOT/r["reference"])
            results.append(dict(suite=r["suite"],domain=r["domain"],name=r["name"],model=name,**m,
                                event_f1=200*m["joint"]/max(1,m["gold"]+m["predicted"])))
    write_csv(dest_root/"per_image.csv",results)
    summary=[]
    for suite in dict.fromkeys(r["suite"] for r in rows):
        for domain in ["all","debussy","olimpic"]:
            for model in ["rigor","staff_query"]:
                group=[r for r in results if r["suite"]==suite and r["model"]==model and domain in ("all",r["domain"])]
                if not group or (suite=="confirmation" and domain=="all"):
                    continue
                s={k:sum(r[k] for r in group) for k in ("gold","predicted","joint","pitch","duration")}
                summary.append(dict(suite=suite,domain=domain,model=model,n=len(group),**s,
                                    **{k+"_f1":200*s[k]/(s["gold"]+s["predicted"]) for k in ("joint","pitch","duration")},
                                    count_mae=sum(abs(r["predicted"]-r["gold"]) for r in group)/len(group)))
    write_csv(dest_root/"summary.csv",summary)
    for r in summary:
        print(r["suite"],r["domain"],r["model"],round(r["joint_f1"],2),r["joint"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--image",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--piano-system", action="store_true",
                        help="Recover shared measures for a cropped two-staff B1 piano system")
    parser.add_argument("--align-onsets", action="store_true",
                        help="Decode a shared clock within each piano-system measure")
    parser.add_argument("--onset-checkpoint", type=Path, help="Use trained cross-staff relations to merge events")
    parser.add_argument("--beam-checkpoint", type=Path, help="Read beam links between events on a staff")
    parser.add_argument("--mark-tuplets", action="store_true", help="Write complete same-unit tuplet groups")
    parser.add_argument("--legacy-evaluation",action="store_true",help="Reproduce the historical mixed sample groups")
    parser.add_argument("--header-mode",choices=["A","B","C"],help="Use the full-header experiment for a single image")
    parser.add_argument("--repaired",choices=["v1","adaptive"],help="Use the rest-supervised experts and learned image router")
    parser.add_argument("--b1", choices=["original", "events", "refined", "proposals", "rhythm", "tuplets",
                                          "adapted", "fusion", "fusion-rhythm", "fusion-tuplets", "fusion-clef",
                                          "fusion-inline-clef", "fusion-accidentals", "fusion-stem-duration",
                                          "fusion-tuplet-ratio", "fusion-musescore", "fusion-musescore-tuplet-ratio",
                                          "fusion-native-rhythm", "fusion-native-rhythm-control",
                                          "fusion-multiwork-rhythm", "fusion-multiwork-rhythm-control",
                                          "fusion-multiwork-base-duration", "fusion-tuplet-group", "fusion-native-pitch",
                                          "fusion-native-accidental", "fusion-joint-duration", "fusion-joint-base-duration",
                                          "fusion-key-correction", "fusion-native-events", "fusion-staff-context",
                                          "fusion-staff-context-no-confidence", "fusion-staff-context-no-native",
                                          "fusion-staff-context-tile-local", "fusion-staff-context-jitter",
                                          "fusion-staff-context-expanded",
                                          "fusion-staff-context-expanded-spans",
                                          "fusion-staff-context-expanded-spans-pitch",
                                          "fusion-staff-context-jitter-tuplet-replay",
                                          "fusion-staff-context-native-spans",
                                          "fusion-staff-context-native-spans-pitch",
                                          "fusion-staff-context-native-spans-pitch-triplet",
                                          "fusion-staff-context-native-spans-pitch-triplet-groups",
                                          "fusion-staff-context-native-spans-pitch-calibrated",
                                          "fusion-staff-context-native-spans-pitch-duration",
                                          "fusion-staff-context-native-spans-pitch-base-duration",
                                          "fusion-staff-context-parallel-spans-pitch",
                                          "fusion-staff-context-evidence-spans-pitch",
                                          "fusion-staff-context-jitter2", "fusion-staff-context-wide2048-jitter1",
                                          "fusion-staff-context-native-heat", "fusion-staff-context-original-pixels",
                                          "fusion-staff-context-original-residual", "fusion-staff-context-rhythm-residual",
                                          "fusion-style-gated"],
                        help="Use RIGOR-B1 with the selected event decoder")
    parser.add_argument("--print-only",action="store_true")
    parser.add_argument("--trace-dir",type=Path,help="Save all baseline tile scores, attribute logits and staff transforms")
    parser.add_argument("--weak-peaks",choices=["select","full","accidental"],help="Append accepted low-score peaks")
    parser.add_argument("--glimpse",choices=["fixed","attention","adaptive","attribute","gated"],help="Reread native image pixels for frozen event candidates")
    args=parser.parse_args()
    if args.align_onsets and not args.piano_system:
        parser.error("--align-onsets requires --piano-system")
    if args.onset_checkpoint is not None and not args.align_onsets:
        parser.error("--onset-checkpoint requires --align-onsets")
    if args.beam_checkpoint is not None and not args.align_onsets:
        parser.error("--beam-checkpoint requires --align-onsets")
    if args.mark_tuplets and not args.align_onsets:
        parser.error("--mark-tuplets requires --align-onsets")
    if args.piano_system and not args.b1:
        parser.error("--piano-system requires a B1 configuration")
    if args.b1:
        if not args.image or not args.output:
            parser.error("--b1 requires --image and --output")
        if (args.repaired or args.header_mode or args.print_only or args.glimpse
                or args.trace_dir or args.weak_peaks or args.legacy_evaluation):
            parser.error("--b1 selects a complete image recognition configuration")
        from staff_query_b1 import B1Reader
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        cv2.setNumThreads(1)
        if args.b1 == "fusion-style-gated":
            from staff_query_style_gated import StyleGatedB1Reader
            events = StyleGatedB1Reader().predict(args.image)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            score = score_xml(events)
            score.write(args.output, encoding="utf-8", xml_declaration=True)
            raise SystemExit(0)
        musescore_modes = ("fusion-musescore", "fusion-musescore-tuplet-ratio")
        joint_duration = {"fusion-joint-duration": "rendered_control",
                          "fusion-joint-base-duration": "multiwork/base_duration"}
        native_rhythm = {"fusion-native-rhythm": "aligned", "fusion-native-rhythm-control": "rendered_control",
                         "fusion-multiwork-rhythm": "multiwork/aligned",
                         "fusion-multiwork-rhythm-control": "multiwork/rendered_control",
                         "fusion-multiwork-base-duration": "multiwork/base_duration", **joint_duration}
        event_experts = {"fusion-native-events": "native_events", "fusion-staff-context": "staff_context_events",
                         "fusion-staff-context-no-confidence": "staff_context_events",
                         "fusion-staff-context-no-native": "staff_context_events",
                         "fusion-staff-context-tile-local": "staff_context_events",
                         "fusion-staff-context-jitter": "staff_context_events_jitter",
                         "fusion-staff-context-expanded": "staff_context_expanded",
                         "fusion-staff-context-expanded-spans": "staff_context_expanded",
                         "fusion-staff-context-expanded-spans-pitch": "staff_context_expanded",
                         "fusion-staff-context-jitter-tuplet-replay": "staff_context_events_jitter",
                         "fusion-staff-context-native-spans": "staff_context_events_jitter",
                         "fusion-staff-context-native-spans-pitch": "staff_context_events_jitter",
                         "fusion-staff-context-native-spans-pitch-triplet": "staff_context_events_jitter",
                         "fusion-staff-context-native-spans-pitch-triplet-groups": "staff_context_events_jitter",
                         "fusion-staff-context-native-spans-pitch-calibrated": "staff_context_events_jitter",
                         "fusion-staff-context-native-spans-pitch-duration": "staff_context_events_jitter",
                         "fusion-staff-context-native-spans-pitch-base-duration": "staff_context_events_jitter",
                         "fusion-staff-context-parallel-spans-pitch": "staff_context_events_jitter",
                         "fusion-staff-context-evidence-spans-pitch": "staff_context_events_jitter",
                         "fusion-staff-context-jitter2": "staff_context_events_jitter2",
                         "fusion-staff-context-wide2048-jitter1": "staff_context_events_wide2048_jitter1",
                         "fusion-staff-context-original-pixels": "staff_context_original_pixels",
                         "fusion-staff-context-original-residual": "staff_context_original_residual",
                         "fusion-staff-context-rhythm-residual": "staff_context_rhythm_residual",
                         "fusion-staff-context-native-heat": "staff_context_events_native_heat"}
        group_modes = ("fusion-tuplet-group", "fusion-native-pitch", "fusion-native-accidental",
                       "fusion-key-correction", *event_experts, *joint_duration)
        state_modes = ("fusion-accidentals", "fusion-stem-duration", "fusion-tuplet-ratio", *group_modes, *musescore_modes,
                       *native_rhythm)
        clef_modes = ("fusion-clef", "fusion-inline-clef", *state_modes)
        fusion_modes = ("fusion", "fusion-rhythm", "fusion-tuplets", *clef_modes)
        if args.b1 in ("refined", "proposals", "rhythm", "tuplets", "adapted", *fusion_modes):
            from staff_query_b1_refiner import B1DurationFusion, B1PitchFusion, B1RefinedReader, REFINER_DIR
            variants = {"proposals": "proposals_rest_full", "rhythm": "rhythm_wide_full"}
            checkpoint = REFINER_DIR / variants[args.b1] / "best.pt" if args.b1 in variants else None
            tuplet_paths = dict.fromkeys(("fusion-tuplets", *clef_modes), "tuplet_marks/marks.pt")
            tuplet_paths["tuplets"] = "tuplets/structured.pt"
            tuplet_checkpoint = REFINER_DIR / tuplet_paths[args.b1] if args.b1 in tuplet_paths else None
            ratio_checkpoint = (REFINER_DIR / "tuplet_marks/ratio.pt"
                                if args.b1 in ("fusion-tuplet-ratio", *group_modes,
                                               "fusion-musescore-tuplet-ratio", *native_rhythm)
                                else None)
            group_file = ("group_ratio_replay.pt" if args.b1 == "fusion-staff-context-jitter-tuplet-replay"
                          else "group_ratio.pt")
            group_checkpoint = REFINER_DIR / "tuplet_marks" / group_file if args.b1 in group_modes else None
            span_checkpoint = (REFINER_DIR / "tuplet_marks/native_spans.pt"
                               if args.b1.startswith("fusion-staff-context-native-spans") else None)
            if args.b1 == "fusion-staff-context-parallel-spans-pitch":
                span_checkpoint = REFINER_DIR / "tuplet_marks/parallel_spans.pt"
            if args.b1 == "fusion-staff-context-evidence-spans-pitch":
                span_checkpoint = REFINER_DIR / "tuplet_marks/ratio_evidence_spans.pt"
            expert = "musescore_events" if args.b1 in musescore_modes else "events"
            expert = event_experts.get(args.b1, expert)
            print_checkpoint = (OUT / "grandstaff_source" / expert / "best.pt"
                                if args.b1 in ("adapted", *fusion_modes)
                                else None)
            expanded_spans = ("fusion-staff-context-expanded-spans", "fusion-staff-context-expanded-spans-pitch")
            if args.b1 in expanded_spans:
                digest = hashlib.sha256(print_checkpoint.read_bytes()).hexdigest()
                span_checkpoint = REFINER_DIR / "tuplet_marks" / digest / "native_spans.pt"
            fusion = (B1PitchFusion(REFINER_DIR / "pitch_fusion/best.pt")
                      if args.b1 in fusion_modes else None)
            duration = (B1DurationFusion(REFINER_DIR / "duration_fusion/wide/best.pt")
                        if args.b1 == "fusion-rhythm" else None)
            if args.b1 in native_rhythm:
                duration_path = REFINER_DIR / "native_rhythm" / native_rhythm[args.b1] / "best.pt"
                duration = B1DurationFusion(duration_path, use_refined=args.b1 in joint_duration)
            if args.b1 in ("fusion-staff-context-native-spans-pitch-duration",
                           "fusion-staff-context-native-spans-pitch-base-duration"):
                duration_name = "base.pt" if args.b1.endswith("base-duration") else "best.pt"
                duration_path = REFINER_DIR / "native_rhythm/multiwork/replayed_duration" / duration_name
                duration = B1DurationFusion(duration_path, use_refined=True, expert_checkpoint=print_checkpoint,
                                            span_checkpoint=span_checkpoint)
            clef = None
            if args.b1 in clef_modes:
                from staff_query_clef_glyphs import B1ClefGlyphDecoder
                filename = "best.pt" if args.b1 == "fusion-clef" else "inline.pt"
                clef = B1ClefGlyphDecoder(REFINER_DIR / "clef_glyphs" / filename)
            accidental = None
            if args.b1 in state_modes:
                from staff_query_accidental_state import B1AccidentalState
                state = REFINER_DIR / "accidental_state/state.pt"
                residual = (state.parent / "native/best.pt"
                            if args.b1 in ("fusion-native-accidental", "fusion-key-correction",
                                           *event_experts, *joint_duration)
                            else None)
                accidental = B1AccidentalState(state, residual)
            stem = None
            if args.b1 == "fusion-stem-duration":
                from staff_query_stem_duration import B1StemDuration
                stem = B1StemDuration(REFINER_DIR / "stem_duration/endpoints.pt")
            native_pitch = None
            if args.b1 == "fusion-native-pitch":
                from staff_query_native_pitch import B1NativePitch
                native_pitch = B1NativePitch(REFINER_DIR / "native_pitch/best.pt")
            if (args.b1.startswith("fusion-staff-context-native-spans-pitch") or
                    args.b1 in ("fusion-staff-context-parallel-spans-pitch",
                                "fusion-staff-context-evidence-spans-pitch", expanded_spans[1])):
                from staff_query_native_pitch import B1NativePitch
                digest = hashlib.sha256(print_checkpoint.read_bytes()).hexdigest()
                pitch_file = "calibrated.pt" if args.b1.endswith("pitch-calibrated") else "best.pt"
                native_pitch = B1NativePitch(REFINER_DIR / "native_pitch" / digest / pitch_file, expert_sha256=digest)
            key_correction = None
            if args.b1 == "fusion-key-correction":
                from staff_query_key_correction import B1KeyCorrection
                key_correction = B1KeyCorrection(REFINER_DIR / "key_correction/best.pt", accidental.residual)
            triplet_correction = None
            if args.b1 in ("fusion-staff-context-native-spans-pitch-triplet",
                           "fusion-staff-context-native-spans-pitch-triplet-groups"):
                from staff_query_triplet_correction import B1TripletCorrection
                directory = "triplet_group_completion" if args.b1.endswith("-groups") else "triplet_correction"
                triplet_correction = B1TripletCorrection(REFINER_DIR / directory / "best.pt",
                                                         expert=print_checkpoint, span=span_checkpoint)
            reader = B1RefinedReader(checkpoint, tuplet_checkpoint, print_checkpoint, fusion, duration,
                                     clef, accidental, stem, ratio_checkpoint=ratio_checkpoint,
                                     group_checkpoint=group_checkpoint, native_pitch=native_pitch,
                                     key_correction=key_correction, native_span_checkpoint=span_checkpoint,
                                     triplet_correction=triplet_correction)
            if expert.startswith("staff_context_"):
                model = reader.base.reader.base.model
                model.staff_context = args.b1 != "fusion-staff-context-tile-local"
                model.staff_context_confidence = args.b1 != "fusion-staff-context-no-confidence"
                model.staff_context_native = args.b1 != "fusion-staff-context-no-native"
            events = reader.predict(args.image)
        else:
            use_events = args.b1 == "events"
            events = B1Reader(with_events=use_events).predict(
                args.image, decoder="events" if use_events else "b1")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        score = score_xml(events)
        if args.piano_system:
            from staff_query_piano_structure import piano_system_xml
            relations = None
            if args.onset_checkpoint is not None:
                from staff_query_onset_relations import OnsetRelations
                relations = OnsetRelations(args.onset_checkpoint)
            beams = None
            if args.beam_checkpoint is not None:
                from staff_query_beams import BeamRelations
                beams = BeamRelations(args.beam_checkpoint)
            score = piano_system_xml(args.image, events, score, align_onsets=args.align_onsets,
                                     onset_relations=relations, beams=beams, mark_tuplets=args.mark_tuplets)
        score.write(args.output, encoding="utf-8", xml_declaration=True)
        raise SystemExit
    if args.image:
        if not args.output:
            parser.error("--image requires --output")
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("high")
        args.output.parent.mkdir(parents=True,exist_ok=True)
        reader=None
        if args.glimpse:
            from staff_query_glimpse import NativeReader
            reader=NativeReader(args.glimpse)
        if args.repaired:
            if args.header_mode or args.print_only or args.glimpse or args.trace_dir or args.weak_peaks:
                parser.error("--repaired selects a complete image recognition configuration")
            from staff_query_repaired import RepairedReader
            torch.set_float32_matmul_precision("high")
            events,headers,prob=RepairedReader().read(args.image)
            if args.repaired=="adaptive":
                from adaptive_staff_alter import apply_gate
                apply_gate(events,[h["C"] for h in headers],args.image,prob>=.5)
            score_xml(events).write(args.output,encoding="utf-8",xml_declaration=True)
            raise SystemExit
        base=Transcriber(with_hand=not args.print_only,glimpse=reader)
        if args.header_mode:
            if args.weak_peaks or reader or args.trace_dir:
                parser.error("--header-mode requires the original candidates")
            from staff_header_reader import HeaderReader
            groups,_=HeaderReader(base).image(args.image)
            events=[e for e in groups[args.header_mode] if e["kept"]]
        elif args.weak_peaks:
            if reader or args.trace_dir:
                parser.error("--weak-peaks uses the frozen baseline with its own peak reader")
            from staff_query_weak import WeakReader
            events=WeakReader(base).predict_modes(args.image,(args.weak_peaks,))[args.weak_peaks]
        else:
            events=base.predict(args.image,trace_dir=args.trace_dir)
        score_xml(events).write(args.output,encoding="utf-8",xml_declaration=True)
    else:
        if args.repaired:
            parser.error("--repaired requires --image and --output")
        if args.trace_dir:
            parser.error("--trace-dir requires --image")
        if args.weak_peaks:
            parser.error("For batch comparison run evaluate_staff_weak.py")
        if args.glimpse:
            parser.error("For batch comparison run evaluate_staff_glimpse.py")
        if args.header_mode:
            parser.error("For a panel comparison run evaluate_full_header.py")
        if args.legacy_evaluation:
            evaluate(args.print_only)
        else:
            from evaluate_staff_panel import evaluate as evaluate_panel
            evaluate_panel(args.print_only)
