"""Train the B1 pitch refiner on actual proposals from the source splits."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from staff_query_b1 import B1Reader, H1_BASES
from staff_query_b1_refiner import (B1EventRefiner, DURATIONS, EVENT_PITCH_BASES, PITCHES, admit_proposals, choose_pitch,
                                    duration_candidate, proposal_outputs, staff_inputs)
from staff_query_data import CORPUS, MID, OUT, ROOT, SPACE, derive, save, split, strips
from staff_query_hand import read_page
from staff_query_repaired import RepairedReader
from staff_ten_per_dataset import MANIFEST


DEST = OUT / "b1_refiner"
SOURCE_CACHE = DEST / "source_aligned"
PROPOSAL_CACHE = DEST / "source_proposals_rest"
RHYTHM_CONTEXT_CACHE = DEST / "source_rhythm_context"
MUSCIMA = ROOT / "data/muscima_pp"
ANNOTATIONS = MUSCIMA / "MUSCIMA-pp_v2.0/v2.0/data/annotations"


def attach_targets(data, labels, rhythm=False):
    target = np.full(len(data["xy"]), -1, dtype=np.int64)
    duration = np.full((len(target), 4), -1, dtype=np.int64)
    notes = np.arange(len(target)) if rhythm else np.flatnonzero(data["original"] >= 0)
    if not rhythm:
        labels = labels[labels[:, 2] == 0]
    if len(notes) and len(labels):
        delta = data["xy"][notes, None] * 4 - labels[None, :, :2]
        # Hand labels are tied to symbol centers, print x is estimated from layout.
        distance = np.sqrt((delta[:, :, 0]/9)**2 + (delta[:, :, 1]/5)**2)
        valid = (distance <= 1) & ((data["original"][notes, None] < 0) == (labels[None, :, 2] == 1))
        candidate, label = linear_sum_assignment(np.where(valid, distance, 1000))
        accepted = valid[candidate, label]
        selected = labels[label[accepted]]
        diatonic = selected[:, 10].astype(int)
        midi = (diatonic//7+1)*12 + np.asarray((0,2,4,5,7,9,11))[diatonic%7] + selected[:, 6].astype(int)-2
        targets = notes[candidate[accepted]]
        target[targets] = np.where((midi >= 0) & (midi < PITCHES) & (selected[:, 2] == 0), midi, -1)
        duration[targets] = selected[:, [3, 4, 5, 9]].astype(int)
    data["target"] = target
    if rhythm:
        data["duration_target"] = duration
    return data


def source_labels(name, domain, path, hand, rests=None):
    sections = strips(path, True, hand, with_warp=True)
    if domain == "print":
        labels = derive(CORPUS / (name + ".musicxml"), sections, visible_only=True)
        if rests is not None:
            original = strips(path, with_warp=True)
            for staff, rows in enumerate(labels):
                left, middle, scale, warp = sections[staff][1]
                old_left, old_middle, old_scale, _ = original[staff][1]
                aligned = []
                for x, y, typ, dots, ratio in rests.get((name, staff), ()):
                    x = (old_left + x / old_scale - left) * scale
                    y = MID + (old_middle + (y - MID) / old_scale - middle) * scale
                    if warp is not None:
                        y -= np.interp(x, np.arange(len(warp)), warp)
                    aligned.append([x, y, 1, typ, dots, ratio, 2, 30, 0, 0])
                labels[staff] = [row for row in rows if row[2] == 0] + aligned
        result = {}
        for index, rows in enumerate(labels, 1):
            rows = np.asarray(rows, dtype=np.float32).reshape(-1, 10)
            result[index] = np.column_stack((rows, rows[:, 7] + np.rint(
                (MID + 2 * SPACE - rows[:, 1]) / (SPACE / 2))))
        return result
    by_staff = {}
    if not sections:
        return by_staff
    for _, _, _, rows, (source_x, source_y, source_scale, _) in read_page(
            ANNOTATIONS / (name + ".xml"), with_geometry=True, use_c_line=True):
        staff = min(range(len(sections)), key=lambda i: abs(sections[i][1][1] - source_y))
        left, middle, scale, warp = sections[staff][1]
        if abs(middle - source_y) * scale > SPACE:
            continue
        labels = np.column_stack((rows, rows[:, 7] + np.rint((MID+2*SPACE-rows[:, 1])/(SPACE/2))))
        labels[:, 0] = (source_x + rows[:, 0]/source_scale-left)*scale
        labels[:, 1] = MID+(source_y+(rows[:, 1]-MID)/source_scale-middle)*scale
        if warp is not None:
            labels[:, 1] -= np.interp(labels[:, 0], np.arange(len(warp)), warp)
        by_staff[staff+1] = labels
    return by_staff


def proposal_supervision(data, labels, complete, protected, radius=1.0):
    """Assign kept peaks first and reserve unmatched references for weak peaks."""
    target = np.full(len(data["xy"]), -1, dtype=np.int64)
    duration = np.full((len(target), 4), -1, dtype=np.int64)
    kind = np.full(len(target), -1, dtype=np.int64)
    xy = data["xy"] * 4
    delta = xy[:, None] - labels[None, :, :2]
    distance = np.hypot(delta[..., 0] / 9, delta[..., 1] / 5)
    near = distance <= radius
    uncovered = np.ones(len(labels), dtype=bool)
    for kept in (True, False):
        candidates = np.flatnonzero(data["kept"] == kept)
        references = np.flatnonzero(uncovered)
        eligible = near[np.ix_(candidates, references)]
        if kept:
            eligible &= ((data["original"][candidates, None] < 0) ==
                         (labels[None, references, 2] == 1))
        selected, matched = linear_sum_assignment(np.where(
            eligible, distance[np.ix_(candidates, references)], 1000))
        valid = eligible[selected, matched]
        selected, matched = candidates[selected[valid]], references[matched[valid]]
        uncovered[matched] = False
        rows = labels[matched]
        diatonic = rows[:, 10].astype(int)
        pitch = (diatonic // 7 + 1) * 12 + np.array((0, 2, 4, 5, 7, 9, 11))[diatonic % 7]
        pitch += rows[:, 6].astype(int) - 2
        target[selected] = np.where((rows[:, 2] == 0) & (pitch >= 0) & (pitch < PITCHES), pitch, -1)
        duration[selected] = rows[:, [3, 4, 5, 9]].astype(int)
        kind[selected] = rows[:, 2].astype(int) + 1
    if complete:
        close = (np.abs(xy[:, None] - protected[None]) <= (13, 7)).all(2).any(1)
        negatives = ~data["kept"] & ~near.any(1) & ~close & (abs(xy[:, 1] - MID) <= 40)
        kind[negatives] = 0
    data.update(target=target, duration_target=duration, kind=kind, gold=np.array(len(labels)))
    return data


def proposal_annotation(name, domain):
    if domain == "print":
        nodes = ET.parse(CORPUS / (name + ".musicxml")).findall(".//part/measure/note")
        counts = Counter(int(node.findtext("staff", "1")) for node in nodes
                         if node.get("print-object") != "no" and
                         (node.find("rest") is not None or node.find("pitch") is not None))
        return counts, np.empty((0, 2))
    nodes = ET.parse(ANNOTATIONS / (name + ".xml")).getroot()
    centers = [(float(node.findtext("Left")) + float(node.findtext("Width")) / 2,
                float(node.findtext("Top")) + float(node.findtext("Height")) / 2)
               for node in nodes if node.findtext("ClassName", "").startswith(("rest", "notehead"))]
    return None, np.asarray(centers).reshape(-1, 2)


def extract(limit, rhythm=False, proposals=False, rhythm_context=None, *, destination=DEST,
            expert=None, proposal_radius=1.0, capture_event_pitch=False):
    sources = {"print": split(), "hand": json.loads((OUT / "hand_split.json").read_bytes())}
    test = json.loads(MANIFEST.read_bytes())["pages"]
    test_print = {item["image"].split("/")[-2] for page in test if page["dataset"] == "OLiMPiC"
                  for item in page["items"]}
    test_hand = {page["page"] for page in test if page["dataset"] == "MUSCIMA++"}
    if any(name.split("/")[1] in test_print for group in ("train", "validation")
           for name in sources["print"][group]) or any(name in test_hand for group in ("train", "validation")
                                                       for name in sources["hand"][group]):
        raise ValueError("A frozen test sample is present among the source inputs")
    rests = None
    if proposals or rhythm_context:
        rests = defaultdict(list)
        with (OUT / "repair_v1/rest_labels.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["status"] == "aligned":
                    rests[row["sample"], int(row["staff"])].append(
                        [float(row[k]) for k in ("x", "y", "typ", "dots", "ratio")])
    reader_backend = RepairedReader(print_checkpoint=expert) if expert is not None else None
    reader = B1Reader(reader=reader_backend)
    for domain in ("hand", "print"):
        source = sources[domain]
        for group in ("train", "validation"):
            names = source[group][:limit] if group == "train" and domain == "print" and limit else source[group]
            cache = source_cache(rhythm, proposals, rhythm_context, destination)
            directory = cache / domain / group
            directory.mkdir(parents=True, exist_ok=True)
            for index, name in enumerate(names):
                dest = directory / (name.replace("/", "_") + ".npz")
                if dest.exists():
                    continue
                path = (CORPUS / (name + ".png") if domain == "print" else
                        OUT / "all_local_test/source/MUSCIMA++" / (name + ".png"))
                _, context, hand = reader.predict(path, return_context=True, include_weak=proposals,
                                                  rhythm_context=bool(rhythm_context),
                                                  capture_event_pitch=capture_event_pitch)
                labels = source_labels(name, domain, path, hand, rests)
                if proposals:
                    counts, centers = proposal_annotation(name, domain)
                groups = []
                for staff in context:
                    staff_id = staff["events"][0]["staff"]
                    if staff_id not in labels:
                        continue
                    data = staff_inputs(staff, hand, rhythm, proposals)
                    if capture_event_pitch:
                        evidence = np.asarray(
                            staff.get("event_pitch", np.zeros((len(data["xy"]), EVENT_PITCH_BASES, 5))),
                            dtype=np.float32)
                        normalized = np.zeros((len(data["xy"]), EVENT_PITCH_BASES, 5), dtype=np.float32)
                        normalized[:, :min(EVENT_PITCH_BASES, evidence.shape[1])] = evidence[:, :EVENT_PITCH_BASES]
                        data["event_pitch"] = normalized
                    if rhythm_context:
                        data["rhythm_pixels"] = staff["rhythm_pixels"]
                    if proposals:
                        left, middle, scale, warp = staff["geometry"]
                        protected = (centers - (left, middle)) * scale + (0, MID)
                        if warp is not None and len(protected):
                            protected[:, 1] -= np.interp(protected[:, 0], np.arange(len(warp)), warp)
                        complete = counts is None or len(labels[staff_id]) == counts[staff_id]
                        groups.append(proposal_supervision(data, labels[staff_id], complete, protected,
                                                           proposal_radius))
                    else:
                        data = attach_targets(data, labels[staff_id], rhythm)
                    if not proposals and ((data["target"] >= 0).any() or
                                          (rhythm and (data["duration_target"] >= 0).any())):
                        groups.append(data)
                temporary = dest.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, **{f"{i}:{k}": v for i, data in enumerate(groups)
                                                 for k, v in data.items()})
                temporary.replace(dest)
                if (index + 1) % 40 == 0 or index + 1 == len(names):
                    print("extracted", domain, group, index + 1, "/", len(names), flush=True)
    save(destination / "proposal_source.json",
         dict(expert_sha256=None if expert is None else hashlib.sha256(expert.read_bytes()).hexdigest(),
              rhythm=rhythm, proposals=proposals, rhythm_context=rhythm_context,
              proposal_radius=proposal_radius,
              seed=77141, cached_sources={domain: {stage: len(sources[domain][stage])
                                                   for stage in ("train", "validation")}
                                           for domain in ("print", "hand")}))


def load_source(domain, split_name, cache=SOURCE_CACHE):
    result = []
    for path in sorted((cache / domain / split_name).glob("*.npz")):
        with np.load(path) as archive:
            groups = {}
            for key in archive.files:
                index, name = key.split(":")
                groups.setdefault(index, {})[name] = archive[key]
            result.extend(groups.values())
    if not result:
        raise ValueError(f"No training data for {domain}/{split_name}")
    return result


def source_cache(rhythm, proposals, rhythm_context, destination=DEST):
    if proposals:
        return destination / "source_proposals_rest"
    if rhythm_context:
        return destination / "source_rhythm_context"
    return destination / "source_rhythm" if rhythm else destination / "source_aligned"


def batch(staves):
    data = {name: torch.as_tensor(np.concatenate([staff[name] for staff in staves]), device="cuda")
            for name in staves[0] if name != "gold"}
    group = torch.arange(len(staves), device="cuda").repeat_interleave(
        torch.tensor([len(staff["xy"]) for staff in staves], device="cuda"))
    return data, group


@torch.inference_mode()
def validate(model, development):
    stats = {}
    for domain, staves in development.items():
        rows = []
        for start in range(0, len(staves), 8):
            data, indices = batch(staves[start:start+8])
            groups = min(8, len(staves)-start)
            if model.rhythm:
                prediction, _, _, rhythm = model(data, indices, groups, return_rhythm=True)
            else:
                prediction = model(data, indices, groups)
            prob, pitch = prediction.max(dim=1)
            visible = data["target"] >= 0
            rows.append(torch.stack((prob[visible], pitch[visible], data["target"][visible],
                                     data["original"][visible]), dim=1).cpu().numpy())
            if model.rhythm:
                duration = data["duration_target"]
                good = (duration >= 0).all(dim=1)
                confidence, proposal = rhythm[0][good].max(dim=1)
                target = model.duration_index(duration[good])
                original = model.duration_index(data["duration_original"][good])
                rows.append(torch.stack((confidence, proposal, target, original), dim=1).cpu().numpy())
        prob, pitch, target, original = np.concatenate(rows).T
        stats[domain] = (prob, pitch, target, original)
    candidates = []
    for threshold in (.0, .25, .35, .45, .55, .65, .75, .85, .95, 1.01):
        reports = {}
        for domain, (prob, pitch, target, old) in stats.items():
            new = np.where(prob >= threshold, pitch, old)
            reports[domain] = dict(count=len(old), baseline=int((old == target).sum()),
                                   correct=int((new == target).sum()), changes=int((new != old).sum()))
        delta = np.mean([(r["correct"] - r["baseline"]) / r["count"] for r in reports.values()])
        candidates.append((float(delta), threshold, reports))
    return max(candidates, key=lambda row: (row[0], row[1]))


@torch.inference_mode()
def validate_joint_event(model, development):
    thresholds = (-4., -2., -1., -.5, -.25, 0., .25, .5, 1., 2., 4., 6., 1e6)
    domains = {}
    for domain, staves in development.items():
        observations = []
        for start in range(0, len(staves), 4):
            selected = staves[start:start+4]
            data, groups = batch(selected)
            outputs = model(data, groups, len(selected), return_rhythm=True)
            candidate_score, candidate = outputs[4].max(1)
            visible = (data["target"] >= 0) & (data["duration_target"] >= 0).all(1)
            joint = outputs[4].exp().reshape(len(data["xy"]), PITCHES, len(DURATIONS))
            pitch_probability = joint.sum(2)
            duration_probability = joint.sum(1)
            pitch_confidence, pitch_candidate = pitch_probability.max(1)
            duration_confidence, duration_candidate = duration_probability.max(1)
            old_pitch = data["original"].clamp_min(0)
            old_duration = model.duration_index(data["duration_original"])
            old_pair = old_pitch * len(DURATIONS) + old_duration
            joint_margin = candidate_score - outputs[4].gather(1, old_pair[:, None])[:, 0]
            pitch_margin = (pitch_confidence.clamp_min(1e-8).log() -
                            pitch_probability.gather(1, old_pitch[:, None])[:, 0].clamp_min(1e-8).log())
            duration_margin = (duration_confidence.clamp_min(1e-8).log() -
                               duration_probability.gather(1, old_duration[:, None])[:, 0]
                               .clamp_min(1e-8).log())
            truth_duration = model.duration_index(data["duration_target"].clamp_min(0))
            truth = data["target"] * len(DURATIONS) + truth_duration
            observations.append(torch.stack((joint_margin[visible], candidate[visible],
                                             pitch_margin[visible], pitch_candidate[visible],
                                             duration_margin[visible], duration_candidate[visible],
                                             truth[visible], old_pair[visible]), dim=1).cpu().numpy())
        values = np.concatenate(observations, axis=0)
        joint_margin, joint_candidate, pitch_margin, pitch_candidate, duration_margin, duration_candidate, truth, old = values.T
        best = None
        for joint_cutoff in thresholds:
            joint_update = joint_margin >= joint_cutoff
            partial = np.where(joint_update, joint_candidate, old)
            for pitch_cutoff in thresholds:
                pitch_update = (pitch_margin >= pitch_cutoff) & ~joint_update
                with_pitch = np.where(pitch_update,
                                      pitch_candidate * len(DURATIONS) + old % len(DURATIONS), partial)
                for duration_cutoff in thresholds:
                    duration_update = (duration_margin >= duration_cutoff) & ~joint_update
                    corrected = np.where(duration_update,
                                         (with_pitch // len(DURATIONS)) * len(DURATIONS) + duration_candidate,
                                         with_pitch)
                    correct = int((corrected == truth).sum())
                    changes = int((corrected != old).sum())
                    candidate = (correct, joint_cutoff, pitch_cutoff, duration_cutoff, changes)
                    if best is None or candidate[0] > best[0] or (candidate[0] == best[0] and candidate[4] < best[4]):
                        best = candidate
        correct, joint_cutoff, pitch_cutoff, duration_cutoff, changes = best
        domains[domain] = dict(count=len(truth), baseline=int((old == truth).sum()), correct=correct,
                               changes=changes, threshold=dict(joint=joint_cutoff, pitch=pitch_cutoff,
                                                              duration=duration_cutoff))
    score = np.mean([(row["correct"] - row["baseline"]) / max(1, row["count"])
                     for row in domains.values()])
    return float(score), {domain: row["threshold"] for domain, row in domains.items()}, domains


@torch.inference_mode()
def validate_proposals(model, development, pitch_threshold):
    domains = {}
    thresholds = (.04, .08, .12, .18, .25, .35, .45, .55, .65, .75, .85, 1.01)
    for domain, staves in development.items():
        counts = {t: Counter() for t in thresholds}
        diagnostics = Counter()
        for start in range(0, len(staves), 8):
            staves_batch = staves[start:start+8]
            data, group = batch(staves_batch)
            pitch, duration, score = proposal_outputs(model, data, group, len(staves_batch), pitch_threshold)
            target = data["duration_target"]
            known = (target >= 0).all(1)
            duration_ok = known & (model.duration_index(duration) == model.duration_index(target.clamp_min(0)))
            pitch_ok = ((data["kind"] == 1) & (data["target"] >= 0) & (pitch == data["target"])) | (
                (data["kind"] == 2) & (pitch < 0))
            matches = (duration_ok & pitch_ok).cpu().numpy()
            score = score.cpu().numpy()
            weak = ~data["kept"]
            diagnostics.update(weak=int(weak.sum()), labeled=int((weak & (data["kind"] > 0)).sum()),
                               pitch_correct=int((weak & pitch_ok).sum()),
                               duration_correct=int((weak & duration_ok).sum()),
                               joint_correct=int((weak & pitch_ok & duration_ok).sum()))
            offset = 0
            for staff in staves_batch:
                size = len(staff["xy"])
                sl = slice(offset, offset + size)
                kept = staff["kept"]
                for threshold, total in counts.items():
                    mask = admit_proposals(staff["xy"], kept, score[sl], threshold)
                    total.update(gold=int(staff["gold"]), predicted=int(mask.sum()),
                                 correct=int((matches[sl] & mask).sum()), added=int((mask & ~kept).sum()),
                                 recovered=int((matches[sl] & mask & ~kept).sum()))
                offset += size
        def f1(row):
            return 2 * row["correct"] / max(1, row["gold"] + row["predicted"])

        threshold = max(thresholds, key=lambda t: (f1(counts[t]), t))
        domains[domain] = dict(**counts[threshold], threshold=threshold, f1=f1(counts[threshold]),
                               without_admission=dict(counts[1.01]), candidates=dict(diagnostics))
    score = np.mean([summary["f1"] for summary in domains.values()])
    return float(score), {domain: summary["threshold"] for domain, summary in domains.items()}, domains


@torch.inference_mode()
def validate_rhythm_context(model, development, pitch_threshold, strategy):
    reports = {}
    for domain, staves in development.items():
        candidates = []
        for start in range(0, len(staves), 8):
            selected = staves[start:start+8]
            data, groups = batch(selected)
            pitch, _, _, rhythm = model(data, groups, len(selected), return_rhythm=True)
            pitch = choose_pitch(pitch, data["original"], pitch_threshold)
            is_note = data["target"] >= 0
            is_rest = data["original"] < 0
            match = ((is_note & (pitch == data["target"])) | is_rest)
            visible = (data["duration_target"] >= 0).all(1) & match
            old = model.duration_index(data["duration_original"])
            probability, duration = duration_candidate(rhythm, old, strategy)
            probability, duration, old = probability[visible], duration[visible], old[visible]
            truth = model.duration_index(data["duration_target"][visible])
            candidates.append(torch.stack((probability, duration == truth, old == truth, duration != old), 1))
        probability, proposed_correct, original, changed = torch.cat(candidates).cpu().numpy().T
        outcomes = []
        thresholds = ((.02, .04, .06, .09, .12, .16, .2, .25, .3, .4, .5, .65, 1.01)
                      if strategy == "proposal" else (.35, .45, .55, .65, .75, .85, .95, 1.01))
        for threshold in thresholds:
            use = (probability >= threshold) & changed.astype(bool)
            outcomes.append((int(np.where(use, proposed_correct, original).sum()), threshold, int(use.sum())))
        correct, threshold, changes = max(outcomes)
        eligible = changed.astype(bool)
        reports[domain] = dict(count=len(original), baseline=int(original.sum()), correct=correct,
                               threshold=threshold, changes=changes,
                               alternate_changes=int(eligible.sum()),
                               alternate_fixes=int((eligible & proposed_correct.astype(bool) &
                                                    ~original.astype(bool)).sum()))
    score = np.mean([(r["correct"] - r["baseline"])/r["count"] for r in reports.values()])
    return float(score), dict(pitch=pitch_threshold, strategy=strategy,
                              duration={d: r["threshold"] for d, r in reports.items()}), reports


def train(steps, seed, variant, rhythm=False, proposals=False, rhythm_context=None, calibrated=False,
          *, destination=DEST, joint_event=False, expert=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cache = source_cache(rhythm, proposals, rhythm_context, destination)
    if joint_event:
        metadata = json.loads((destination / "proposal_source.json").read_bytes())
        expected = None if expert is None else hashlib.sha256(expert.read_bytes()).hexdigest()
        if expected is None or metadata.get("expert_sha256") != expected:
            raise ValueError("Joint-event training requires source features extracted from its expert")
    training = {d: load_source(d, "train", cache) for d in ("print", "hand")}
    development = {d: load_source(d, "validation", cache) for d in training}
    options = {"attention": variant != "no_attention", "grammar": variant != "no_grammar",
               "rhythm": rhythm, "proposals": proposals, "rhythm_context": rhythm_context,
               "joint_event": joint_event, "phase_film": variant == "phase",
               "pitch_seed": variant == "pitch_seed", "onset_consistency": variant == "onset"}
    options["event_pitch"] = variant in ("event_pitch", "event_pitch_residual")
    options["event_pitch_residual"] = variant == "event_pitch_residual"
    options["deep_attention"] = variant == "deep"
    options["joint_rank"] = 16 if (joint_event and variant == "v2") else 8
    model = B1EventRefiner(**options).cuda()
    if joint_event:
        initial_path = (destination / "joint_event_full" / "best.pt"
                        if variant == "v2" else DEST / "rhythm_full" / "best.pt")
        initial = torch.load(initial_path, weights_only=True)
        source = initial["model"]
        current = model.state_dict()
        compatible = {key: value for key, value in source.items()
                      if key in current and value.shape == current[key].shape}
        model.load_state_dict(compatible, strict=False)
        if variant == "v2":
            old_rank = source["pitch_embedding"].shape[1]
            with torch.no_grad():
                model.pitch_embedding[:, :old_rank].copy_(source["pitch_embedding"])
                model.duration_embedding[:, :old_rank].copy_(source["duration_embedding"])
                model.joint_context.weight[:old_rank].copy_(source["joint_context.weight"])
                model.joint_context.bias[:old_rank].copy_(source["joint_context.bias"])
    elif rhythm:
        initial = torch.load(DEST / ("aligned_" + variant) / "best.pt", weights_only=True)
        model.load_state_dict(initial["model"], strict=False)
    elif proposals:
        initial = torch.load(DEST / ("aligned_" + variant) / "best.pt", weights_only=True)
        model.load_state_dict(initial["model"], strict=False)
    elif variant == "phase":
        initial = torch.load(DEST / "aligned_full/best.pt", weights_only=True)
        model.load_state_dict(initial["model"], strict=False)
    elif variant == "pitch_seed":
        initial = torch.load(DEST / "aligned_full/best.pt", weights_only=True)
        source = initial["model"]
        current = model.state_dict()
        compatible = {key: value for key, value in source.items()
                      if key in current and value.shape == current[key].shape}
        model.load_state_dict(compatible, strict=False)
        with torch.no_grad():
            model.project[0].weight[:, :source["project.0.weight"].shape[1]].copy_(
                source["project.0.weight"])
            model.project[0].weight[:, source["project.0.weight"].shape[1]:].mul_(.01)
    elif variant == "onset":
        initial = torch.load(DEST / "aligned_full/best.pt", weights_only=True)
        model.load_state_dict(initial["model"], strict=False)
    elif variant == "event_pitch":
        initial = torch.load(DEST / "aligned_full/best.pt", weights_only=True)
        source = initial["model"]
        current = model.state_dict()
        compatible = {key: value for key, value in source.items()
                      if key in current and value.shape == current[key].shape}
        model.load_state_dict(compatible, strict=False)
        with torch.no_grad():
            model.project[0].weight[:, :source["project.0.weight"].shape[1]].copy_(
                source["project.0.weight"])
            model.project[0].weight[:, source["project.0.weight"].shape[1]:].zero_()
    elif variant == "event_pitch_residual":
        initial = torch.load(DEST / "aligned_full/best.pt", weights_only=True)
        model.load_state_dict(initial["model"], strict=False)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("event_pitch_projection"))
    elif variant == "deep":
        initial = torch.load(DEST / "aligned_full/best.pt", weights_only=True)
        model.load_state_dict(initial["model"], strict=False)
    if rhythm_context:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(("duration_", "rhythm_")))
    if joint_event:
        if variant == "v2":
            trainable = ("pitch_embedding", "duration_embedding", "joint_context", "attention.",
                         "project.", "clef.", "position.", "local.", "gates.",
                         "duration_head.", "duration_gate.")
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(name.startswith(trainable))
        else:
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(name.startswith(("pitch_embedding", "duration_embedding", "joint_context")))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=.0001 if joint_event and variant == "v2" else
                                  .0005 if joint_event else .001 if proposals or rhythm_context else .0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00015)
    prefix = ("joint_event_" if joint_event else
              f"rhythm_{rhythm_context}_" if rhythm_context else
              "proposals_rest_" if proposals else "rhythm_" if rhythm else "aligned_")
    if calibrated:
        prefix += "calibrated_"
    dest = destination / (prefix + variant)
    dest.mkdir(parents=True, exist_ok=True)
    log = []
    best = -1
    for step in range(1, steps+1):
        staves = [training[d][i] for d in training for i in rng.integers(len(training[d]), size=5)]
        data, group = batch(staves)
        model.train()
        outputs = model(data, group, len(staves), return_components=True, return_rhythm=rhythm)
        probs, correction, gate = outputs[:3]
        valid = data["target"] >= 0
        target = data["target"][valid]
        weight = torch.where(target != data["original"][valid], 2., 1.)
        row = torch.arange(len(target), device=target.device)
        p = probs[valid][row, target]
        alternative = correction[valid][row, target]
        fixable = (alternative.detach() > 1e-8).float()
        loss = torch.zeros((), device=probs.device)
        if len(target):
            loss += (-(p+1e-7).log()*weight - .25*(alternative+1e-7).log()*fixable).mean()
        gated = data["kept"][valid] if proposals else torch.ones_like(target, dtype=torch.bool)
        if gated.any():
            errors = (target != data["original"][valid]).float() * fixable
            loss += .15 * F.binary_cross_entropy(gate[valid][gated], errors[gated])
        if proposals:
            kind = data["kind"]
            known = (kind >= 0) & ~data["kept"]
            if known.any():
                weights = probs.new_tensor((1., 2., 3.))
                loss += F.cross_entropy(outputs[4][known], kind[known], weight=weights)
        if rhythm:
            duration, proposal, _, change, logits = outputs[3]
            duration_target = data["duration_target"]
            known = (duration_target >= 0).all(1)
            if known.any():
                target = model.duration_index(duration_target[known])
                old = model.duration_index(data["duration_original"][known])
                row = torch.arange(len(target), device=target.device)
                error = (target != old).float()
                if proposals:
                    weak = ~data["kept"][known]
                    weights = 1 + weak.float()
                    loss -= ((proposal[known][row, target]+1e-7).log()*weights).mean()
                else:
                    loss -= ((duration[known][row, target]+1e-7).log()*(1+error)).mean()
                    loss -= .3*(proposal[known][row, target]+1e-7).log().mean()
                    loss += .15*F.binary_cross_entropy(change[known], error)
            for index, (values, weight) in enumerate(zip(logits, (.5, .25, .2, .15))):
                known = duration_target[:, index] >= 0
                if known.any():
                    loss += weight * F.cross_entropy(values[known], duration_target[known, index])
            if joint_event:
                known = (data["target"] >= 0) & (duration_target >= 0).all(1)
                if known.any():
                    duration_target_id = model.duration_index(duration_target[known])
                    joint_target = data["target"][known] * len(DURATIONS) + duration_target_id
                    old_duration_id = model.duration_index(data["duration_original"][known])
                    old_pair = data["original"][known].clamp_min(0) * len(DURATIONS) + old_duration_id
                    weights = 1 + 1.5 * (old_pair != joint_target).float()
                    joint_weight = 1.25 if variant == "v2" else .75
                    loss -= joint_weight * (outputs[4][known].gather(1, joint_target[:, None])[:, 0] * weights).sum() / weights.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        schedule.step()
        if step % 100 == 0 or step == steps:
            model.eval()
            if proposals:
                pitch_threshold = initial["threshold"]
                score, weak_threshold, domains = validate_proposals(model, development, pitch_threshold)
                threshold = dict(pitch=pitch_threshold, weak=weak_threshold)
            elif joint_event:
                score, joint_thresholds, domains = validate_joint_event(model, development)
                threshold = dict(joint=joint_thresholds)
            elif rhythm_context:
                strategy = "proposal" if calibrated else "mixture"
                score, threshold, domains = validate_rhythm_context(model, development, initial["threshold"], strategy)
            else:
                score, threshold, domains = validate(model, development)
            metric = ("development_event_f1" if proposals else
                      "development_joint_pair_gain" if joint_event else "development_gain")
            result = dict(step=step, loss=float(loss.detach()),
                          threshold=threshold, domains=domains)
            result[metric] = 100 * score
            log.append(result)
            save(dest / "training.json", log)
            print(result, flush=True)
            if score > best:
                best = score
                temporary = dest / "best.tmp"
                torch.save(dict(model=model.state_dict(), options=options, threshold=threshold,
                                source_staves={d: len(s) for d, s in training.items()}, seed=seed,
                                expert_sha256=(None if expert is None else hashlib.sha256(expert.read_bytes()).hexdigest()),
                                proposal_source=(json.loads((destination / "proposal_source.json").read_bytes())
                                                 if proposals else None), **{
                                    k: v for k, v in result.items() if k != "threshold"}), temporary)
                temporary.replace(dest / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["extract", "train"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--seed", type=int, default=77141)
    parser.add_argument("--rhythm", action="store_true", help="Cache matched rhythmic attributes")
    parser.add_argument("--rhythm-context", choices=["wide", "local"],
                        help="Use the extended rhythmic pixels or the local-view control")
    parser.add_argument("--calibrated-duration", action="store_true",
                        help="Calibrate changes to the baseline from the independent duration proposal")
    parser.add_argument("--proposals", action="store_true", help="Train with weak peaks and event labels")
    parser.add_argument("--joint-event", action="store_true",
                        help="Train a low-rank joint pitch-duration posterior on matched notes")
    parser.add_argument("--variant", choices=["full", "no_attention", "no_grammar", "phase", "pitch_seed", "onset", "event_pitch", "event_pitch_residual", "deep", "v2"],
                        default="full")
    parser.add_argument("--destination", type=Path, default=DEST,
                        help="Isolate proposal caches and checkpoints for this event expert")
    parser.add_argument("--expert", type=Path,
                        help="Use a direction-three print expert for event and weak-peak extraction")
    parser.add_argument("--capture-event-pitch", action="store_true",
                        help="Cache direction-three native pitch posteriors for each event")
    parser.add_argument("--proposal-radius", type=float, default=1.0,
                        help="Staff-normalized supervision radius for weak candidate labels")
    args = parser.parse_args()
    if args.proposals and args.rhythm_context:
        parser.error("--proposals and --rhythm-context select separate model variants")
    if args.joint_event and (args.proposals or args.rhythm_context or args.calibrated_duration):
        parser.error("--joint-event is a standalone duration-refiner variant")
    if args.calibrated_duration and not args.rhythm_context:
        parser.error("--calibrated-duration requires --rhythm-context")
    rhythm = args.rhythm or args.proposals or args.joint_event or bool(args.rhythm_context)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    if args.command == "extract":
        expert = None if args.expert is None else args.expert.resolve()
        extract(args.limit, rhythm=rhythm, proposals=args.proposals, rhythm_context=args.rhythm_context,
                destination=args.destination, expert=expert,
                proposal_radius=args.proposal_radius,
                capture_event_pitch=args.capture_event_pitch)
    else:
        train(args.steps, args.seed, args.variant, rhythm=rhythm,
              proposals=args.proposals, rhythm_context=args.rhythm_context, calibrated=args.calibrated_duration,
              destination=args.destination, joint_event=args.joint_event, expert=args.expert)
