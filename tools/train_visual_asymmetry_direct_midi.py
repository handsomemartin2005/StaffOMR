"""Train and evaluate coordinate-free direct-MIDI OLiMPiC controls."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import hashlib
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acl_cohorts import D, OL, ROOT, load, save, sha
from divisi_fixed_candidates import blocks, coordinates
from divisi_same_encoder import rp, SEED
from eval_divisi_same_encoder import panels
from eventnet_module_mixed5_rests import entries_for
from eventnet_modern import ModernVisualStem
from eventnet_source_replay import BlockSampling, DOMAINS
from staff_query_model import (DIM, CLEF_BASES, HEIGHT, MID, SPACE, RATIOS,
                               EventNet, layer, training_batch)
from summarize_eventnet_dual import write


OUT = D / "eventnet_dual" / "visual_asymmetry_direct_midi"
ARMS = ("cnn", "convnext_lite")
MIDI_SEMITONES = torch.tensor([0, 2, 4, 5, 7, 9, 11], device="cuda")
ATTR_WEIGHTS = {"rest": .45, "typ": 1., "dots": .5, "ratio": .28, "grace": .18}


class DirectMidiEventNet(EventNet):
    """Visual event readout without header, staff-position, or grammar inputs."""

    def __init__(self, arm):
        super().__init__(phase_film=False, sparse_events=False, pitch_grammar=False)
        if arm == "convnext_lite":
            self.visual = ModernVisualStem()
        elif arm != "cnn":
            raise ValueError(arm)
        self.fuse = layer(88, 80)
        self.midi_head = nn.Conv2d(80, 128, 1)

    def forward(self, x, header_tokens=None, return_features=False, style=None,
                event_indices=None, native=None):
        glyph = self.visual(x)
        glyph = glyph + self.local(glyph)
        coarse = self.context(glyph)
        visual = torch.cat((glyph, F.interpolate(coarse, size=glyph.shape[-2:],
                                                  mode="bilinear", align_corners=False)), 1)
        features = self.fuse(visual)
        heat = self.heat(features)[:, 0]
        dense = dict(zip(DIM, self.attrs(features).split(list(DIM.values()), 1)))
        if event_indices is not None:
            attrs, event_features = self.event_attributes(features, event_indices)
            return heat, attrs, event_features
        return (heat, dense, features) if return_features else (heat, dense)

    def event_attributes(self, features, indices, native_features=None, **kwargs):
        attrs, event_features = super().event_attributes(features, indices)
        midi = self.midi_head(features)[indices[:, 0], :, indices[:, 1], indices[:, 2]]
        attrs["midi"] = midi
        return attrs, event_features


def midi_targets(indices, labels):
    active = (labels[:, 0] == 0) & (labels[:, 4] >= 0) & (labels[:, 5] >= 0)
    y = indices[1, active]
    clef = labels[active, 5].long()
    alteration = labels[active, 4].long() - 2
    diatonic = torch.tensor(CLEF_BASES, device=labels.device)[clef] + torch.round(
        (MID + 2 * SPACE - y * 4) / (SPACE / 2)).long()
    midi = (diatonic // 7 + 1) * 12 + MIDI_SEMITONES[diatonic % 7] + alteration
    valid = (midi >= 0) & (midi < 128)
    return active, midi, valid


def direct_loss(model, batch):
    images, _, indices, labels = batch[:4]
    index_rows = indices.T
    heat, attrs, _ = model(images, event_indices=index_rows)
    b, y, col = indices
    positive = torch.zeros_like(heat)
    positive[b, y, col] = 1
    probability = heat.sigmoid()
    adjacent = F.max_pool2d(positive[:, None], (1, 3), 1, (0, 1))[:, 0] - positive
    loss = (F.softplus(-heat) * (1 - probability).square() * positive
            + F.softplus(heat) * probability.square() * (1 - positive - .85 * adjacent)).sum()
    loss = loss / max(1, len(b))
    for name, weight in ATTR_WEIGHTS.items():
        target = labels[:, list(DIM).index(name)]
        active = target >= 0
        if active.any():
            loss = loss + weight * F.cross_entropy(attrs[name][active], target[active])
    active, targets, valid = midi_targets(indices, labels)
    if valid.any():
        loss = loss + .7 * F.cross_entropy(attrs["midi"][active][valid], targets[valid])
    return loss


def with_source_rests(data):
    source_ids = set(data.man["folds"][OL]["train"]["480"])
    entries, headers, target_ids, domains, extra = entries_for(data)
    source_entries = [entry for entry in entries if entry[0] in source_ids]
    target_entries = [entry for entry in entries if entry[0] not in source_ids]
    source_indices = [index for index, entry in enumerate(entries) if entry[0] in source_ids]
    if isinstance(headers, tuple):
        source_headers = tuple(value[source_indices] for value in headers)
    else:
        source_headers = headers[source_indices]
    assert len(source_ids) == 480 and len(target_ids) == 14
    assert len(source_entries) + len(target_entries) == len(entries)
    assert set(entry[0] for entry in source_entries) == source_ids
    assert set(entry[0] for entry in target_entries) == set(target_ids)
    return entries, source_entries, target_entries, headers, source_headers, target_ids, domains, extra


def train_one(arm, source_entries, entries, source_headers, headers, target_ids, domains, lock):
    model_path = OUT / "models" / arm / "selected.pt"
    result_path = OUT / "models" / arm / "result.json"
    if result_path.exists():
        result = load(result_path)
        assert result["protocol"] == lock and result["checkpoint"] == sha(model_path)
        return result
    torch.manual_seed(SEED)
    model = DirectMidiEventNet(arm).cuda()
    logs, streams, checkpoints = [], {}, {}
    start = time.monotonic()
    for stage, stage_entries, stage_headers, steps, mixed in (
            ("source", source_entries, source_headers, 1200, False),
            ("mixed5", entries, headers, 120, True)):
        torch.manual_seed(SEED + (10000 if mixed else 0))
        rng = np.random.default_rng(SEED + (10000 if mixed else 0))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0015 if not mixed else .00035)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, steps, eta_min=(.0015 if not mixed else .00035) / 12)
        if mixed:
            groups = [np.flatnonzero(domains == domain) for domain in (*DOMAINS, OL)]
            # entry order from entries_for is identical to the mixed labels.
            assert len(stage_entries) == len(domains)
        digest = hashlib.sha256()
        seen = set()
        model.train()
        for step in range(steps):
            sampler = BlockSampling(rng, groups) if mixed else rng
            batch = training_batch(stage_entries, stage_headers, sampler, n=24, key_targets=True)
            if mixed:
                assert sampler.picked is not None
                digest.update(sampler.picked.tobytes())
                seen.update(stage_entries[index][0] for index in sampler.picked
                            if stage_entries[index][0] in target_ids)
                assert sum(domains[sampler.picked] == OL) == 6
            loss = direct_loss(model, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            logs.append(float(loss.detach()))
            if step % 100 == 99:
                print(arm, stage, step + 1, logs[-1], flush=True)
        assert np.isfinite(logs).all()
        if mixed:
            assert seen == set(target_ids)
            streams[stage] = digest.hexdigest()
        stage_path = OUT / "models" / arm / f"{stage}.pt"
        stage_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=model.state_dict(), step=steps), stage_path)
        checkpoints[stage] = sha(stage_path)
    torch.save(dict(model=model.state_dict(), step=120, threshold=.25), model_path)
    selected_hash = sha(model_path)
    checkpoints["selected"] = selected_hash
    result = dict(protocol=lock, arm=arm, seed=SEED, source_steps=1200, mixed_steps=120,
                  source_systems=480, support_systems=len(target_ids), source_rests=910,
                  support_rests=46, mixed_batch="18 source + 6 OLiMPiC support",
                  streams=streams, checkpoints=checkpoints, checkpoint=selected_hash,
                  seconds=time.monotonic() - start, losses=logs)
    save(result_path, result)
    return result


def duration_string(rest, typ, dots, ratio, grace):
    if rest:
        return "0"
    a, b = RATIOS[ratio]
    value = Fraction(2) ** (typ - 4) * (2 - Fraction(1, 2 ** dots)) * Fraction(b, a)
    return str(Fraction(0) if grace else value)


@torch.inference_mode()
def predict_fixed(model, data, ids, points):
    from divisi_fixed_candidates import blocks as candidate_blocks
    bank = {(sample_id, staff): (torch.zeros(9, device="cuda"),
                                 torch.zeros(15, device="cuda"))
            for sample_id in ids for (_, staff, _, _), _header in data.cache[sample_id]}
    batches = list(candidate_blocks(data, ids, bank, points))
    result = {sample_id: [] for sample_id in ids}
    for tiles, header, indices, keys, _ in batches:
        images = torch.as_tensor(np.stack(tiles), device="cuda")[:, None].float() / 255
        index_tensor = torch.tensor(indices, device="cuda")
        _, attrs, _ = model(images, event_indices=index_tensor)
        midi = attrs["midi"].argmax(-1).cpu().tolist()
        rows = {name: values.argmax(-1).cpu().tolist() for name, values in attrs.items()
                if name in DIM}
        for (sample_id, staff, x, y), pitch, rest, typ, dots, ratio, grace in zip(
                keys, midi, rows["rest"], rows["typ"], rows["dots"], rows["ratio"],
                rows["grace"], strict=True):
            result[sample_id].append([staff, x, y, int(pitch),
                                      duration_string(rest, typ, dots, ratio, grace)])
    for sample_id in ids:
        assert [tuple(row[:3]) for row in result[sample_id]] == points[sample_id]
    return result


def score_predictions(predictions, reference, assignments):
    counts = Counter(matched=0, pitch=0, duration=0, joint=0)
    for sample_id, page in reference.items():
        matched = dict(assignments[sample_id])
        gold = page["items"]
        predicted = predictions[sample_id]
        for note_index, event_index in matched.items():
            counts["matched"] += 1
            pitch_ok = int(predicted[event_index][3]) == int(gold[note_index][3])
            duration_ok = predicted[event_index][4] == gold[note_index][4]
            counts["pitch"] += int(pitch_ok)
            counts["duration"] += int(duration_ok)
            counts["joint"] += int(pitch_ok and duration_ok)
    n = counts["matched"]
    return dict(**counts, pitch_acc=100 * counts["pitch"] / n,
                duration_acc=100 * counts["duration"] / n,
                joint_acc=100 * counts["joint"] / n)


@torch.inference_mode()
def evaluate_one(arm, checkpoint, data, main_panel):
    _, _, ids, pools = main_panel
    points = coordinates("main", ids, pools[5])
    model = DirectMidiEventNet(arm).cuda().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    predictions = predict_fixed(model, data, ids, points)
    reference = load(OUT.parents[0] / "binding" / "reference" / "main.json")
    assignments = load(OUT.parents[0] / "binding" / "main" / "matches.json")
    score = score_predictions(predictions, reference, assignments)
    target = OUT / "predictions" / f"{arm}.json"
    save(target, predictions)
    return dict(arm=arm, checkpoint=sha(checkpoint), predictions=sha(target), **score)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    data = rp.Data()
    entries, source_entries, _, headers, source_headers, target_ids, domains, extra = with_source_rests(data)
    config = dict(driver=sha(Path(__file__)), manifest=sha(D / "manifest.json"), seed=SEED,
                  arms=list(ARMS), target_ids=target_ids, source_ids=data.man["folds"][OL]["train"]["480"],
                  source_rests=910, target_rests=extra - 910, updates=[1200, 120], batch=24,
                  mixed_batch="18 source + 6 target", threshold=.25,
                  architecture="CNN or ConvNeXt-lite visual stem, direct 128-way MIDI head; no DINO header, HVSM, DPGL, phase FiLM, vertical-coordinate channel, or event-coordinate attention",
                  metric="Pitch, duration, and joint accuracy at identical RT-DETR-L matched positions on fixed OLiMPiC main 10 pages",
                  code={name: sha(ROOT / "tools" / f"{name}.py") for name in
                        ("staff_query_model", "eventnet_modern", "eventnet_source_replay",
                         "eventnet_module_mixed5_rests", "divisi_fixed_candidates")})
    protocol = OUT / "protocol.json"
    if protocol.exists():
        assert load(protocol) == config
    else:
        save(protocol, config)
    lock = sha(protocol)
    training = [train_one(arm, source_entries, entries, source_headers, headers,
                          target_ids, domains, lock)
                for arm in ARMS]
    save(OUT / "trained.json", dict(protocol=lock,
                                    models={r["arm"]: r["checkpoint"] for r in training}))
    main_panel = next(panel for panel in panels(data) if panel[0] == "main")
    results = [evaluate_one(result["arm"], OUT / "models" / result["arm"] / "selected.pt",
                            data, main_panel) for result in training]
    write(OUT / "scores.csv", results)
    save(OUT / "complete.json", dict(protocol=sha(protocol), trained=sha(OUT / "trained.json"),
                                      scores=sha(OUT / "scores.csv")))
    for row in results:
        print(row, flush=True)


if __name__ == "__main__":
    main()
