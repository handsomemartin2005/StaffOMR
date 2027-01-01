"""Test left and right context at one frozen Divisi proposal at a time.

Each copy retains all proposals in the original tile, including false positives.
The decoder gets no XML attributes. Reference cues enter only the final counts.
"""
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from acl_cohorts import ROOT, load, save, sha
from acl_ol_memory import Context
from analyze_visual_asymmetry_slices import notation_cues
import divisi_fixed_candidates as fixed
from run_eventnet_dual import configure
from score_divisi_binding import match, token
from staff_query_model import DIM, attrs_to_event

OUT = fixed.OUT / "independent_side_masks"
VIEWS = ("clean", "left", "right")
OFFSETS = (-10, 10)
HALF_WIDTH, HALF_HEIGHT = 4, 6
BATCH = 16


def repeated_tiles(batch, widths):
    tiles, headers, indices, keys, priors = batch
    groups = defaultdict(list)
    for slot, (tile, row, col) in enumerate(indices):
        groups[tile].append(slot)
    # Only compare predictions where both full masks fit in the staff image.
    targets = []
    margin = max(map(abs, OFFSETS)) + HALF_WIDTH
    for slot, (system, staff, x, y) in enumerate(keys):
        if margin <= x < widths[system, staff] - margin and HALF_HEIGHT <= y < 128 - HALF_HEIGHT:
            targets.append(slot)
    for start in range(0, len(targets), BATCH):
        images, tokens, coords, votes, select, output = [], [], [], [], [], []
        for slot in targets[start:start + BATCH]:
            tile, row, col = indices[slot]
            x, y = col * 4, row * 4
            assert margin <= x < tiles[tile].shape[1] - margin
            for view, offset in zip(VIEWS, (0, *OFFSETS), strict=True):
                image = tiles[tile].copy()
                if offset:
                    image[y - HALF_HEIGHT:y + HALF_HEIGHT + 1,
                          x + offset - HALF_WIDTH:x + offset + HALF_WIDTH + 1] = 0
                for other in groups[tile]:
                    if other == slot:
                        select.append(len(coords))
                    coords.append((len(images), *indices[other][1:]))
                    votes.append(priors[other])
                images.append(image)
                tokens.append(headers[tile])
                output.append((keys[slot], view))
        yield images, tokens, coords, votes, select, output


@torch.inference_mode()
def predict(model, batches, widths):
    context = Context(model)
    predictions = defaultdict(dict)
    for batch in batches:
        for images, tokens, coords, votes, select, output in repeated_tiles(batch, widths):
            inputs = torch.as_tensor(np.stack(images), device="cuda")[:, None].float() / 255
            context.c, context.k = (torch.stack(v) for v in zip(*votes))
            indices = torch.tensor(coords, device=inputs.device)
            targets = torch.tensor(select, device=inputs.device)
            _, attrs, _ = model(inputs, torch.stack(tokens), event_indices=indices, native=inputs)
            rows = torch.stack([attrs[name][targets].argmax(-1) for name in DIM], dim=1)
            pitch = attrs["pitch"][targets].flatten(1).argmax(-1)
            rows[:, 4], rows[:, 5] = pitch % 5, pitch // 5
            for (key, view), row in zip(output, rows.cpu().tolist(), strict=True):
                p, d = attrs_to_event(row, key[-1])
                assert view not in predictions[key]
                predictions[key][view] = [p, str(d)]
    by_system = defaultdict(list)
    for (system, staff, x, y), results in predictions.items():
        assert tuple(results) == VIEWS
        by_system[system].append([staff, x, y, results])
    return by_system


def score(panel, tab, points, predictions):
    gold = load(fixed.OUT / "reference" / f"{panel}.json")
    mapping = load(fixed.OUT / panel / "matches.json")
    counts = defaultdict(Counter)
    for system, record in gold.items():
        annotations = notation_cues(ROOT / tab[system]["reference"])
        pairs = dict(mapping[system])
        assert pairs == match([v[:3] for v in record["items"]], points[system])
        results = {tuple(e[:3]): e[3] for e in predictions.get(system, [])}
        for ref, prop in pairs.items():
            key = points[system][prop]
            if key not in results:
                continue
            note = record["items"][ref]
            cue = annotations[note[6]]
            pitch_group = "accidental" if cue["accidental"] else "unmarked"
            duration_group = "dotted" if cue["dot"] else "undotted"
            counts[pitch_group]["n"] += 1
            counts[duration_group]["n"] += 1
            for view, pair in results[key].items():
                pitch, duration = token(*pair)
                counts[pitch_group][view] += int(str(pitch) == note[3])
                counts[duration_group][view] += int(str(duration) == note[4])
    return counts


def main():
    configure()
    cv2.setNumThreads(1)
    data = fixed.rp.Data()
    weights = fixed.weights("dual")
    protocol = load(fixed.OUT / "protocol.json")
    assert protocol["weights"]["dual"] == sha(weights)
    assert protocol["manifest"] == data.man["frozen"]
    config = dict(driver=sha(Path(__file__)), checkpoint=sha(weights),
                  protocol=sha(fixed.OUT / "protocol.json"), offsets=list(OFFSETS),
                  width=2 * HALF_WIDTH + 1, height=2 * HALF_HEIGHT + 1,
                  fill=0, votes="rescaled", views=list(VIEWS))
    summary = {}
    full = defaultdict(Counter)
    for panel, tab, ids, pools in fixed.panels(data):
        points = fixed.coordinates(panel, ids, pools[5])
        path = OUT / f"{panel}.json"
        if not path.exists():
            widths = {(i, j): im.shape[1] for i in ids for (_, j, im, _), _ in data.cache[i]}
            bank = fixed.rp.header_memory(data, pools[5], ids, False)
            batches = fixed.blocks(data, ids, bank, points)
            predictions = predict(fixed.network("dual", weights), batches, widths)
            save(path, dict(config=config, predictions=predictions))
        result = load(path)
        assert result["config"] == config
        scores = score(panel, tab, points, result["predictions"])
        for group, counts in scores.items():
            full[group].update(counts)
        summary[panel] = dict(predictions=sha(path), scores=scores)
        print(panel, dict(scores), flush=True)
    assert sum(full[g]["n"] for g in ("accidental", "unmarked")) == sum(
        full[g]["n"] for g in ("dotted", "undotted"))
    save(OUT / "summary.json", dict(config=config, panels=summary, full=full))
    print("full", dict(full), flush=True)


if __name__ == "__main__":
    main()
