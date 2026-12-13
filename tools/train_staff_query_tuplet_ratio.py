"""Calibrate triplet addition and removal on positioned source events."""
import argparse
import hashlib

import torch
from torch.nn import functional as F

from staff_query_data import save
from staff_query_tuplets import (TRIPLET_RATIOS, TupletMarkHead, TupletRatioFusion,
                                ratio_changes, ratio_features, select_members)
from train_staff_query_tuplet_marks import DEST, source, tensor


@torch.inference_mode()
def collect(stage, marks, threshold):
    feature_rows, status_rows, labels = [], [], []
    for staff in source(stage):
        data = tensor(staff)
        output, numeral = marks(data)
        selected = select_members(output, data["xy"], threshold, True)
        features, current, eligible = ratio_features(output, numeral, data, selected)
        ratio = data["ratio"]
        truth = torch.isin(ratio, ratio.new_tensor(TRIPLET_RATIOS))
        valid = eligible & (truth | (ratio == 0))
        feature_rows.append(features[valid])
        status_rows.append(current[valid])
        labels.append(truth[valid])
    return tuple(torch.cat(rows) for rows in (feature_rows, status_rows, labels))


@torch.inference_mode()
def validate(model, features, current, truth):
    probability = model(features).sigmoid()
    eligible = torch.ones_like(current)
    grid = (.2, .3, .4, .5, .6, .7, .8, .9, .95, .975, .99, 1.01)
    thresholds, scores = {}, {}
    for direction in ("add", "remove"):
        records = []
        disabled = dict(add=1.01, remove=1.01)
        for threshold in grid:
            add, remove = ratio_changes(probability, current, eligible, dict(disabled, **{direction: threshold}))
            changed = add if direction == "add" else remove
            right = int((changed & (current != truth)).sum())
            wrong = int((changed & (current == truth)).sum())
            records.append((right-wrong, threshold, right, wrong))
        _, thresholds[direction], right, wrong = max(records)
        scores[direction] = dict(fixes=right, errors=wrong)
    correct = int((current == truth).sum())
    gain = sum(d["fixes"]-d["errors"] for d in scores.values())
    return dict(thresholds=thresholds, baseline=correct, predicted=correct+gain,
                total=len(truth), positive=int(truth.sum()), **scores)


def train(steps):
    path = DEST / "marks.pt"
    source_checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    marks = TupletMarkHead().cuda().eval()
    marks.load_state_dict(source_checkpoint["weights"])
    features, current, truth = collect("train", marks, source_checkpoint["threshold"])
    development = collect("validation", marks, source_checkpoint["threshold"])
    print("source events", len(truth), len(development[2]), "training disagreements",
          int((current != truth).sum()), flush=True)
    features, truth = features.clone(), truth.float()
    torch.manual_seed(77141)
    head = TupletRatioFusion().cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002)
    best, history = -1, []
    for step in range(1, steps+1):
        indices = torch.randint(len(truth), (1024,), device=truth.device)
        output = head(features[indices])
        loss = F.binary_cross_entropy_with_logits(output, truth[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 and step != steps:
            continue
        result = dict(step=step, **validate(head, *development))
        print(result, flush=True)
        history.append(result)
        save(DEST / "ratio_training.json", history)
        if result["predicted"] > best:
            best = result["predicted"]
            temporary = DEST / "ratio.tmp"
            torch.save(dict(weights=head.state_dict(), marks_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            **result), temporary)
            temporary.replace(DEST / "ratio.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=700)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train(parser.parse_args().steps)
