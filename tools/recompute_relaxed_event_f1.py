"""Recompute event scores with pitch OR duration matching.

This is a diagnostic only; the submitted joint pitch-duration Event-F1 is unchanged.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from rebuttal_metrics import kern_events, musicxml_element_events, xml_root

ROOT = Path(__file__).resolve().parents[1]
ADAPTED = ROOT / "outputs/rebuttal_20261025/B2/adapted"


def relaxed_matches(gold, pred):
    """Maximum one-to-one matches where pitch OR duration agrees."""
    edges = [[j for j, p in enumerate(pred) if g.pitch == p.pitch or g.duration == p.duration] for g in gold]
    seen = [-1] * len(pred)

    def visit(i, used):
        for j in edges[i]:
            if j in used:
                continue
            used.add(j)
            if seen[j] < 0 or visit(seen[j], used):
                seen[j] = i
                return True
        return False

    count = 0
    for i in range(len(gold)):
        if visit(i, set()):
            count += 1
    return count


def score(gold, pred):
    m = relaxed_matches(gold, pred)
    p = len(pred)
    g = len(gold)
    precision = 100 * m / p if p else 0.0
    recall = 100 * m / g if g else 0.0
    return {"matches": m, "predicted": p, "gold": g, "precision": precision,
            "recall": recall, "f1": 2 * precision * recall / (precision + recall)
            if precision + recall else 0.0}


def main():
    rows = []
    for dataset in ("polish", "debussy", "olimpic"):
        for folder in sorted((ADAPTED / dataset).iterdir()):
            if not folder.is_dir() or not (folder / "reference.musicxml").exists():
                continue
            if dataset == "polish":
                gold_path = ROOT / "data/ijcv_samples/polish-scores-test24" / f"{folder.name}.ekern.txt"
                gold, _ = kern_events(gold_path.read_text(encoding="utf-8"))
            else:
                gold = musicxml_element_events(xml_root(folder / "reference.musicxml"))
            methods = ["rigor", "zeus", "audiveris"] if dataset != "olimpic" else ["rigor", "zeus"]
            for method in methods:
                path = folder / f"{method}.musicxml"
                if not path.exists():
                    continue
                pred = []
                paths = sorted(folder.glob(f"{method}.musicxml")) if method != "audiveris" else sorted(folder.glob("audiveris*.musicxml"))
                for pred_path in paths:
                    pred.extend(musicxml_element_events(xml_root(pred_path), implicit_rest=False))
                rows.append({"dataset": dataset, "item_id": folder.name, "method": method, **score(gold, pred)})
            if dataset == "olimpic":
                source = ROOT / "outputs/ijcv_repro/smt_fp_grandstaff_olimpic_test200_raw/predictions" / f"{folder.name}.bekern.txt"
                if source.exists():
                    pred, _ = kern_events(source.read_text(encoding="utf-8"))
                    rows.append({"dataset": dataset, "item_id": folder.name, "method": "smt", **score(gold, pred)})
            if dataset in {"polish", "debussy"}:
                sample = folder.name
                pred_dir = ("smt_fp_grandstaff_polish_test24/predictions" if dataset == "polish" else
                            "smt_fp_grandstaff_debussy_transfer24" if dataset == "debussy" else
                            "smt_fp_grandstaff_olimpic_test200_raw/predictions")
                source = ROOT / "outputs/ijcv_repro" / pred_dir / f"{sample}.bekern.txt"
                if source.exists():
                    pred, _ = kern_events(source.read_text(encoding="utf-8"))
                    rows.append({"dataset": dataset, "item_id": sample, "method": "smt", **score(gold, pred)})
    out = ROOT / "outputs/rebuttal_20261025/relaxed_event_f1_or.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    for dataset in ("polish", "debussy", "olimpic"):
        for method in sorted({r["method"] for r in rows if r["dataset"] == dataset}):
            group = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
            total = {k: sum(r[k] for r in group) for k in ("matches", "predicted", "gold")}
            p = 100 * total["matches"] / total["predicted"] if total["predicted"] else 0
            r = 100 * total["matches"] / total["gold"] if total["gold"] else 0
            f = 2 * p * r / (p + r) if p + r else 0
            print(dataset, method, len(group), json.dumps({**total, "precision": p, "recall": r, "f1": f}))


if __name__ == "__main__":
    main()
