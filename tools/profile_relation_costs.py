"""Profile rule versus learned relation assembly on the frozen X1 test split."""
from __future__ import annotations

import copy
import json
import math
import re
import sys
import time
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rebuttal_20261025"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / ".local-tools/MungLinker"))
import run_rebuttal_munglinker as x1
import extract_symbol_shapes_v2_1 as rules

CLASS_MAP = x1.CLASS_MAP
Pairs = x1.Pairs


def p95(values):
    values = sorted(values)
    return values[max(0, math.ceil(0.95 * len(values)) - 1)] if values else None


def rule_page_time(annotation: Path) -> float:
    root = ET.parse(annotation).getroot()
    nodes = []
    for node in root.findall("Node"):
        left, top, width, height = [int(node.findtext(key)) for key in ("Left", "Top", "Width", "Height")]
        nodes.append({"id": node.findtext("Id"), "native_class": node.findtext("ClassName"), "bbox": [left, top, left + width, top + height], "outlinks": (node.findtext("Outlinks") or "").split()})
    staves = [n for n in nodes if n["native_class"] == "staff"]
    spacing = float(np.median([(n["bbox"][3] - n["bbox"][1]) / 4 for n in staves])) if staves else 12.0
    symbols = []
    for node in nodes:
        cls = CLASS_MAP.get(node["native_class"])
        if cls is None:
            continue
        center = (node["bbox"][1] + node["bbox"][3]) / 2
        staff = min(range(len(staves)), key=lambda i: abs(center - (staves[i]["bbox"][1] + staves[i]["bbox"][3]) / 2)) if staves else None
        symbols.append({**node, "class": cls, "attributes": {"staff": staff, "staff_space": spacing}, "relations": []})
    started = time.perf_counter()
    rules.build_relations(copy.deepcopy(symbols))
    return time.perf_counter() - started


def main():
    pages = x1.read_json(OUT / "X1/pages.json")
    candidates = x1.read_json(OUT / "X1/candidates.json")
    test_pages = [p for p in pages if p["split"] == "test"]
    test_rows = [r for r in candidates if r["split"] == "test"]
    process = psutil.Process()

    rule_rows = []
    for page in test_pages:
        # Annotation paths in X1 are repository-relative.
        elapsed = rule_page_time(ROOT / page["annotation"])
        rule_rows.append({"page": page["page"], "seconds": elapsed, "rss_bytes": process.memory_info().rss})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = x1.BaseConvnet().to(device).eval()
    checkpoint = torch.load(OUT / "X1/best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    params = sum(p.numel() for p in model.parameters())
    learned_rows = []
    with torch.inference_mode():
        for page in test_pages:
            page_index = pages.index(page)
            rows = [r for r in test_rows if r["page_index"] == page_index]
            dataset = Pairs(pages, rows)
            loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)
            # One warmup batch per page keeps kernel compilation out of timing.
            first = next(iter(loader), None)
            if first is None:
                continue
            warm_inputs = first[0].to(device)
            _ = model(warm_inputs)
            if device.type == "cuda":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            seen = 0
            for inputs, _labels in loader:
                _ = model(inputs.to(device))
                seen += len(inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            learned_rows.append({"page": page["page"], "pairs": seen, "seconds": time.perf_counter() - started,
                                 "rss_bytes": process.memory_info().rss,
                                 "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
                                 "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else 0})

    total_wall = x1.read_json(OUT / "X1/summary.json").get("elapsed_seconds")
    report = {
        "protocol": {"scope": "MUSCIMA++ writer-disjoint X1 test pages", "test_pages": len(test_pages), "device": str(device), "batch_size": 256, "warmup": "one page batch excluded", "rule_input": "annotation XML symbols and staff geometry", "learned_input": "same X1 candidate tensors and frozen checkpoint"},
        "model": {"architecture": "MuNGLinker public BaseConvnet", "checkpoint": "X1/best.pt", "trainable_parameters": params, "checkpoint_epoch": checkpoint.get("epoch")},
        "rule": {"pages": len(rule_rows), "mean_seconds": mean(r["seconds"] for r in rule_rows), "p95_seconds": p95([r["seconds"] for r in rule_rows]), "total_seconds": sum(r["seconds"] for r in rule_rows), "peak_process_rss_gib": max(r["rss_bytes"] for r in rule_rows) / 2**30},
        "learned": {"pages": len(learned_rows), "mean_seconds": mean(r["seconds"] for r in learned_rows), "p95_seconds": p95([r["seconds"] for r in learned_rows]), "total_seconds": sum(r["seconds"] for r in learned_rows), "peak_process_rss_gib": max(r["rss_bytes"] for r in learned_rows) / 2**30, "peak_cuda_allocated_gib": max(r["peak_cuda_allocated_bytes"] for r in learned_rows) / 2**30, "peak_cuda_reserved_gib": max(r["peak_cuda_reserved_bytes"] for r in learned_rows) / 2**30},
        "training": {"epochs": 10, "relation_annotations": "four shared relation families on writer-disjoint train pages; edge labels required", "recorded_elapsed_seconds": total_wall, "elapsed_scope": "X1 script wall time including training, checkpointing and test scoring; stage-specific training timer was not recorded"},
        "per_page": {"rule": rule_rows, "learned": learned_rows},
    }
    (OUT / "X1/relation_cost_profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
