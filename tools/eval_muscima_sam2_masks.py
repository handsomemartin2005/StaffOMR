from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
for path in (TOOLS,):
    value = str(path)
    while value in sys.path:
        sys.path.remove(value)
    sys.path.insert(0, value)

ANNOTATIONS = ROOT / "data/muscima_pp/MUSCIMA-pp_v2.0/v2.0/data/annotations"
IMAGES = ROOT / "data/muscima_pp/CVC_MUSCIMA_PP_Annotated-Images/fulls"
DEFAULT_CHECKPOINT = ROOT / "outputs/models/sam2/sam2.1_hiera_tiny.pt"
DEFAULT_CLASSES = ("noteheadFull", "noteheadHalf", "stem", "beam")
PROMPT_CLASS_MAP = {
    "noteheadFull": "filled_notehead",
    "noteheadHalf": "open_notehead",
    "stem": "stem",
    "beam": "beam",
}


def decode_rle(mask_text: str, height: int, width: int) -> np.ndarray:
    values: list[np.ndarray] = []
    total = 0
    for token in mask_text.split():
        value_text, count_text = token.split(":", 1)
        count = int(count_text)
        total += count
        values.append(np.full(count, int(value_text), dtype=np.uint8))
    if total != height * width:
        raise ValueError(f"RLE length {total} != mask size {height}x{width}")
    return np.concatenate(values).reshape(height, width).astype(bool)


def _dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    result = mask.copy()
    for _ in range(radius):
        padded = np.pad(result, 1)
        neighbors = [
            padded[dy : dy + result.shape[0], dx : dx + result.shape[1]]
            for dy in range(3)
            for dx in range(3)
        ]
        result = np.logical_or.reduce(neighbors)
    return result


def _erode(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, constant_values=False)
    neighbors = [
        padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
        for dy in range(3)
        for dx in range(3)
    ]
    return np.logical_and.reduce(neighbors)


def mask_metrics(pred: np.ndarray, gold: np.ndarray, staff: np.ndarray | None = None) -> dict[str, float]:
    pred = pred.astype(bool)
    gold = gold.astype(bool)
    intersection = int(np.logical_and(pred, gold).sum())
    union = int(np.logical_or(pred, gold).sum())
    pred_area = int(pred.sum())
    gold_area = int(gold.sum())
    pred_boundary = np.logical_xor(pred, _erode(pred))
    gold_boundary = np.logical_xor(gold, _erode(gold))
    boundary_precision = (
        np.logical_and(pred_boundary, _dilate(gold_boundary)).sum() / max(1, pred_boundary.sum())
    )
    boundary_recall = (
        np.logical_and(gold_boundary, _dilate(pred_boundary)).sum() / max(1, gold_boundary.sum())
    )
    boundary_f1 = (
        2.0 * boundary_precision * boundary_recall / (boundary_precision + boundary_recall)
        if boundary_precision + boundary_recall
        else 0.0
    )
    outside = np.logical_and(pred, np.logical_not(gold))
    staff_leak = 0.0
    dice = 2.0 * intersection / max(1, pred_area + gold_area)
    staff_intersection_recall = 0.0
    staff_intersection_pixels = 0
    if staff is not None:
        staff_leak = float(np.logical_and(outside, staff).sum()) / max(1, pred_area)
        # MUSCIMA stores staff lines and symbol ink as separate annotation
        # layers. A fixed 2-pixel band measures the physical crossing region
        # without requiring the layers to share identical pixels.
        staff_band = _dilate(staff, radius=2)
        gold_staff = np.logical_and(gold, staff_band)
        staff_intersection_pixels = int(gold_staff.sum())
        staff_intersection_recall = float(np.logical_and(pred, gold_staff).sum()) / max(1, staff_intersection_pixels)
    return {
        "iou": intersection / union if union else 1.0,
        "dice": float(dice),
        "boundary_f1": float(boundary_f1),
        "leakage": float(outside.sum()) / max(1, pred_area),
        "background_leakage": float(outside.sum()) / max(1, pred_area),
        "staff_leakage": staff_leak,
        "staff_intersection_recall": float(staff_intersection_recall),
        "foreground_recall_at_staff_intersections": float(staff_intersection_recall),
        "staff_intersection_pixels": float(staff_intersection_pixels),
        "area_ratio": pred_area / max(1, gold_area),
    }


def parse_nodes(path: Path) -> list[dict[str, Any]]:
    nodes = []
    for node in ET.parse(path).getroot().findall("Node"):
        height = int(node.findtext("Height", "0"))
        width = int(node.findtext("Width", "0"))
        nodes.append(
            {
                "id": node.findtext("Id", ""),
                "class": node.findtext("ClassName", ""),
                "top": int(node.findtext("Top", "0")),
                "left": int(node.findtext("Left", "0")),
                "height": height,
                "width": width,
                "mask": decode_rle(node.findtext("Mask", ""), height, width),
            }
        )
    return nodes


def annotation_writer_id(path: Path) -> int:
    match = re.search(r"W-(\d+)", path.stem)
    if not match:
        raise ValueError(f"Cannot parse writer id: {path.name}")
    return int(match.group(1))


def parse_writer_spec(value: str) -> set[int]:
    result: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            result.update(range(int(left), int(right) + 1))
        else:
            result.add(int(part))
    return result


def build_staff_groups(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group staff-line annotations into ordered five-line staff systems."""
    ys = sorted(float(node["top"]) + 0.5 * float(node["height"]) for node in nodes if node["class"] == "staffLine")
    if not ys:
        return []
    groups: list[list[float]] = []
    for y in ys:
        if not groups or y - groups[-1][-1] > 2.5 * max(1.0, (ys[1] - ys[0]) if len(ys) > 1 else 8.0):
            groups.append([])
        groups[-1].append(y)
    return [
        {"index": index, "lines": lines, "staff_space": float(np.median(np.diff(lines))) if len(lines) > 1 else 8.0}
        for index, lines in enumerate(groups)
        if len(lines) >= 2
    ]


def prompt_symbol(node: dict[str, Any], staves: list[dict[str, Any]], page_shape: tuple[int, int]) -> dict[str, Any]:
    cls = PROMPT_CLASS_MAP[node["class"]]
    x0, y0 = node["left"], node["top"]
    x1, y1 = x0 + node["width"], y0 + node["height"]
    cy = 0.5 * (y0 + y1)
    staff = min(staves, key=lambda item: min(abs(cy - line) for line in item["lines"])) if staves else None
    attrs = {"staff_space": staff["staff_space"] if staff else 8.0}
    if staff:
        attrs["staff"] = staff["index"]
    return {"id": str(node["id"]), "class": cls, "bbox": [x0, y0, x1, y1], "attributes": attrs}


def place_local(node: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    result = np.zeros(shape, dtype=bool)
    top, left = node["top"], node["left"]
    bottom = min(shape[0], top + node["height"])
    right = min(shape[1], left + node["width"])
    result[top:bottom, left:right] = node["mask"][: bottom - top, : right - left]
    return result


def aggregate(rows: list[dict[str, Any]], source: str, class_name: str | None = None) -> dict[str, Any]:
    selected = [
        row for row in rows if row["source"] == source and (class_name is None or row["class"] == class_name)
    ]
    metrics = (
        "iou",
        "dice",
        "boundary_f1",
        "leakage",
        "background_leakage",
        "staff_leakage",
        "staff_intersection_recall",
        "foreground_recall_at_staff_intersections",
        "area_ratio",
    )
    return {
        "instances": len(selected),
        **{
            metric: float(np.mean([row[metric] for row in selected])) if selected else 0.0
            for metric in metrics
        },
    }


def main() -> None:
    import refine_masks_sam2

    parser = argparse.ArgumentParser(description="Evaluate zero-shot SAM2 masks against MUSCIMA++ instance masks.")
    parser.add_argument("--pages", type=int, default=2)
    parser.add_argument("--writers", default="", help="Optional writer split, e.g. 41-50.")
    parser.add_argument("--per-class", type=int, default=15)
    parser.add_argument("--classes", default=",".join(DEFAULT_CLASSES))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model-cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--decoder-state", type=Path)
    parser.add_argument(
        "--single-mask",
        action="store_true",
        help="Evaluate the single-mask token used by decoder fine-tuning.",
    )
    parser.add_argument("--mask-threshold", type=float, help="Override the SAM2 logit threshold.")
    parser.add_argument(
        "--strategies",
        default="box_only,box_positive,box_pos_neg_staff_unfiltered,box_pos_neg_staff_protected",
        help="Comma-separated prompt strategies to evaluate.",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/muscima_sam2_mask_baseline")
    args = parser.parse_args()
    classes = tuple(item.strip() for item in args.classes.split(",") if item.strip())
    strategies = tuple(item.strip() for item in args.strategies.split(",") if item.strip())
    allowed_strategies = set(refine_masks_sam2.LEGACY_STRATEGIES)
    unknown = sorted(set(strategies) - allowed_strategies)
    if unknown:
        parser.error(f"unknown strategies: {', '.join(unknown)}")
    all_paths = sorted(ANNOTATIONS.glob("*.xml"))
    if args.writers:
        writers = parse_writer_spec(args.writers)
        all_paths = [path for path in all_paths if annotation_writer_id(path) in writers]
    xml_paths = all_paths[: args.pages]
    if len(xml_paths) != args.pages:
        raise RuntimeError(f"Requested {args.pages} pages, found {len(xml_paths)}")
    predictor = refine_masks_sam2.load_predictor(
        args.checkpoint.resolve(), args.model_cfg, refine_masks_sam2.choose_device(args.device)
    )
    if args.mask_threshold is not None:
        predictor.mask_threshold = float(args.mask_threshold)
    rows: list[dict[str, Any]] = []

    import torch

    if args.decoder_state:
        state = torch.load(args.decoder_state.resolve(), map_location=predictor.device, weights_only=True)
        predictor.model.sam_mask_decoder.load_state_dict(state)
    with torch.inference_mode():
        for xml_path in xml_paths:
            page_id = xml_path.stem
            image_path = IMAGES / f"{page_id}.png"
            image = np.array(Image.open(image_path).convert("RGB"), copy=True)
            nodes = parse_nodes(xml_path)
            page_shape = image.shape[:2]
            staff_mask = np.zeros(page_shape, dtype=bool)
            for node in nodes:
                if node["class"] == "staffLine":
                    staff_mask |= place_local(node, page_shape)
            selected: list[dict[str, Any]] = []
            by_class: defaultdict[str, int] = defaultdict(int)
            for node in nodes:
                if node["class"] in classes and by_class[node["class"]] < args.per_class:
                    selected.append(node)
                    by_class[node["class"]] += 1

            staves = build_staff_groups(nodes)
            predictor.set_image(image)
            for node in selected:
                box = np.asarray(
                    [node["left"], node["top"], node["left"] + node["width"], node["top"] + node["height"]],
                    dtype=np.float32,
                )
                gold = place_local(node, page_shape)
                bbox = np.zeros(page_shape, dtype=bool)
                bbox[node["top"] : node["top"] + node["height"], node["left"] : node["left"] + node["width"]] = True
                symbol = prompt_symbol(node, staves, page_shape)
                candidates: list[tuple[str, np.ndarray, float | None]] = [("bbox_mask", bbox, None)]
                for strategy in strategies:
                    point_coords, point_labels, _ = refine_masks_sam2.build_prompt_points(
                        symbol, staves, image_size=(page_shape[1], page_shape[0]), strategy=strategy
                    )
                    masks, scores, _ = predictor.predict(
                        point_coords=point_coords,
                        point_labels=point_labels,
                        box=box,
                        multimask_output=not args.single_mask,
                    )
                    best = int(np.argmax(scores))
                    candidates.append((f"sam2_{strategy}", np.asarray(masks[best], dtype=bool), float(scores[best])))
                for source, candidate, score in candidates:
                    rows.append(
                        {
                            "page": page_id,
                            "symbol_id": node["id"],
                            "class": node["class"],
                            "source": source,
                            "sam2_score": score,
                            **mask_metrics(candidate, gold, staff_mask),
                        }
                    )
            print({"page": page_id, "instances": len(selected), "classes": dict(by_class)})

    summary = {
        "protocol": "MUSCIMA++ source-domain GT boxes; full-page SAM2 encoding; selected mask token by SAM2 score",
        "pages": [path.stem for path in xml_paths],
        "classes": list(classes),
        "per_class_per_page": args.per_class,
        "checkpoint": str(args.checkpoint.resolve()),
        "decoder_state": str(args.decoder_state.resolve()) if args.decoder_state else None,
        "multimask_output": not args.single_mask,
        "mask_threshold": predictor.mask_threshold,
        "writers": sorted({annotation_writer_id(path) for path in xml_paths}),
        "strategies": list(strategies),
        "overall": {source: aggregate(rows, source) for source in ("bbox_mask", *(f"sam2_{s}" for s in strategies))},
        "per_class": {
            class_name: {
                source: aggregate(rows, source, class_name)
                for source in ("bbox_mask", *(f"sam2_{s}" for s in strategies))
            }
            for class_name in classes
        },
        "publication_status": "small_source_domain_diagnostic_not_target_domain_result",
    }
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
