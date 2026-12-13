"""Transfer a sparse EventNet expert through the source-trained B1 refiner."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import torch

from evaluate_staff_query_b1 import measure, read_gold, summarize
from evaluate_staff_query_b1_refiner import manuscript_gold
from staff_query_b1 import B1Reader
from staff_query_b1_refiner import B1EventRefiner, refine_staff
from staff_query_data import ROOT, save
from staff_query_repaired import RepairedReader
from staff_ten_per_dataset import MANIFEST, panel


def evaluate(expert_path, refiner_path, output_dir):
    expert_state = torch.load(expert_path, map_location="cpu", weights_only=True)
    refiner_state = torch.load(refiner_path, map_location="cpu", weights_only=True)
    expert_hash = hashlib.sha256(expert_path.read_bytes()).hexdigest()
    refiner_hash = hashlib.sha256(refiner_path.read_bytes()).hexdigest()
    model = B1EventRefiner(**refiner_state["options"]).cuda().eval()
    model.load_state_dict(refiner_state["model"])
    baseline_reader = B1Reader()
    expert_reader = B1Reader(reader=RepairedReader(print_checkpoint=expert_path))
    manuscript = manuscript_gold()
    totals = {}
    pages = []

    with torch.inference_mode():
        for page in panel():
            dataset, name = page["dataset"], page["page"]
            methods = ("B1", "B1+refiner", "Direction3-raw", "Direction3+refiner")
            counts = {method: Counter() for method in methods}
            for index, item in enumerate(page["items"]):
                path = ROOT / item["image"]
                reference = read_gold(item, name, manuscript)
                _, baseline_context, hand = baseline_reader.predict(path, return_context=True)
                direction3_raw, direction3_context, direction3_hand = expert_reader.predict(
                    path, return_context=True)
                if hand != direction3_hand:
                    raise ValueError(f"Domain routing changed on {dataset}/{name}/{index}")
                baseline = json.loads((ROOT / "outputs/staff_query_ten/b1_events/predictions"
                                       / dataset / name / f"{index:02}.json").read_bytes())["B1"]
                refined_baseline = [event for staff in baseline_context
                                    for event in refine_staff(model, staff, hand, refiner_state["threshold"])]
                refined_direction3 = [event for staff in direction3_context
                                       for event in refine_staff(model, staff, hand,
                                                                 refiner_state["threshold"])]
                if reference is None:
                    row = {"B1": {"predicted": len(baseline)},
                           "B1+refiner": {"predicted": len(refined_baseline)},
                           "Direction3-raw": {"predicted": len(direction3_raw)},
                           "Direction3+refiner": {"predicted": len(refined_direction3)}}
                else:
                    for method, events in (("B1", baseline), ("B1+refiner", refined_baseline),
                                           ("Direction3-raw", direction3_raw),
                                           ("Direction3+refiner", refined_direction3)):
                        counts[method].update(measure(reference, events))
                    row = {method: summarize(value) for method, value in counts.items()}
                pages.append(dict(dataset=dataset, page=name, item=index, scores=row))
                total = totals.setdefault(dataset, {method: Counter() for method in counts})
                for method in counts:
                    if reference is not None:
                        total[method].update(counts[method])
            print(dataset, name, flush=True)

    report = {
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "event_expert_sha256": expert_hash,
        "b1_refiner_sha256": refiner_hash,
        "event_expert_options": expert_state.get("options"),
        "event_expert_step": expert_state.get("step"),
        "refiner_options": refiner_state["options"],
        "protocol": "Fixed ten-page-unit panel, original references and B1 event metric",
        "datasets": {dataset: {method: summarize(value) for method, value in methods.items()}
                     for dataset, methods in totals.items()},
        "pages": pages,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    save(output_dir / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--refiner", type=Path,
                        default=Path("outputs/staff_query_ten/b1_refiner/aligned_full/best.pt"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    evaluate(args.expert, args.refiner, args.output_dir)
