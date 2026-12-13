"""Append one trained variant to a complete fixed-panel report."""
import json
import sys

import cv2
import torch

import evaluate_staff_query_b1_refiner as evaluation
from staff_query_b1_refiner import REFINER_DIR
from staff_query_data import save
from staff_ten_per_dataset import panel


variant = sys.argv[1]
report_path = REFINER_DIR / "report.json"
previous = json.loads(report_path.read_bytes())
saved_predictions = {}

for page in panel():
    for index, _ in enumerate(page["items"]):
        path = REFINER_DIR / "predictions" / page["dataset"] / page["page"] / f"{index:02}.json"
        saved_predictions[path] = json.loads(path.read_bytes())

torch.set_num_threads(2)
torch.set_float32_matmul_precision("high")
cv2.setNumThreads(1)
with torch.inference_mode():
    evaluation.evaluate([variant])
evaluation.compare_external()
current = json.loads(report_path.read_bytes())

for path, old_values in saved_predictions.items():
    new_values = json.loads(path.read_bytes())
    old_values[variant] = new_values[variant]
    save(path, old_values)

for dataset, values in current["datasets"].items():
    previous["datasets"][dataset]["scores"][variant] = values["scores"].get(variant, {})

page_lookup = {(row["dataset"], row["page"]): row for row in previous["pages"]}
for row in current["pages"]:
    target = page_lookup[row["dataset"], row["page"]]
    target["scores"][variant] = row["scores"].get(variant, {})

previous["checkpoints"][variant] = current["checkpoints"][variant]
for dataset, scores in current.get("external_protocol", {}).items():
    if variant in scores:
        previous["external_protocol"].setdefault(dataset, {})[variant] = scores[variant]

save(report_path, previous)
print(json.dumps({
    "variant": variant,
    "datasets": {
        dataset: values["scores"].get(variant, {}).get("joint_f1")
        for dataset, values in previous["datasets"].items()
    },
    "grandstaff_external": previous["external_protocol"]["GrandStaff-LMX"][variant],
}, indent=2))
