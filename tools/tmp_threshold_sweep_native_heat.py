import os
import json

import cv2
import torch

import evaluate_staff_query_b1_refiner as ev


OriginalReader = ev.RepairedReader


class PatchedReader(OriginalReader):
    def __init__(self, *args, **kwargs):
        checkpoint = kwargs.get("print_checkpoint")
        super().__init__(*args, **kwargs)
        if checkpoint is not None and "staff_context_events_native_heat" in str(checkpoint):
            self.base.threshold = float(os.environ["STAFF_CONTEXT_THRESHOLD"])


ev.RepairedReader = PatchedReader
torch.set_num_threads(2)
torch.set_float32_matmul_precision("high")
cv2.setNumThreads(1)

for value in ("0.25", "0.30", "0.35", "0.40", "0.45", "0.50", "0.55"):
    os.environ["STAFF_CONTEXT_THRESHOLD"] = value
    with torch.inference_mode():
        ev.evaluate(["grandstaff_staff_context_native_heat"])
    report = json.loads((ev.REFINER_DIR / "report.json").read_bytes())
    score = report["datasets"]["GrandStaff-LMX"]["scores"]["grandstaff_staff_context_native_heat"]
    print(json.dumps({"threshold": float(value), "score": score}, ensure_ascii=False), flush=True)
