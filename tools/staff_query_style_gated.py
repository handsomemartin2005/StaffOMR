"""Runtime style-gated integration of the direction-three B1 branch."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from staff_query_data import OUT, ROOT, strips
from staff_query_model import Headers
from train_staff_query_full_b1_selector import event_features, output_map, reader_pair


ROOT_OUT = OUT / "b1_refiner" / "full_b1_selector_v11"
DEFAULT_SELECTOR = ROOT_OUT / "grandstaff_selector_v8_report.npz"
DEFAULT_STYLES = ROOT_OUT / "source_styles.npy"
DEFAULT_GATE = ROOT_OUT / "style_gate.json"
DEFAULT_DIRECTION = OUT / "b1_refiner" / "joint_event_v8" / "best.pt"


class StyleGatedB1Reader:
    """Run complete B1 and direction-three, then gate direction-three edits by style."""

    def __init__(self, selector=DEFAULT_SELECTOR, source_styles=DEFAULT_STYLES,
                 style_gate=DEFAULT_GATE, direction_checkpoint=DEFAULT_DIRECTION,
                 *, style_threshold=.04, selector_cutoff=.5):
        self.full, self.direction3 = reader_pair(Path(direction_checkpoint))
        state = np.load(selector)
        self.mean = state["mean"]
        self.scale = np.maximum(state["scale"], 1e-6)
        self.weights = state["weights"]
        self.bias = float(np.asarray(state["bias"]).reshape(-1)[0])
        self.prototypes = np.load(source_styles)
        self.style_threshold = float(style_threshold)
        self.selector_cutoff = float(selector_cutoff)
        self.headers = Headers()
        self.source_sha256 = hashlib.sha256(Path(selector).read_bytes()).hexdigest()
        self.gate_metadata = style_gate

    @torch.inference_mode()
    def style_distance(self, path):
        sections = strips(path, True, False, with_warp=True)
        if not sections:
            return 1.
        _, style = self.headers.encode([item[0] for item in sections])
        style = style.mean(0)
        style = style / style.norm().clamp_min(1e-8)
        return float((1 - style[None] @ torch.as_tensor(self.prototypes, device=style.device).T).min())

    @torch.inference_mode()
    def predict(self, path):
        full = self.full.predict(path)
        distance = self.style_distance(path)
        if distance > self.style_threshold:
            return full
        direction = self.direction3.predict(path)
        direction_map = output_map(direction)
        merged = []
        for event in full:
            key = (int(event["staff"]), int(event["x"]) // 4, int(event["y"]) // 4)
            alternate = direction_map.get(key)
            if alternate is None or (
                    event["pitch"] == alternate["pitch"] and
                    event["duration"] == alternate["duration"]):
                merged.append(event)
                continue
            features = event_features(event, alternate)
            score = 1 / (1 + np.exp(-(((features - self.mean) / self.scale @ self.weights) + self.bias)))
            merged.append(alternate if score >= self.selector_cutoff else event)
        return merged
