"""Export measure-localized events from the frozen zero-shot OMR models."""
import argparse
import hashlib
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from acl_cohorts import sha  # noqa: E402
from divisi_smax import header_memory  # noqa: E402
from eventnet_predict_dual import run_net, setup, support_ids  # noqa: E402
from run_eventnet_dual import DEST, SEED, build, stage  # noqa: E402
from staff_query_data import strips  # noqa: E402


SEMITONES = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
PITCH_PATTERN = re.compile(r"^([A-G])([+-]?\d+)@(-?\d+)$")


def midi_pitch(value):
    if value == "R":
        return "R"
    match = PITCH_PATTERN.fullmatch(value)
    if not match:
        raise ValueError(f"Unexpected decoded pitch: {value}")
    letter, alteration, octave = match.groups()
    return 12 * (int(octave) + 1) + SEMITONES[letter] + int(alteration)


def registered_checkpoint(arm):
    checkpoint = stage(arm, 0) / "selected.pt"
    record = json.loads(checkpoint.with_name("result.json").read_bytes())
    if (sha(checkpoint) != record["checkpoint"] or record["seed"] != SEED
            or record["arm"] != arm or record["selected"] != 1200 or record["threshold"] != .25):
        raise ValueError(f"Unexpected frozen checkpoint for {arm}: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["threshold"] != 0.25:
        raise ValueError(f"Unexpected checkpoint threshold for {arm}")
    model = build(arm, SEED)
    model.load_state_dict(state["model"], strict=True)
    return model.cuda().eval(), checkpoint


def load_layout(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def add_regions(data, layout, image_dir):
    inputs = []
    geometries = {}
    for item in layout:
        region = item["region"]
        image_path = image_dir / f"{region}_system.png"
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE) is None:
            raise ValueError(f"Unreadable image: {image_path}")
        staff_crops = strips(image_path, True, False, True)
        if len(staff_crops) != int(item["staves"]):
            raise ValueError(
                f"Detected {len(staff_crops)} staff strips for {region}, "
                f"expected {item['staves']}"
            )
        geometries[region] = [geometry for _, geometry in staff_crops]
        inputs.extend((region, staff_index, image) for staff_index, (image, _) in enumerate(staff_crops))

    for start in range(0, len(inputs), 32):
        batch = inputs[start:start + 32]
        vectors = data.enc([image for _, _, image in batch]).clone()
        for (region, staff_index, image), vector in zip(batch, vectors, strict=True):
            data.cache.setdefault(region, []).append(
                ((region, staff_index, image, np.empty((0, 10), dtype=np.float32)), vector)
            )
    return geometries


def event_records(layout, geometries, predictions):
    records = []
    for item in layout:
        region = item["region"]
        events = []
        for confidence, pitch, duration, staff_index, x, y, attributes in predictions[region]:
            left, _, scale, _ = geometries[region][staff_index]
            x_in_system = float(left + x / scale)
            events.append({
                "staff": int(staff_index) + 1,
                "x": round(x_in_system, 4),
                "y": round(float(y), 4),
                "pitch": midi_pitch(pitch),
                "duration": str(Fraction(duration)),
                "confidence": round(float(confidence), 6),
                "notation_pitch": pitch,
                "attributes": [int(value) for value in attributes],
            })
        records.append({"region": region, "events": events})
    return records


def save_outputs(output_dir, records, protocol):
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "events").mkdir()
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "events.jsonl").open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    for record in records:
        path = output_dir / "events" / f"{record['region']}.json"
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "outputs/divisi_msu_bench/work")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/divisi_msu_bench/inference")
    parser.add_argument("--arm", choices=("dual", "grammar"), default="dual")
    parser.add_argument("--views", type=int, choices=(1, 4), default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to replace inference output: {args.out}")

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    data = setup()
    layout_path = args.work / "regions_for_inference.jsonl"
    layout = load_layout(layout_path)
    geometries = add_regions(data, layout, args.work / "images")
    targets = [item["region"] for item in layout]
    memory = header_memory(data, support_ids(data, 0), targets, False)
    model, checkpoint = registered_checkpoint(args.arm)
    predictions = run_net(model, data, targets, memory, args.views == 4)
    records = event_records(layout, geometries, predictions)
    protocol = {
        "dataset_revision": "46a26a8628ecfa8e8d5693992cee205cbf48da48",
        "arm": args.arm,
        "shots": 0,
        "views": args.views,
        "threshold": 0.25,
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": sha(checkpoint),
        "source_support": "registered OLiMPiC 480-system support set",
        "regions": len(layout),
        "layout_sha256": hashlib.sha256(layout_path.read_bytes()).hexdigest(),
        "locked_main10_manifest_sha256": hashlib.sha256(
            (ROOT / "outputs/divisi_msu_bench/main10_locked_manifest.json").read_bytes()
        ).hexdigest(),
        "coordinate_mapping": "staff-strip x mapped through the exact staff_query_data.strips geometry to system-image pixels",
        "duration_unit": "quarter-note units",
    }
    save_outputs(args.out, records, protocol)
    print(f"Exported {sum(len(record['events']) for record in records)} events across {len(records)} regions")
    print(f"Checkpoint SHA-256: {protocol['checkpoint_sha256']}")
    print(f"Results: {args.out}")


if __name__ == "__main__":
    main()
