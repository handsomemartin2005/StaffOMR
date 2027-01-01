"""Recreate the paired image and question-only prompts on the reviewed MSU split."""
import csv
import hashlib
import json
import math
from pathlib import Path

from PIL import Image
import qa

WORK = Path(__file__).resolve().parents[2] / "outputs/divisi_msu_bench"
OUT = WORK / "plan_a"
PANEL = WORK / "main10_locked_manifest.json"
LAYOUT = WORK / "work/regions_for_inference.jsonl"
QUESTIONS = WORK / "work/questions.jsonl"
IMAGE_DIR = WORK / "work/images"
SUPPORT_IDS = (18, 20, 89, 128, 148)
PROMPTS = OUT / "prompts"
ARMS = {"divisi": "dual", "grammar": "grammar"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_json_atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def measure_bounds(region, layout, measure=None):
    anchor_offset = int(region["offset"])
    offset = anchor_offset if measure is None else int(measure) - int(region["start"])
    anchor_left = float(region["x"][anchor_offset])
    anchor_right = float(region["x"][anchor_offset + 1])
    if not 0 <= offset < len(region["x"]) - 1 or anchor_right <= anchor_left:
        raise ValueError(f"Measure offset is outside the rendered system: {offset}")
    # system_x is the crop-space interval for region.offset, not the whole system.
    system_left, system_right = map(float, layout["system_x"])
    if system_right <= system_left:
        raise ValueError("Rendered anchor-measure bounds must have positive width")
    scale = (system_right - system_left) / (anchor_right - anchor_left)
    mapped_left = system_left + (float(region["x"][offset]) - anchor_left) * scale
    mapped_right = system_left + (float(region["x"][offset + 1]) - anchor_left) * scale
    return mapped_left, mapped_right


def lock(path, expected):
    if path.exists():
        if read_json(path) != expected:
            raise ValueError(f"Protocol or input drift: {path}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        write_json_atomic(path, expected)


def question_only_prompts(work):
    questions = qa.read(Path(work) / "work" / "questions.jsonl")
    return [
        {
            "id": row["id"],
            "prompt": (
                "No score events are provided. Answer from the question text alone. "
                "Return a MIDI pitch integer, a reduced duration fraction in quarter-note units, or NA.\n"
                f"Question: {row['question']}"
            ),
        }
        for row in questions
    ]


def check_inputs():
    panel = read_json(PANEL)
    if panel["status"] != "locked" or panel["location_review"]["status"] != "passed":
        raise ValueError("Panel review is incomplete")
    if read_json(WORK / "work/regions.json") != read_json(Path(__file__).with_name("regions.json")):
        raise ValueError("Measure locations differ from the reviewed index")
    main = [q["id"] for q in panel["questions"]]
    with (WORK / "work/audit.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["status"] == "candidate"]
    questions = qa.unique(qa.read(QUESTIONS), "id")
    layouts = qa.unique(qa.read(LAYOUT), "region")
    if (len(panel["page_units"]), len(main), len(questions), len(layouts)) != (10, 11, 104, 99):
        raise ValueError("Unexpected MSU-Bench split size")
    if list(questions.values()) != [{k: r[k] for k in ("id", "region", "question")} for r in rows]:
        raise ValueError("Question text or order has changed")
    for q in panel["questions"]:
        if layouts[q["region"]] != q["region_geometry"] or q["region"] != questions[q["id"]]["region"]:
            raise ValueError(q["id"])
    regions = read_json(WORK / "work/regions.json")
    for key, item in layouts.items():
        bounds = measure_bounds(regions[key], item)
        if any(abs(a - b) > 1e-5 for a, b in zip(bounds, item["system_x"], strict=True)):
            raise ValueError(f"Incorrect anchor interval: {key}")
    return rows, layouts, regions, main


def image_item(uid, key, bounds, prompt, image_dir=IMAGE_DIR):
    source = image_dir / f"{key}_system.png"
    # Keep all staff headers and add an isolated view from the identical raster.
    # Pixel centers are at i+0.5 in the source PDF rendering.
    left, right = (math.ceil(x - 0.5) for x in bounds)
    crop = OUT / "images" / f"{uid}.png"
    with Image.open(source) as system:
        if not 0 <= left < right <= system.width:
            raise ValueError((key, bounds, system.size))
        bar = system.crop((left, 0, right, system.height))
        factor = min(3, max(1, 1800 // max(bar.size)))
        zoom = bar.resize((bar.width * factor, bar.height * factor), Image.Resampling.LANCZOS)
        zoom.save(crop)
    return {
        "id": uid, "region": key, "system_x": list(bounds), "pixels": [left, right],
        "scale": factor, "prompt": prompt,
        "images": [{"path": p.relative_to(WORK).as_posix(), "sha256": sha256(p)} for p in (source, crop)],
    }


IMAGE_DESCRIPTION = (
    "The first image is the complete staff system for clefs, key signatures and context. "
    "The second image isolates the exact measure asked about, including all its staves. "
    "Read the second image using the context of the first. Use only the images. "
)


def prepare_images():
    rows, layouts, regions, main = check_inputs()
    (OUT / "images").mkdir(exist_ok=True, parents=True)
    PROMPTS.mkdir(exist_ok=True, parents=True)
    official = []
    for row in rows:
        key = row["region"]
        prompt = (
            IMAGE_DESCRIPTION +
            "For pitch questions answer with a MIDI integer (middle C = 60). "
            "For durations use a reduced fraction or integer in quarter-note units, ignoring zero durations. "
            "Return only the number, or NA when the requested evidence is absent.\nQuestion: " +
            row["question"]
        )
        official.append(image_item(row["id"], key, layouts[key]["system_x"], prompt))

    qa.write(PROMPTS / "image.jsonl", official)
    qa.write(PROMPTS / "question_only.jsonl", question_only_prompts(WORK))
    (WORK / "main10_ids.txt").write_text("\n".join(main) + "\n", encoding="utf-8")
    lock(OUT / "image_protocol.json", {
        "prompt_files": {p.name: sha256(p) for p in (PROMPTS / "image.jsonl", PROMPTS / "question_only.jsonl")},
        "panel": sha256(PANEL),
    })
    print(f"Prepared {len(rows)} questions from {len(layouts)} measures.")


if __name__ == "__main__":
    prepare_images()
