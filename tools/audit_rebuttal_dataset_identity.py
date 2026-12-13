from __future__ import annotations

import hashlib
import io
from collections import Counter
from pathlib import Path

import pyarrow.ipc as ipc
from PIL import Image
import yaml
from rebuttal_common import OUT, ROOT, manifest, read_json, relative, sha256, write_csv, write_json


def pixels(source):
    im = Image.open(source).convert("RGB")
    return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def main():
    cache = Path("C:/Users/A/.cache/huggingface/datasets/antoniorv6___polish-scores/default/0.0.0/b3170c8b8f322885b566efe9e264af9328b5603f")
    info = read_json(cache / "dataset_info.json")
    with (cache / "polish-scores-test.arrow").open("rb") as stream:
        records = ipc.open_stream(stream).read_all().to_pylist()
    rows = []
    for index, record in enumerate(records):
        sample = f"test_{index:04d}"
        local = ROOT / "data/ijcv_samples/polish-scores-test24" / sample
        image = record["image"]
        original = io.BytesIO(image["bytes"]) if image.get("bytes") else image["path"]
        rows.append({"item_id": f"polish/{sample}", "split_index": index, "pixel_exact": pixels(original) == pixels(local.with_suffix(".png")), "transcription_exact": record["transcription"].strip() == local.with_suffix(".ekern.txt").read_text(encoding="utf-8").strip()})
    write_csv(OUT / "A1/polish_public_split_identity.csv", rows)
    write_json(OUT / "A1/polish_public_split_identity.json", {"dataset": "antoniorv6/polish-scores", "revision": cache.name, "source": str(cache), "metadata_sha256": sha256(cache / "dataset_info.json"), "split_sizes": info["splits"], "local_count": len(rows), "all_test_images_exact": all(r["pixel_exact"] for r in rows), "all_test_transcriptions_exact": all(r["transcription_exact"] for r in rows), "rows": rows})
    source_root = ROOT / ".local-tools/olimpic-1.0-synthetic"
    official_test = (source_root / "samples.test.txt").read_text().splitlines()
    score_metadata = yaml.safe_load((ROOT / ".local-tools/olimpic-icdar24/app/datasets/splits/data/test_scores.yaml").read_text(encoding="utf-8"))
    domain_rows = []
    staged = {}
    for offset in (0,50,100,150):
        staged_manifest = ROOT / f"data/public_olimpic/test_offset{offset:04d}_count0050/subset_manifest.json"
        for row in read_json(staged_manifest)["samples"]:
            staged[row["sample"]] = (row, staged_manifest)
    for item in manifest():
        if item["dataset"] != "olimpic":
            continue
        index = int(item["sample_id"].split("_")[2])
        source_stem = official_test[index]
        original = source_root / f"{source_stem}.png"
        score_id = source_stem.split("/")[1]
        metadata = score_metadata[int(score_id)]
        staged_row, staged_manifest = staged[item["sample_id"]]
        domain_rows.append({"item_id": item["item_id"], "domain": "synthetic", "score_id": score_id, "score_title": metadata["name"], "source_score_url": metadata["link"], "official_split_index": index, "original_image": relative(original), "pixel_exact": pixels(original) == pixels(ROOT / item["image"]), "image_sha256_exact": sha256(original) == sha256(ROOT / item["image"]), "gold_lmx_exact": (source_root / f"{source_stem}.lmx").read_text(encoding="utf-8").strip() == (ROOT / item["gold"]).with_suffix(".lmx.txt").read_text(encoding="utf-8").strip()})
        domain_rows[-1].update({"staged_manifest": relative(staged_manifest), "staged_source_domain":staged_row["source"], "staged_image_pixel_exact":pixels(ROOT/staged_row["image"])==pixels(ROOT/item["image"]),"staged_image_sha256_exact":sha256(ROOT/staged_row["image"])==sha256(ROOT/item["image"])})
    write_csv(OUT / "A1/olimpic_domain_identity.csv", domain_rows)
    write_json(OUT / "A1/olimpic_domain_identity.json", {"samples": len(domain_rows), "domain_counts": dict(Counter(r["domain"] for r in domain_rows)), "source_score_groups": dict(Counter(r["score_id"] for r in domain_rows)), "all_images_pixel_exact": all(r["pixel_exact"] for r in domain_rows), "all_gold_lmx_exact": all(r["gold_lmx_exact"] for r in domain_rows), "selection": "first 200 entries of the official synthetic test list", "official_test_items": len(official_test), "rows": domain_rows})
    print("Polish", len(rows), "images", sum(r["pixel_exact"] for r in rows), "transcriptions", sum(r["transcription_exact"] for r in rows), flush=True)
    print("OLiMPiC", len(domain_rows), "images", sum(r["pixel_exact"] for r in domain_rows), "LMX", sum(r["gold_lmx_exact"] for r in domain_rows), flush=True)


if __name__ == "__main__":
    main()
