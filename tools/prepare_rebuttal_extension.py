from __future__ import annotations

import io
import pickle
from collections import defaultdict

import pyarrow.parquet as pq
from PIL import Image, ImageOps

from rebuttal_common import OUT, ROOT, read_json, relative, sha256, timestamp, write_csv, write_json


def main():
    dest = OUT / "X2"
    locked = dest / "evaluation_manifest.json"
    if locked.exists():
        for item in read_json(locked)["items"]:
            assert sha256(ROOT / item["image"]) == item["image_sha256"]
            assert sha256(ROOT / item["gold"]) == item["gold_sha256"]
        print("Verified existing extension manifest")
        return
    source = dest / "debussy_public_test.parquet"
    rows = pq.read_table(source).to_pylist()
    original = read_json(ROOT / "data/ijcv_samples/debussy-omr-transfer24/manifest.json")
    used = {r["document_id"] for r in original["samples"]}
    by_document = defaultdict(list)
    for row in rows:
        by_document[row["document_id"]].append(row)
    images = dest / "inputs"
    images.mkdir(parents=True, exist_ok=True)
    items, zeus = [], []
    lut = [round(255 * (i / 255) ** 3) for i in range(256)]
    for index, document in enumerate(sorted(set(by_document) - used)):
        pool = sorted(by_document[document], key=lambda r: (r["folio"], r["system_number"], r["filename"]))
        row = pool[len(pool) // 2]
        sample = f"extension_{index:04d}"
        path = images / f"{sample}.png"
        gold = images / f"{sample}.musicxml"
        image = ImageOps.autocontrast(Image.open(io.BytesIO(row["image"]["bytes"])).convert("L"), cutoff=1).point(lut)
        image.save(path)
        gold.write_text(row["musicxml"], encoding="utf-8")
        items.append({"item_id": f"debussy/{sample}", "dataset": "debussy", "sample_id": sample,
                      "image": relative(path), "gold": relative(gold), "image_sha256": sha256(path), "gold_sha256": sha256(gold),
                      "document_id": document, "source_filename": row["filename"], "folio": row["folio"], "system_number": row["system_number"],
                      "width": image.width, "height": image.height, "unit_type": "system_crop", "document_pool_size": len(pool)})
        # Zeus receives no target transcription at inference. This constant is
        # used only to satisfy its dataset reader; ignore its internal SER.
        zeus.append({"image": path.read_bytes(), "lmx": "measure"})
    assert len(items) == 13 and len(used) == 24 and len(by_document) == 37
    write_json(locked, {"created_at": timestamp(), "selection": "one upper-middle system per previously unrepresented document; sort document_id, then folio/system_number/filename; freeze before inference",
                        "source": "HugoSchtr/debussy-omr-system-lvl test", "parquet_sha256": sha256(source), "pool_systems": len(rows), "pool_documents": len(by_document),
                        "original_documents": len(used), "additional_documents": len(items), "combined_document_coverage": "37/37 documents; 37/491 systems",
                        "preprocessing": "grayscale autocontrast cutoff=1%; round(255*(i/255)^3) LUT, pixel-verified against original test_0000", "items": items})
    write_csv(dest / "evaluation_manifest.csv", items)
    with (dest / "zeus_extension.pickle").open("wb") as stream:
        pickle.dump(zeus, stream)
    write_json(dest / "state.json", {"job": "X2", "status": "inputs_frozen", "items": len(items), "updated_at": timestamp()})
    print(f"Frozen {len(items)} new inputs; union covers all {len(by_document)} source documents")


if __name__ == "__main__":
    main()
