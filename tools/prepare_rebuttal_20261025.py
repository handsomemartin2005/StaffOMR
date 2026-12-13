from __future__ import annotations

import re
import subprocess
from collections import Counter
from pathlib import Path

from PIL import Image

from rebuttal_common import OUT, QUEUE, ROOT, read_json, record_state, relative, sha256, timestamp, write_csv, write_json


def main() -> None:
    dest = OUT / "G0"
    existing_manifest = dest / "evaluation_manifest.json"
    if existing_manifest.exists():
        old = read_json(existing_manifest)
        for item in old["items"]:
            if sha256(ROOT / item["image"]) != item["image_sha256"]:
                raise RuntimeError(f"Locked image changed: {item['item_id']}")
        print(f"Verified existing locked manifest: {len(old['items'])} inputs", flush=True)
        return
    record_state("G0", "running")
    debussy = read_json(ROOT / "data/ijcv_samples/debussy-omr-transfer24/manifest.json")
    debussy_meta = {x["sample_id"]: x for x in debussy["samples"]}
    olimpic = read_json(ROOT / "outputs/ijcv_repro/unified_transfer_olimpic_test200/manifest.json")
    items = []
    for dataset, folder, ids in [
        ("polish", "polish-scores-test24", [f"test_{i:04d}" for i in range(24)]),
        ("debussy", "debussy-omr-transfer24", [f"test_{i:04d}" for i in range(24)]),
        ("olimpic", "olimpic-test200-flat", olimpic["sample_ids"]),
    ]:
        for sample in ids:
            base = ROOT / "data/ijcv_samples" / folder
            image = base / f"{sample}.png"
            gold = base / f"{sample}.{'ekern.txt' if dataset == 'polish' else 'musicxml'}"
            if not image.exists() or not gold.exists():
                raise FileNotFoundError((image, gold))
            with Image.open(image) as im:
                width, height = im.size
            meta = debussy_meta[sample] if dataset == "debussy" else {}
            source_group = meta.get("document_id", "")
            if dataset == "olimpic":
                source_group = re.sub(r"_p\d+-s\d+$", "", re.sub(r"^olimpic_test_\d+_", "", sample))
            items.append({
                "item_id": f"{dataset}/{sample}", "dataset": dataset, "sample_id": sample,
                "image": relative(image), "image_sha256": sha256(image), "gold": relative(gold),
                "gold_sha256": sha256(gold), "width": width, "height": height,
                "unit_type": "system_crop" if dataset != "polish" else "image_unit_pending_source_metadata",
                "document_id": source_group, "document_id_status": "manifest" if dataset == "debussy" else "id_prefix_pending_verification" if dataset == "olimpic" else "unknown",
                "source_filename": meta.get("source_filename", ""), "folio": meta.get("folio", ""),
                "system_number": meta.get("system_number", ""), "domain_type": "unknown_pending_metadata",
                "selection_rule": debussy["selection"] if dataset == "debussy" else "locked_existing_evaluation_ids; original_selection_pending_trace",
                "common_preprocessing": debussy["common_preprocessing"] if dataset == "debussy" else "exact_existing_png; original_transform_pending_trace",
            })
    assert len(items) == 248 and len({x["item_id"] for x in items}) == 248
    write_json(existing_manifest, {"created_at": timestamp(), "items": items})
    write_csv(dest / "evaluation_manifest.csv", items)
    selected = {}
    for dataset in ("polish", "debussy"):
        ordered = sorted([x for x in items if x["dataset"] == dataset], key=lambda x: (x["width"] * x["height"], x["item_id"]))
        selected[dataset] = [ordered[index]["item_id"] for index in (0, len(ordered) // 2, len(ordered) - 1)]
    write_json(dest / "fixed_probe_ids.json", {"selection_rule": "min, upper median, max input pixel area; tie by item_id; no scores used", "baseline_smoke_and_timing": selected, "sam2_pilot": selected["debussy"][:2]})
    write_json(dest / "submitted_result_anchor.json", {
        "confirmed_by": "user in this conversation on 2026-10-25", "debussy_event_f1_rounded": 8.985,
        "result_file": "outputs/debussy_staff_aware_factorial_ablation/summary.json",
        "result_sha256": sha256(ROOT / "outputs/debussy_staff_aware_factorial_ablation/summary.json"),
        "variant": "AB+C+D", "evaluation_representation": "semantics JSON with declared divisions",
        "polish_event_f1_rounded": 17.083,
        "note": "User confirmed submitted score version, not a unique PDF checksum; exact artifact linkage remains under investigation.",
    })
    try:
        import fitz
        pdfs = []
        for path in sorted((ROOT / "paper/aaai27").glob("*.pdf")):
            with fitz.open(path) as doc:
                text = "\n".join(page.get_text() for page in doc)
                pdfs.append({"path": relative(path), "sha256": sha256(path), "pages": len(doc), "contains_8_985": "8.985" in text, "contains_8_517": "8.517" in text, "contains_17_083": "17.083" in text})
        write_json(dest / "pdf_inventory.json", pdfs)
    except ImportError:
        pass
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    write_json(dest / "code_snapshot.json", {"git_head": commit, "files": {relative(p): sha256(p) for p in sorted((ROOT / "tools").glob("*.py"))}})
    state = read_json(QUEUE)
    state.update(status="running", execution_started=True, started_at=timestamp())
    state["user_confirmed_submitted_debussy_f1"] = 8.985
    for task in state["tasks"]:
        if task["id"] == "G0":
            task["status"] = "running"
            task["completed_gates"] = ["input_manifest_locked", "submitted_score_version_user_confirmed"]
    write_json(QUEUE, state)
    record_state("G0", "input_ready", samples=len(items), counts=dict(Counter(x["dataset"] for x in items)), submitted_score_user_confirmed=8.985)
    print({"inputs": len(items), "probe_ids": selected}, flush=True)


if __name__ == "__main__":
    main()
