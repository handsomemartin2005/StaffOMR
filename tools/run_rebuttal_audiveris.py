from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from rebuttal_common import OUT, ROOT, manifest, read_json, record_state, relative, sha256, timestamp, write_json


def validate_mxl(path: Path) -> int:
    with zipfile.ZipFile(path) as archive:
        container = ET.fromstring(archive.read("META-INF/container.xml"))
        roots = [e.attrib["full-path"] for e in container.iter() if e.tag.rsplit("}", 1)[-1] == "rootfile"]
        if not roots:
            raise ValueError("MXL lacks rootfile")
        root = ET.fromstring(archive.read(roots[0]))
        return len(root.findall(".//note"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["smoke", "all"], required=True)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--manifest-file", type=Path)
    parser.add_argument("--job", default="B1")
    parser.add_argument("--tessdata", type=Path, help="Explicit OCR language-data directory, recorded with model hashes")
    parser.add_argument("--wait-for-timing", action="store_true", help="Wait for isolated B6 timing to finish before launching Audiveris")
    args = parser.parse_args()
    executable = ROOT / ".local-tools/audiveris/5.10.2/Audiveris/Audiveris.exe"
    settings = {"executable": relative(executable), "executable_sha256": sha256(executable), "options": ["-batch", "-export"], "timeout_seconds": args.timeout}
    environment = os.environ.copy()
    if args.tessdata:
        tessdata = args.tessdata.resolve()
        languages = sorted(tessdata.glob("*.traineddata"))
        if not languages:
            raise RuntimeError(f"No OCR language models found: {tessdata}")
        settings["ocr"] = {"directory": relative(tessdata), "language_models": {p.name: sha256(p) for p in languages}, "selection": "Audiveris default language"}
        environment["TESSDATA_PREFIX"] = str(tessdata)
    dest = OUT / args.job
    protocol_path = dest / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != settings:
        raise RuntimeError("Frozen Audiveris protocol differs; use an explicitly versioned run instead")
    write_json(protocol_path, settings)
    if args.wait_for_timing:
        record_state(args.job, "queued_for_timing")
        while read_json(OUT / "B6/state.json")["status"] != "completed":
            time.sleep(10)
    probe = read_json(OUT / "G0/fixed_probe_ids.json")["baseline_smoke_and_timing"]
    probes = set(probe["polish"] + probe["debussy"])
    selected_manifest = read_json(args.manifest_file)["items"] if args.manifest_file else manifest()
    items = [x for x in selected_manifest if x["dataset"] in ("polish", "debussy")]
    items.sort(key=lambda x: (x["item_id"] not in probes, x["dataset"], x["sample_id"]))
    if args.phase == "smoke":
        items = [x for x in items if x["item_id"] in probes]
    record_state(args.job, "running", phase=args.phase, pid=os.getpid(), total=len(items))
    rows = []
    for item in items:
        target = dest / "raw" / item["dataset"] / item["sample_id"]
        target.mkdir(parents=True, exist_ok=True)
        status_file = target / "status.json"
        if status_file.exists():
            previous = read_json(status_file)
            if previous["input_sha256"] != item["image_sha256"] or previous["protocol"] != settings:
                raise RuntimeError(f"Cache identity differs: {item['item_id']}")
            if previous["status"] in ("success", "empty_output", "timeout", "process_error", "export_missing", "invalid_mxl"):
                rows.append(previous)
                continue
        image = ROOT / item["image"]
        if sha256(image) != item["image_sha256"]:
            raise RuntimeError(f"Input changed: {image}")
        command = [str(executable), "-batch", "-export", "-output", str(target), "--", str(image)]
        row = {"item_id": item["item_id"], "input_sha256": item["image_sha256"], "protocol": settings, "command": command, "started_at": timestamp(), "status": "running"}
        write_json(status_file, row)
        start = time.perf_counter()
        with (target / "console.log").open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            row["pid"] = proc.pid
            write_json(status_file, row)
            try:
                row["returncode"] = proc.wait(timeout=args.timeout)
                row["status"] = "export_missing" if row["returncode"] == 0 else "process_error"
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=log, stderr=subprocess.STDOUT, check=False)
                else:
                    proc.kill()
                proc.wait()
                row["status"] = "timeout"
        row["elapsed_seconds"] = time.perf_counter() - start
        exported = sorted(target.glob("*.mxl"))
        if exported and row["status"] != "timeout":
            try:
                row["exported_notes"] = sum(validate_mxl(path) for path in exported)
                row["outputs"] = [{"path": relative(path), "sha256": sha256(path)} for path in exported]
                row["status"] = "success" if row["exported_notes"] else "empty_output"
            except (ValueError, KeyError, ET.ParseError, zipfile.BadZipFile) as exc:
                row.update(status="invalid_mxl", error=str(exc))
        row["finished_at"] = timestamp()
        write_json(status_file, row)
        rows.append(row)
        with (dest / "events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
        record_state(args.job, "running", phase=args.phase, pid=os.getpid(), completed=len(rows), total=len(items), last_item=item["item_id"])
        print(f"[{len(rows)}/{len(items)}] {item['item_id']}: {row['status']} ({row['elapsed_seconds']:.1f}s)", flush=True)
    write_json(dest / f"{args.phase}_execution_summary.json", {"protocol": settings, "rows": rows})
    record_state(args.job, "smoke_complete" if args.phase == "smoke" else "inference_complete", phase=args.phase, completed=len(rows), total=len(items), scoring="pending")


if __name__ == "__main__":
    main()
