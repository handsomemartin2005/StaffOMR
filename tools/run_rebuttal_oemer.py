"""Run oemer on the frozen Polish24/Debussy24 manifest with auditable failures.

oemer 0.1.8 selects CUDAExecutionProvider when onnxruntime-gpu is installed.  The
current environment does not ship the matching CUDA DLLs, so this runner forces
the package's own ONNX models to CPU and records that choice in the protocol.
The image path, output path, version, hashes, timeout and native logs are kept per
input; no image is resized or otherwise changed before oemer receives it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from rebuttal_common import OUT, ROOT, manifest, read_json, record_state, relative, sha256, write_csv, write_json


WRAPPER = r'''
import sys
import onnxruntime as rt

_Session = rt.InferenceSession
def _cpu_session(path, sess_options=None, providers=None, provider_options=None, **kwargs):
    # oemer 0.1.8 requests CUDA first when onnxruntime-gpu is installed.  Its
    # CPU provider is the declared fallback used for this reproducible run.
    return _Session(path, sess_options=sess_options, providers=["CPUExecutionProvider"], **kwargs)
rt.InferenceSession = _cpu_session

import oemer.ete as ete
from oemer import inference as infer_module

_inference = infer_module.inference
def _batched(*args, **kwargs):
    kwargs.setdefault("batch_size", 64)
    return _inference(*args, **kwargs)
ete.inference = _batched

sys.argv[0] = "oemer"
ete.main()
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--manifest-file", type=Path, default=OUT / "G0/evaluation_manifest.json")
    parser.add_argument("--job", default="B1_oemer")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    dest = OUT / args.job
    dest.mkdir(parents=True, exist_ok=True)
    exe = ROOT / ".local-tools/oemer-venv/Scripts/python.exe"
    package_dir = ROOT / ".local-tools/oemer-venv/Lib/site-packages/oemer"
    model_files = sorted((package_dir / "checkpoints").rglob("*.onnx"))
    protocol = {
        "tool": "oemer",
        "version": subprocess.check_output([str(exe), "-c", "import importlib.metadata as m; print(m.version('oemer'))"], text=True).strip(),
        "python": str(exe.relative_to(ROOT)),
        "python_version": subprocess.check_output([str(exe), "-c", "import sys; print(sys.version)"], text=True).strip(),
        "onnxruntime": subprocess.check_output([str(exe), "-c", "import onnxruntime as r; print(r.__version__)"], text=True).strip(),
        "execution_provider": "CPUExecutionProvider (forced; CUDA provider unavailable in this environment)",
        "batch_size": 64,
        "options": ["--without-deskew"],
        "timeout_seconds": args.timeout,
        "failure_rules": {"timeout": "process killed after timeout", "process_error": "nonzero return code", "output_missing": "returncode zero but no MusicXML", "empty_output": "MusicXML parses but has zero notes", "invalid_musicxml": "output cannot be parsed"},
        "input_policy": "frozen G0 manifest image path passed directly to oemer; no preprocessing or resizing by runner",
        "wrapper_sha256": sha256(Path(__file__)),
        "model_hashes": {relative(p): sha256(p) for p in model_files if p.exists()},
    }
    protocol_path = dest / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise RuntimeError("Frozen oemer protocol differs; use a new --job")
    write_json(protocol_path, protocol)
    selected = read_json(args.manifest_file)["items"]
    selected = [item for item in selected if item["dataset"] in {"polish", "debussy"}]
    if args.limit is not None:
        selected = selected[: args.limit]
    rows = []
    record_state(args.job, "running", total=len(selected), timeout=args.timeout)
    for index, item in enumerate(selected, 1):
        target = dest / "raw" / item["dataset"] / item["sample_id"]
        target.mkdir(parents=True, exist_ok=True)
        status_path = target / "status.json"
        image = ROOT / item["image"]
        row = {"item_id": item["item_id"], "dataset": item["dataset"], "sample_id": item["sample_id"], "input": relative(image), "input_sha256": item["image_sha256"], "protocol": protocol, "status": "running", "started_at": time.time()}
        write_json(status_path, row)
        stdout_path, stderr_path = target / "stdout.log", target / "stderr.log"
        command = [str(exe), "-c", WRAPPER, str(image), "-o", str(target), "--without-deskew"]
        started = time.perf_counter()
        try:
            with stdout_path.open("w", encoding="utf-8", errors="replace") as stdout, stderr_path.open("w", encoding="utf-8", errors="replace") as stderr:
                proc = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, env={**os.environ, "PYTHONUNBUFFERED": "1"}, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                row["pid"] = proc.pid
                write_json(status_path, row)
                try:
                    row["returncode"] = proc.wait(timeout=args.timeout)
                    row["status"] = "process_error" if row["returncode"] else "output_missing"
                except subprocess.TimeoutExpired:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=stderr, stderr=stderr, check=False)
                    else:
                        proc.kill()
                    proc.wait()
                    row["status"] = "timeout"
        except Exception as exc:
            row["status"] = "runner_error"
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["elapsed_seconds"] = time.perf_counter() - started
        outputs = sorted(target.glob("*.musicxml")) + sorted(target.glob("*.mxl"))
        if outputs and row["status"] not in {"timeout", "runner_error"}:
            output = outputs[0]
            row["output"] = relative(output)
            row["output_sha256"] = sha256(output)
            try:
                from xml.etree import ElementTree as ET
                root = ET.parse(output).getroot()
                notes = root.findall(".//note")
                row["output_notes"] = len(notes)
                row["status"] = "empty_output" if not notes else "success"
            except Exception as exc:
                row["status"] = "invalid_musicxml"
                row["error"] = f"{type(exc).__name__}: {exc}"
        row["stdout_log"] = relative(stdout_path)
        row["stderr_log"] = relative(stderr_path)
        row["finished_at"] = time.time()
        write_json(status_path, row)
        rows.append(row)
        write_json(dest / "per_run.json", rows)
        write_csv(dest / "per_run.csv", rows)
        record_state(args.job, "running", completed=index, total=len(selected), last_item=item["item_id"], last_status=row["status"])
        print(f"[{index}/{len(selected)}] {item['item_id']}: {row['status']} ({row['elapsed_seconds']:.1f}s)", flush=True)
    record_state(args.job, "completed", items=len(rows), statuses={s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})})


if __name__ == "__main__":
    main()
