"""Shared, manifest-driven helpers for the October 2026 rebuttal runs."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rebuttal_20261025"
QUEUE = ROOT / "paper/aaai27/rebuttal/experiment_queue_20261025.json"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def record_state(job: str, status: str, **fields: Any) -> None:
    # Each job owns its state file; a separate collector updates the shared queue.
    write_json(OUT / job / "state.json", {"job": job, "status": status, "updated_at": timestamp(), **fields})


def manifest() -> list[dict]:
    return read_json(OUT / "G0/evaluation_manifest.json")["items"]
