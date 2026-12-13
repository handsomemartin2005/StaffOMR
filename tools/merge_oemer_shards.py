"""Merge manifest-sharded oemer attempts into B1_oemer without changing rows."""
from __future__ import annotations

import json
from pathlib import Path

from rebuttal_common import OUT, write_csv, write_json, record_state


def main():
    shard_root = OUT / "B1_oemer_shards"
    rows = []
    protocols = []
    for index in range(4):
        job = OUT / f"B1_oemer_s{index}"
        if (job / "protocol.json").exists():
            protocols.append(json.loads((job / "protocol.json").read_text(encoding="utf-8")))
        if (job / "per_run.json").exists():
            rows.extend(json.loads((job / "per_run.json").read_text(encoding="utf-8")))
    rows.sort(key=lambda r: r["item_id"])
    out = OUT / "B1_oemer"
    out.mkdir(parents=True, exist_ok=True)
    if protocols:
        write_json(out / "protocol.json", {**protocols[0], "shards": 4, "merge": "tools/merge_oemer_shards.py"})
    write_json(out / "per_run.json", rows)
    write_csv(out / "per_run.csv", rows)
    statuses = {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})}
    write_json(out / "state.json", {"job": "B1_oemer", "status": "completed" if len(rows) == 48 else "running", "completed": len(rows), "total": 48, "statuses": statuses, "shards": 4})
    record_state("B1_oemer", "completed" if len(rows) == 48 else "running", completed=len(rows), total=48, statuses=statuses, shards=4)
    print(json.dumps({"completed": len(rows), "statuses": statuses}, indent=2))


if __name__ == "__main__":
    main()
