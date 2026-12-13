from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import run_abcd_module_ablation as pipeline
import run_rebuttal_cached_ablation as cached


DEFAULT_GRAPH = {
    "note_stem_distance_scale": 1.35,
    "note_stem_x_scale": 0.95,
    "beam_endpoint_scale": 0.45,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_grid(stage: str) -> list[dict]:
    presets = pipeline.PRESETS
    if stage == "pruning":
        return [
            {"name": f"prune_{name}", "prune": dict(params), "graph": dict(DEFAULT_GRAPH)}
            for name, params in presets.items()
        ]
    if stage == "graph":
        rows = []
        # Fine grid around the two factors that changed event matches in B4.
        for note_dist in (1.10, 1.20, 1.30, 1.35, 1.40, 1.50, 1.60):
            for beam_end in (0.25, 0.30, 0.35, 0.40, 0.45):
                rows.append(
                    {
                        "name": f"graph_nd{note_dist:.2f}_be{beam_end:.2f}".replace(".", "p"),
                        "prune": dict(presets["balanced"]),
                        "graph": {
                            "note_stem_distance_scale": note_dist,
                            "note_stem_x_scale": 0.95,
                            "beam_endpoint_scale": beam_end,
                        },
                    }
                )
        return rows
    if stage == "joint":
        rows = []
        for prune_name in ("recall", "light", "balanced", "aggressive", "visual_strict"):
            for note_dist in (1.20, 1.35, 1.50):
                for beam_end in (0.25, 0.35, 0.45):
                    rows.append(
                        {
                            "name": f"joint_{prune_name}_nd{note_dist:.2f}_be{beam_end:.2f}".replace(".", "p"),
                            "prune": dict(presets[prune_name]),
                            "graph": {
                                "note_stem_distance_scale": note_dist,
                                "note_stem_x_scale": 0.95,
                                "beam_endpoint_scale": beam_end,
                            },
                        }
                    )
        return rows
    raise ValueError(stage)


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate cached Debussy tuning candidates without changing the rebuttal outputs.")
    parser.add_argument("--stage", choices=("pruning", "graph", "joint"), required=True)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--out-root", type=Path, default=Path("outputs/tuning_20261025"))
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    cached.OUT = args.out_root.resolve()
    candidates = candidate_grid(args.stage)
    (args.out_root / "protocol.json").write_text(
        json.dumps(
            {
                "stage": args.stage,
                "dataset": "debussy_original24",
                "selection_metric": "micro_event_f1",
                "inputs": args.limit,
                "fixed_visual_cache": "outputs/rebuttal_20261025/cache/geometry/test_0000..test_0023",
                "residual": "fixed staff-aware positive contact residual and balanced assembly path",
                "candidate_count": len(candidates),
                "source_hashes": {
                    str(path): sha256(path)
                    for path in (
                        Path("tools/run_tuning_grid.py"),
                        Path("tools/run_rebuttal_cached_ablation.py"),
                        Path("tools/extract_symbol_shapes_v2_1.py"),
                        Path("tools/assemble_v2_1_notes.py"),
                        Path("tools/export_v2_1_semantics.py"),
                    )
                },
                "candidates": candidates,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    rows: list[dict] = []
    original_balanced = dict(pipeline.PRESETS["balanced"])
    try:
        for index, candidate in enumerate(candidates, start=1):
            pipeline.PRESETS["balanced"] = dict(candidate["prune"])
            per_item = []
            started = time.perf_counter()
            for item in range(args.limit):
                sample = f"test_{item:04d}"
                row = cached.reconstruct(sample, candidate["name"], candidate["graph"], f"TUNE_{args.stage}")
                per_item.append(row)
            metrics = cached.aggregate_counts(per_item)
            result = {
                "candidate": candidate["name"],
                "stage": args.stage,
                "items": len(per_item),
                **metrics,
                "elapsed_seconds": time.perf_counter() - started,
                "prune": candidate["prune"],
                "graph": candidate["graph"],
            }
            rows.append(result)
            write_rows(args.out_root / f"{args.stage}_candidates.csv", rows)
            (args.out_root / f"{args.stage}_candidates.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"index": index, "total": len(candidates), **result}, ensure_ascii=False), flush=True)
    finally:
        pipeline.PRESETS["balanced"] = original_balanced

    ranked = sorted(rows, key=lambda row: (-float(row["f1"]), -int(row["matches"])))
    (args.out_root / f"{args.stage}_ranking.json").write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best": ranked[0] if ranked else None}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
