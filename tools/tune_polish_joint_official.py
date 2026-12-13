from __future__ import annotations

import csv
import gc
import json
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import run_abcd_module_ablation as pipeline
from rebuttal_metrics import kern_to_xml, musicxml_element_events
from tools.paper_evidence_metrics import Event, aggregate_counts, multiset_counts
from tune_polish_cached import build_graph_pages, load_pages


ROOT = Path(__file__).resolve().parents[1]
GT_ROOT = ROOT / "data/ijcv_samples/polish-scores-test24"
OUT = ROOT / "outputs/tuning_20261025/polish_official_scan/joint_cap4_scan"

PRUNE = {
    "column_cap": 4,
    "column_xtol": 22,
    "no_stem_min_conf": 0.70,
    "open_no_stem_min_conf": 0.32,
    "isolated_unknown_min_conf": 0.35,
    "neighbor_xtol": 22,
}


def strip_namespaces(root: ET.Element) -> ET.Element:
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    return root


def semantics_events(value: dict) -> list[Event]:
    divisions = max(1, int(value.get("divisions") or 1))
    events = []
    for part in value.get("parts", []):
        for measure in part.get("measures", []):
            for event in measure.get("events", []):
                if event.get("type") not in {"note", "rest"}:
                    continue
                pitch = event.get("pitch")
                token = "R" if pitch is None else f"{pitch.get('step', 'C')}{int(pitch.get('alter') or 0)}@{int(pitch.get('octave') or 4)}"
                events.append(Event(token, Fraction(int(event.get("duration_units") or 0), divisions)))
    return events


def evaluate(candidate: dict, graph_pages, gold_by_sample: dict[str, list[Event]]) -> dict:
    rows = []
    for page, source_shapes, source_notes in graph_pages:
        notes, _ = pipeline.prune_notes(source_notes, candidate["prune"])
        shapes, _ = pipeline.prune_shapes(source_shapes, notes)
        semantics = pipeline.build_semantics(notes, shapes)
        counts = multiset_counts(gold_by_sample[page.sample], semantics_events(semantics))
        rows.append({"sample": page.sample, **counts})
    return {"candidate": candidate["name"], "samples": len(rows), **aggregate_counts(rows), "prune": candidate["prune"], "graph": candidate["graph"], "per_item": rows}


def main() -> None:
    pages = load_pages()
    gold_by_sample = {
        page.sample: musicxml_element_events(strip_namespaces(kern_to_xml((GT_ROOT / f"{page.sample}.ekern.txt").read_text(encoding="utf-8"))))
        for page in pages
    }
    candidates = []
    for distance in (1.10, 1.20, 1.30, 1.35, 1.40, 1.50, 1.60):
        for endpoint in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
            graph = {"note_stem_distance_scale": distance, "note_stem_x_scale": 0.95, "beam_endpoint_scale": endpoint}
            candidates.append({"name": f"cap4_xtol22_nd{distance:.2f}_be{endpoint:.2f}".replace(".", "p"), "prune": dict(PRUNE), "graph": graph})
    groups = defaultdict(list)
    for candidate in candidates:
        groups[json.dumps(candidate["graph"], sort_keys=True)].append(candidate)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "protocol.json").write_text(json.dumps({"dataset": "Polish test24", "samples": len(pages), "selection_metric": "official MusicXML event F1 maximized", "candidate_count": len(candidates), "fixed_prune": PRUNE, "status": "post_hoc_joint_target_scan"}, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    index = 0
    for group in groups.values():
        graph_pages = build_graph_pages(group[0], pages)
        for candidate in group:
            index += 1
            started = time.perf_counter()
            result = evaluate(candidate, graph_pages, gold_by_sample)
            result["elapsed_seconds"] = time.perf_counter() - started
            rows.append(result)
            (OUT / "candidates.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"index": index, "total": len(candidates), "candidate": result["candidate"], "f1": result["f1"], "matches": result["matches"], "predicted_events": result["predicted_events"], "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False), flush=True)
        del graph_pages
        gc.collect()
    ranked = sorted(rows, key=lambda row: (-float(row["f1"]), -int(row["matches"])))
    (OUT / "ranking.json").write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "ranking.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["candidate", "f1", "matches", "predicted_events", "gold_events", "precision", "recall", "elapsed_seconds"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in ranked: writer.writerow({field: row.get(field) for field in fields})
    print(json.dumps({"best": ranked[0], "top10": ranked[:10]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
