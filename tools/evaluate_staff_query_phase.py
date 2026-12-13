"""Compare Staff Query checkpoints on the frozen OLiMPiC page panel."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from rebuttal_metrics import musicxml_element_events, xml_root
from staff_query_data import CORPUS, OUT, ROOT, split, save
from staff_query_model import EventNet, Headers, predict_strip, records


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_checkpoint(path, phase_film):
    checkpoint = torch.load(path, map_location="cuda", weights_only=True)
    model = EventNet(phase_film=phase_film).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    return model, float(checkpoint["threshold"])


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    manifest_path = ROOT / "outputs/ten_per_dataset/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pages = [page for page in manifest["pages"] if page["dataset"] == "OLiMPiC"]
    assert len(pages) == 10

    development = split()
    excluded_groups = {item.split("/")[1] for key in ("train", "validation")
                       for item in development[key]}
    samples_by_page = {}
    samples = []
    for page in pages:
        page_samples = []
        for item in page["items"]:
            image = ROOT / item["image"]
            reference = ROOT / item["reference"]
            assert sha256(image) == item["image_sha256"]
            assert sha256(reference) == item["reference_sha256"]
            relative = Path(item["image"]).relative_to(".local-tools/olimpic-1.0-synthetic")
            sample = relative.with_suffix("").as_posix()
            assert sample.split("/")[1] not in excluded_groups
            page_samples.append(sample)
            samples.append(sample)
        samples_by_page[page["page"]] = page_samples

    entries = records(samples)
    header_model = Headers()
    embeddings = torch.cat([
        header_model([entry[2] for entry in entries[start:start + 32]])
        for start in range(0, len(entries), 32)
    ])
    del header_model

    checkpoints = {
        "baseline": load_checkpoint(OUT / "best.pt", phase_film=False),
        "phase_film": load_checkpoint(OUT / "phase_film/best.pt", phase_film=True),
    }
    metric_names = ("joint", "pitch", "duration")
    predictions = {name: {sample: {metric: Counter() for metric in metric_names}
                          for sample in samples} for name in checkpoints}
    gold = {}
    for sample in samples:
        events = musicxml_element_events(xml_root(CORPUS / (sample + ".musicxml")),
                                         implicit_rest=False)
        gold[sample] = {
            "joint": Counter((event.pitch, event.duration) for event in events),
            "pitch": Counter(event.pitch for event in events),
            "duration": Counter(event.duration for event in events),
        }

    for name, (model, threshold) in checkpoints.items():
        for index, (sample, _, image, _) in enumerate(entries):
            for confidence, pitch, duration, *_ in predict_strip(
                    model, image, embeddings[index:index + 1]):
                if confidence < threshold:
                    continue
                predictions[name][sample]["joint"][(pitch, duration)] += 1
                predictions[name][sample]["pitch"][pitch] += 1
                predictions[name][sample]["duration"][duration] += 1

    report = {
        "protocol": "outputs/ten_per_dataset/manifest.json, OLiMPiC, 10 source-page units",
        "manifest_sha256": sha256(manifest_path),
        "checkpoints": {},
        "pages": [],
    }
    for name, (_, threshold) in checkpoints.items():
        checkpoint_path = OUT / ("best.pt" if name == "baseline" else "phase_film/best.pt")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        report["checkpoints"][name] = {
            "sha256": sha256(checkpoint_path),
            "threshold_from_validation": threshold,
            "dev_event_f1": float(checkpoint["dev_f1"]),
            "selected_step": int(checkpoint["step"]),
            "parameters": sum(parameter.numel()
                               for parameter in checkpoints[name][0].parameters()),
        }

    totals = {name: {metric: Counter() for metric in metric_names} for name in checkpoints}
    for page in pages:
        page_result = {"page": page["page"], "unit": page["unit"],
                       "lineages": len(page["items"]), "models": {}}
        for name in checkpoints:
            page_result["models"][name] = {}
            for metric in metric_names:
                page_gold = sum((gold[sample][metric]
                                 for sample in samples_by_page[page["page"]]), Counter())
                page_pred = sum((predictions[name][sample][metric]
                                 for sample in samples_by_page[page["page"]]), Counter())
                matches = sum((page_gold & page_pred).values())
                values = Counter(gold=page_gold.total(), predicted=page_pred.total(), matches=matches)
                totals[name][metric].update(values)
                page_result["models"][name][metric] = {
                    **values,
                    "f1": 200 * matches / max(1, values["gold"] + values["predicted"]),
                }
        report["pages"].append(page_result)

    report["summary"] = {}
    for name, metrics in totals.items():
        report["summary"][name] = {}
        for metric, values in metrics.items():
            report["summary"][name][metric] = {
                **values,
                "f1": 200 * values["matches"] / max(1, values["gold"] + values["predicted"]),
            }

    page_deltas = np.asarray([
        page["models"]["phase_film"]["joint"]["f1"]
        - page["models"]["baseline"]["joint"]["f1"]
        for page in report["pages"]
    ])
    bootstrap_rng = np.random.default_rng(20261209)
    bootstrap_means = np.mean(
        bootstrap_rng.choice(page_deltas, size=(100000, len(page_deltas)), replace=True), axis=1
    )
    report["page_level_paired_change"] = {
        "n_pages": len(page_deltas),
        "wins": int((page_deltas > 0).sum()),
        "mean_joint_f1_delta": float(page_deltas.mean()),
        "median_joint_f1_delta": float(np.median(page_deltas)),
        "bootstrap_95_percentile_interval": [float(value)
                                              for value in np.quantile(bootstrap_means, [0.025, 0.975])],
        "bootstrap_seed": 20261209,
    }

    destination = OUT / "phase_film/fixed_olimpic_10_report.json"
    save(destination, report)
    for name, metrics in report["summary"].items():
        print(name, {metric: round(values["f1"], 2)
                     for metric, values in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()
