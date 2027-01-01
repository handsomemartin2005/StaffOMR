"""Score existing encoder checkpoints at the same OLiMPiC note positions."""
from collections import Counter
from pathlib import Path
import cv2
import torch

import divisi_fixed_candidates as fixed
from acl_cohorts import D, ROOT, OL, load, save, sha
from eval_divisi_same_encoder import panels
from run_component_ablation import ComponentModel
from run_eventnet_dual import SEED, stage
from score_divisi_binding import REF, count
from summarize_eventnet_dual import write


OUT = D / "eventnet_dual" / "visual_asymmetry_budget_attributes"
BASE = D / "eventnet_dual"
COMPONENT_ARMS = (
    "duration_resnet_sr",
    "duration_convnext_sr",
    "pitch_resnet_sr",
    "local_patch_sr",
    "stem_patch_sr",
)
CORE_ARMS = ("grammar", "grammar_modern", "shared", "dual")
HOMOGENEOUS_ARMS = ("cnn_cnn", "modern_modern")
LABELS = {
    "grammar": "Single CNN",
    "grammar_modern": "Single ConvNeXt-lite",
    "shared": "Shared readout",
    "dual": "Divisi",
    "duration_resnet_sr": "Duration ResNet",
    "duration_convnext_sr": "Duration ConvNeXt-lite",
    "pitch_resnet_sr": "Pitch ResNet",
    "local_patch_sr": "Pointwise projection",
    "stem_patch_sr": "Patch-projection stem",
    "cnn_cnn": "Dual CNN",
    "modern_modern": "Dual ConvNeXt-lite",
}


def checkpoint_path(arm, shots):
    if arm in HOMOGENEOUS_ARMS:
        return fixed.hom.folder(arm, shots) / "selected.pt"
    if shots == 50:
        return stage(arm, 50, long=True) / "selected.pt"
    return stage(arm, shots) / "selected.pt"


def configurations():
    configs = []
    for arm in CORE_ARMS:
        for shots in (0, 5, 50):
            configs.append((arm, shots))
    for arm in COMPONENT_ARMS:
        for shots in (0, 5):
            configs.append((arm, shots))
    for arm in HOMOGENEOUS_ARMS:
        for shots in (0, 5):
            configs.append((arm, shots))
    return configs


def build_model(arm):
    if arm in COMPONENT_ARMS:
        torch.manual_seed(SEED)
        return ComponentModel(arm).cuda()
    if arm in fixed.hom.ARMS:
        return fixed.hom.build(arm, SEED)
    if arm in fixed.ref.ARMS:
        return fixed.ref.build(arm, SEED)
    return fixed.regular(arm, SEED)


def score(predictions, references, assignments):
    totals = Counter(matched=0, pitch=0, duration=0, joint=0)
    for sample_id, reference in references.items():
        local = count(reference["items"], predictions[sample_id],
                      dict(assignments[sample_id]), {"repeat": [], "simul": []})
        for key in totals:
            totals[key] += local[key]
    n = totals["matched"]
    return dict(
        matched=n,
        pitch_correct=totals["pitch"],
        duration_correct=totals["duration"],
        joint_correct=totals["joint"],
        pitch_acc=100 * totals["pitch"] / n,
        duration_acc=100 * totals["duration"] / n,
        joint_acc=100 * totals["joint"] / n,
    )


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(parents=True, exist_ok=True)
    data = fixed.rp.Data()
    panel, table, ids, pools = next(panels(data))
    assert panel == "main" and len(table) == 34
    points = fixed.coordinates(panel, ids, pools[5])
    archived_points = load(BASE / "binding" / "main" / "points.json")
    assert {i: [tuple(x) for x in v] for i, v in points.items()} == {
        i: [tuple(x) for x in v] for i, v in archived_points.items()
    }
    references = load(REF / "main.json")
    assignments = load(BASE / "binding" / "main" / "matches.json")
    assert references.keys() == assignments.keys() == set(ids)
    assert sum(map(len, assignments.values())) == 1626

    support = {
        0: pools[0],
        5: pools[5],
        50: sum(data.man["supports"][OL][str(SEED)][:50], []),
    }
    assert len(support[0]) == 480 and len(support[5]) == 14 and len(support[50]) == 184
    assert len({data.rows[i]["work"] for i in support[50]}) == 50

    source_protocol = load(BASE / "binding" / "protocol.json")
    config_rows = []
    for arm, shots in configurations():
        checkpoint = checkpoint_path(arm, shots)
        assert checkpoint.is_file(), (arm, shots, checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["threshold"] == .25, (arm, shots, state["threshold"])
        config_rows.append(dict(
            arm=arm,
            label=LABELS[arm],
            target_pages=shots,
            checkpoint=sha(checkpoint),
            weight_path=checkpoint.relative_to(ROOT).as_posix(),
            weight_metadata=sha(checkpoint.parent / "result.json"),
            steps=int(state["step"]),
        ))

    protocol = dict(
        driver=sha(Path(__file__)),
        candidate_protocol=sha(BASE / "binding" / "protocol.json"),
        reference_audit=sha(REF / "audit.json"),
        manifest=data.man["frozen"],
        detector=source_protocol["centers"],
        pages=10,
        systems=len(ids),
        fixed_matched_positions=1626,
        threshold=.25,
        inference="single-view; all models read the same archived positions",
        retrieval_banks={str(k): len(v) for k, v in support.items()},
        configurations=config_rows,
    )
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        assert load(protocol_path) == protocol
    else:
        save(protocol_path, protocol)
    lock = sha(protocol_path)

    bank_by_shot = {
        shots: fixed.rp.header_memory(data, examples, ids, False)
        for shots, examples in support.items()
    }
    points_hash = sha(BASE / "binding" / "main" / "points.json")
    rows = []
    for arm, shots in configurations():
        item = next(r for r in config_rows if r["arm"] == arm and r["target_pages"] == shots)
        checkpoint = ROOT / item["weight_path"]
        prediction_path = OUT / "predictions" / f"{arm}_{shots}.json"
        marker_path = prediction_path.with_suffix(".result.json")
        metadata = dict(protocol=lock, checkpoint=item["checkpoint"], points=points_hash)
        if not marker_path.exists():
            batches = list(fixed.blocks(data, ids, bank_by_shot[shots], points))
            model = build_model(arm).eval()
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"], strict=True)
            predictions = fixed.decode(model, batches, points)
            assert set(predictions) == set(ids)
            save(prediction_path, predictions)
            save(marker_path, dict(**metadata, predictions=sha(prediction_path)))
            del model, batches
        marker = load(marker_path)
        assert all(marker[key] == value for key, value in metadata.items())
        assert sha(prediction_path) == marker["predictions"]
        predictions = load(prediction_path)
        assert all([tuple(event[:3]) for event in predictions[sample_id]] == points[sample_id]
                   for sample_id in ids)
        values = score(predictions, references, assignments)
        rows.append(dict(
            group=("Budget" if arm in CORE_ARMS else
                   "ResNet / component" if arm in COMPONENT_ARMS else "Homogeneous control"),
            model=LABELS[arm], arm=arm, target_pages=shots,
            updates=item["steps"], matched=values["matched"],
            pitch_correct=values["pitch_correct"],
            duration_correct=values["duration_correct"],
            joint_correct=values["joint_correct"],
            pitch_acc=values["pitch_acc"],
            duration_acc=values["duration_acc"],
            joint_acc=values["joint_acc"],
            checkpoint=item["checkpoint"], predictions=marker["predictions"],
        ))
        print(arm, shots, round(values["pitch_acc"], 3),
              round(values["duration_acc"], 3), round(values["joint_acc"], 3), flush=True)

    write(OUT / "scores.csv", rows)
    save(OUT / "complete.json", dict(protocol=lock,
                                      scores=sha(OUT / "scores.csv"),
                                      predictions={
                                          f'{r["arm"]}_{r["target_pages"]}': r["predictions"]
                                          for r in rows
                                      }))


if __name__ == "__main__":
    main()
