"""Measure a same-checkpoint inference-time SEI toggle for 0/5-shot OLiMPiC."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

import cv2
import torch

import eventnet_source_replay as rp
from acl_cohorts import D, OL, load, save, sha
from eventnet_dual import DualEventNet
from score_eventnet_budgets import fresh
import score_eventnet_budgets as scorer
from summarize_eventnet_additions import COUNTS
from summarize_eventnet_dual import TEST, metrics, numbers, total


OUT = D / "eventnet_dual" / "module_ablation" / "sei_toggle_0_5_v2"
SEED = 77142


class AttentionOff(DualEventNet):
    def event_interaction(self, features, indices, batches, **kwargs):
        interaction = self._modules["event_interaction"]
        values = interaction.input(features)
        for norm1, norm2, ffn in zip(interaction.norm1, interaction.norm2, interaction.ffn):
            # Remove only cross-event attention while preserving the
            # per-event transformations expected by the trained readout.
            values = norm1(values)
            values = norm2(values + ffn(values))
        return values


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    data = rp.Data()
    panels = rp.members()
    support0 = data.man["folds"][OL]["train"]["480"]
    support5 = sum(data.man["supports"][OL][str(SEED)][:5], [])
    setups = {
        "0-shot": (D / "eventnet_dual" / "source_rests" / "training" / OL /
                   f"{SEED}_480" / "dual" / "source" / "selected.pt", support0, True),
        "5-shot": (D / "eventnet_dual" / "joint_rests" / "models" / "mixed5" /
                   "dual" / "selected.pt", support5, False),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(driver=sha(Path(__file__)), checkpoint={k: sha(v[0]) for k, v in setups.items()},
                    support={k: len(v[1]) for k, v in setups.items()},
                    arms=["sei_on", "sei_off"], panels=list(TEST), threshold=.25,
                    intervention="identical weights; skip attention updates, preserve LayerNorm and FFN",
                    zero_shot_views="four shifted views; five-shot uses one view")
    save(OUT / "protocol.json", protocol)
    rows, page_rows = [], []
    for condition, (checkpoint, support, shifted) in setups.items():
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        for panel in TEST:
            group = [r for r in panels if r["panel"] == panel]
            ids = [r["id"] for r in group]
            for i in ids:
                data.rows.pop(i, None)
                data.cache.pop(i, None)
            rp.cache(data, group)
            for arm, cls in (("sei_on", DualEventNet), ("sei_off", AttentionOff)):
                torch.manual_seed(SEED)
                model = cls().cuda().eval()
                model.load_state_dict(state["model"])
                memory = rp.header_memory(data, support, ids, False)
                outputs = rp.with_memory(model, data, ids, memory, shifted)
                pred = outputs[1] if shifted else outputs[0]
                tab = {r["id"]: r for r in group}
                for i, row in tab.items():
                    scorer.sc.R[i] = row
                details, problems = fresh(pred, .25, tab)
                by_page = defaultdict(Counter)
                for i, counts in details.items():
                    by_page[tab[i]["page"]].update(counts)
                per_page = {p: numbers(c, COUNTS) for p, c in by_page.items()}
                agg = total(per_page.values(), COUNTS)
                row = dict(condition=condition, panel=panel, arm=arm,
                           pages=len(per_page), systems=len(group), conversion_failures=len(problems),
                           checkpoint=sha(checkpoint), **agg, **metrics(agg))
                rows.append(row)
                page_rows.extend(dict(condition=condition, panel=panel, arm=arm, page=p,
                                      **c, **metrics(c)) for p, c in per_page.items())
                print(condition, panel, arm, round(row["event_f1"], 4),
                      "conversion failures", len(problems), flush=True)
                del model
            for i in ids:
                data.cache.pop(i, None)
    for name, values in (("scores.csv", rows), ("pages.csv", page_rows)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    save(OUT / "complete.json", dict(protocol=sha(OUT / "protocol.json"),
                                     scores=sha(OUT / "scores.csv"),
                                     pages=sha(OUT / "pages.csv"), complete=True))


if __name__ == "__main__":
    main()
