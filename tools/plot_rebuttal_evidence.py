"""Figures generated exclusively from the recorded rebuttal results."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rebuttal_common import OUT, ROOT, read_json


def modular_comparison(dest):
    if not (OUT / "X2/summary.json").exists():
        return
    scopes = ("original24", "extension13", "combined37")
    values = {(r["scope"], r["method"]): r for r in read_json(OUT / "X2/summary.json")}
    full = {r["scope"]: r for r in read_json(OUT / "X2/bootstrap.json")}
    exported = {r["scope"]: r for r in read_json(OUT / "B1_ocr/export_conditioned_comparison.json")["results"]}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2), layout="constrained", gridspec_kw={"width_ratios": [1.0, 1.15]})
    for offset, method, name, color in ((-.17, "rigor", "RIGOR-OMR", "#1967A6"), (.17, "audiveris", "Audiveris", "#639562")):
        scores = [values[(scope, method)]["f1"] for scope in scopes]
        bars = axes[0].bar(np.arange(3) + offset, scores, width=.32, color=color, label=name)
        axes[0].bar_label(bars, labels=[f"{v:.3f}" for v in scores], padding=3, fontsize=9)
    maximum = max(r["f1"] for r in values.values())
    axes[0].set(xticks=np.arange(3), xticklabels=["Original 24", "Additional 13", "Combined 37"], ylabel="Event-F1 (%)", ylim=(0, maximum * 1.35), title="(a) Same-input modular comparison")
    axes[0].legend(frameon=False, ncol=2, loc="upper center", fontsize=9)
    axes[0].grid(axis="y", color="#DDDDDD", linewidth=.6)
    axes[0].set_axisbelow(True)
    labels = []
    for index, scope in enumerate(scopes):
        name = ("Original", "Additional", "Combined")[index]
        for branch, row, color in ((0, full[scope], "#1967A6"), (1, exported[scope], "#C07A30")):
            y = index * 2 + branch
            low, high, point = row["delta_ci95_low"], row["delta_ci95_high"], row["delta"]
            axes[1].hlines(y, low, high, color=color, linewidth=2)
            axes[1].plot(point, y, marker="o", color=color, markersize=5)
            n = values[(scope, "rigor")]["items"] if branch == 0 else row["inputs"]
            labels.append(f"{name}: {'all' if branch == 0 else 'both exported'} {n}")
    axes[1].axvline(0, color="#888888", linestyle="--", linewidth=.8)
    axes[1].set(yticks=np.arange(6), yticklabels=labels, xlabel="RIGOR-OMR − Audiveris (F1 points)", title="(b) Paired differences and 95% intervals")
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", color="#DDDDDD", linewidth=.6)
    axes[1].set_axisbelow(True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(dest / f"debussy_modular_comparison.{suffix}", dpi=180)
    plt.close(fig)
    (dest / "modular_comparison_caption.md").write_text("RIGOR-OMR and Audiveris 5.10.2 with its default English OCR dependency, evaluated on identical Debussy system crops and a shared event projection. (a) Original24, additional13 and combined37 count-level micro-F1; every input and failure is retained. Additional inputs were frozen before inference, one from every previously unrepresented source document. (b) Paired document bootstrap, 10,000 resamples, seed20261025. Blue rows use full manifests; orange rows are explicitly post-hoc diagnostics restricted to the same inputs with parseable outputs from both methods (empty parseable exports remain included). These diagnostics do not replace the full-manifest comparison. Combined37 covers37/37 public source documents through37/491 systems, not the entire test pool. Sources: X2/summary.json, X2/bootstrap.json, B1_ocr/export_conditioned_comparison.json.\n", encoding="utf-8")


def main():
    dest = OUT / "Z0/figures"
    dest.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    attributes = read_json(OUT / "Z0/debussy_attribute_recovery.json")
    threshold = read_json(OUT / "B4/summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), layout="constrained")
    colors = {"rigor": "#1967A6", "smt": "#929292", "zeus": "#E09D36", "audiveris": "#639562"}
    names = {"rigor": "RIGOR-OMR", "smt": "SMT", "zeus": "Zeus", "audiveris": "Audiveris"}
    for j, method in enumerate(colors):
        scores = [next(r["f1"] for r in attributes if r["method"] == method and r["projection"] == projection) for projection in ("joint", "pitch", "duration")]
        positions = np.arange(3) + (j - 1.5) * .16
        axes[0].scatter(positions, scores, label=names[method], color=colors[method], marker="D" if method == "rigor" else "o", s=37, zorder=3)
        if method == "rigor":
            for x, y in zip(positions, scores):
                axes[0].annotate(f"{y:.3f}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=colors[method])
    axes[0].set(xticks=np.arange(3), xticklabels=["Joint event", "Pitch only", "Duration only"], ylabel="F1 (%)", title="(a) Debussy24: event and attribute recovery", ylim=(0, 50))
    axes[0].legend(frameon=False, loc="upper left", ncol=2, fontsize=8)
    base = next(r["f1"] for r in threshold if r["variant"] == "full")
    for key, label, color in (("note_stem_distance_scale", "Note–stem distance", "#1967A6"), ("note_stem_x_scale", "Note–stem horizontal", "#E09D36"), ("beam_endpoint_scale", "Beam endpoint", "#639562")):
        factors = [.8, .9, 1., 1.1, 1.2]
        scores = [base if factor == 1. else next(r["f1"] for r in threshold if r["variant"] == f"{key}_{factor:.1f}") for factor in factors]
        axes[1].plot(factors, scores, marker="o", markersize=4, linewidth=1.5, label=label, color=color)
    axes[1].axvline(1., color="#AAAAAA", linestyle="--", linewidth=.8)
    axes[1].set(xticks=[.8, .9, 1., 1.1, 1.2], xlabel="Multiplier of the original default", ylabel="Event-F1 (%)", title="(b) One-threshold-at-a-time sensitivity", ylim=(8.65, 9.4))
    axes[1].legend(frameon=False, loc="upper center", fontsize=8)
    for ax in axes:
        ax.grid(axis="y", color="#DDDDDD", linewidth=.6)
        ax.set_axisbelow(True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(dest / f"debussy_attributes_and_thresholds.{suffix}", dpi=180)
    plt.close(fig)
    (dest / "caption.md").write_text("Debussy24 results from the user-confirmed 8.985 configuration. (a) Marginal pitch/duration projections use exactly the same predictions as joint Event-F1; all four methods and all 24 inputs are retained. Marginal projections do not measure correct pitch-duration binding. (b) Three relation thresholds are perturbed independently by ±10% and ±20%; the original default is retained for the main result. Lines join observed settings; no target-selected optimum replaces the default. Sources: Z0/debussy_attribute_recovery.json and B4/summary.json.\n", encoding="utf-8")
    modular_comparison(dest)


if __name__ == "__main__":
    main()
