# Divisi

Shared Event Localization and Attribute-Specific Visual Branches for Low-Resource Optical Music Recognition

Paths below are relative to the repository root.

## Results

- Main comparisons (`acl_release/results/divisi/main.csv`) and label budgets (`acl_release/results/divisi/budget.csv`)
- All 34 manuscript tables (`acl_release/results/divisi/tables.md`)
- Module and encoder ablations (`outputs/divisi_smax_ablation/summary.json`)
- Matched inference views (`outputs/divisi_matched_views/pages.csv`)
- Fixed-position scores (`outputs/acl_transfer/eventnet_dual/binding/fixed_scores.csv`) and pairwise scores (`outputs/acl_transfer/eventnet_dual/repeated_pitch_audit/pairs.csv`)

Run the following check from the repository root with Python 3.12. It requires only the standard library.

~~~sh
python acl_release/results/divisi/verify.py
~~~

The check compares the reported tables and budget entries, pools counts over four disjoint OLiMPiC subsets, and recomputes the matched-view scores from ten pages per setting. The 407-page OLiMPiC test set includes the fixed ten pages. GrandStaff-LMX uses one system excerpt per test unit.

## Code

| Task | Files |
|---|---|
| Data selection | Fixed pages (`outputs/ten_per_dataset/manifest.json`), transfer folds (`outputs/acl_transfer/manifest.json`), adaptation sets (`outputs/acl_budget_01a2b129/plan.json`) |
| Model | Visual branches (`tools/eventnet_dual.py`), header retrieval (`tools/divisi_smax.py`) |
| Training | Source training (`tools/run_eventnet_dual.py`), mixed adaptation (`outputs/acl_budget_01a2b129/mixed.py`) |
| Inference | Dual readout (`tools/eventnet_predict_dual.py`), matched views (`tools/eval_divisi_matched_views.py`) |
| Evaluation | Ablations (`tools/eval_divisi_smax_ablations.py`), spatial matching (`tools/score_divisi_binding.py`), external baselines (`tools/run_divisi_external_folds.py`) |

Training and inference require the datasets, model weights and preprocessing caches separately. The original environment used Python 3.12, PyTorch 2.11 and CUDA 12.8. LMX scoring uses the OLiMPiC ICDAR24 toolkit in .local-tools/olimpic-icdar24/ or on PYTHONPATH. External baselines require their respective SMT, TrOMR, Zeus or Ultralytics environments. Preserve the relative paths under outputs/ when preparing local inputs.
