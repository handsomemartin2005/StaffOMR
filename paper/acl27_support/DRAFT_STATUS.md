# ACL ARR draft status

## Current artifact

Source paths below are relative to [paper/acl27/](../acl27/).

- Main manuscript: `main.tex`
- Appendix: `sections/appendix.tex`
- Bibliography: `reference.bib`
- [TeXstudio PDF](../acl27/main.pdf) and [exported copy](../acl27.pdf)
- ACL style files: `sections/style/acl.sty`, `sections/style/acl_natbib.bst`
- Method source and rendered figure: `figure/A_OMR_Full_v10.drawio`, `figure/A_OMR_Full_v10.pdf`
- Figure 2 on page 5 shows paired differences for 100 works in `figure/OLiMPiC_407.pdf`.
- Figure 3 on page 6 shows the 407-page OLiMPiC comparison by work. Figure 4 on page 7 follows one synthetic printed OLiMPiC system through dual readout in `figure/W_workflow.pdf`.
- Section 4.3's architecture ablation now includes Figure 5 on page 8. `figure/Visual_Asymmetry.pdf` compares pitch and duration F1 changes, maps integrated gradients for pitch and duration margins at a shared E-flat 3 event, and summarizes absolute attribution in four symbol regions. Fixed-location masking measures pitch-margin sensitivity on the fixed ten-page panel. Figure 6 on page 9 compares detector responses on three passages in `figure/R_responses.pdf`.
- Tables 2 and 3 on page 6 report pitch-only, duration-only and joint F1, and compare Event-F1 and SER with Zeus.
- Table 12 in Appendix A.6 on page 12 replaces the fixed ten-page plot. See `tables/tab12_fixed_panel.tex` for scores and the win, tie and loss counts over eight works.
- Appendix B starts on page 12. Figures 7 and 8 on page 13 show local errors and net changes in note matches by register and duration. Figures 9 and 10 on page 14 enlarge the beam error and align predictions with the reference.

The current anonymous ACL review PDF has 21 A4 pages, verified from `paper/acl27/main.pdf`. The page-by-page figure and section map above reflects an earlier build and needs refresh. The current draft is over the eight-page main-body limit in `README_ARR2027.md`.

## Included experiment blocks

The draft includes protocol and baselines, low-resource comparison, matched routing ablation, Zeus and SER comparison, rest-label recovery, fixed ten-unit cross-dataset panels, runtime, diagnostic appendix tables, and pitch/duration attribution analysis. No new training or seed sweep was run for the attribution analysis. The 50-page rhythm-correction result is explicitly separated as a system-level analysis and is not attributed to the five-page routing result.

## Gradient and masking checks

- gradient_probe.py recomputes signed input IG at the shared E-flat 3 event from the all-zero ink-free baseline. It checks reference, input, support, model and archived event provenance. The integrated-gradient sums differ from their corresponding output-margin changes by at most 0.0197.
- probe.py replays both predictors and records 5,440 local 7×7 masking responses per model for pitch and duration. Candidate positions remain fixed.
- panel_pitch.py compares independently masked centers and four offset controls at 1,289 shared pitch predictions on the frozen ten OLiMPiC pages. panel_pitch.json records the manifest, checkpoint and prediction hashes.
- The attribution figure passes panel alignment, PDF text (minimum 6.8 pt), and strict collision checks.

## Build and checks

```powershell
cd D:\PyCharmPojects\Staff\paper\acl27
latexmk -pdf -synctex=1 -interaction=nonstopmode -halt-on-error -outdir=../../outputs/acl27_build main.tex
if ($LASTEXITCODE -eq 0) { Copy-Item -LiteralPath ../../outputs/acl27_build/main.pdf -Destination ../acl27.pdf }
```

The underlying result bundle passes `recount.py`, `recount_rests.py`, and `recount_routing.py`. The OLiMPiC 407-page row includes the fixed ten-page panel. It is not an independent second test.

## Visual results and source files

Open [main.tex](../acl27/main.tex) in TeXstudio. A local build writes `main.pdf` next to it. The separate export above writes `../acl27.pdf`. Both builds use the PDFs under `figure/` directly. The float definitions have separate TeX files for the workflow, response, error, gain, beam, event-alignment, and asymmetry figures. The old four-crop figure and fixed-panel plot remain available as unused files.

- [Figure sources and selection notes](visual_review/README_zh.md) document the six selected workflow and response files. Figures 4 and 6 come from `visual_review/01_experiments/`. Figures 7–10 come from `visual_review/02_appendix/`. Figure 5 and its gradient attribution and pitch-mask sensitivity evidence are documented in [visual_asymmetry](visual_asymmetry/README_zh.md). The current source and exported PDF are synchronized.
- [Run record](visual_review/evidence/run.json) and [passage windows](visual_review/evidence/passages.json) identify the input, model outputs and crops. In `visual_review/`, `capture.py` replays inference, `draw.py` draws the figures and `audit.py` checks the archive and geometry. The independent selection proofs have their own pagination.
- Figure 3 follows work 6378373, page 2, system 3. The model predicts 58 notes and 7 rests. Separately, 58 of 64 reference events match. Figure 4(b), Figure 5(b), Figure 7 and Figure 8(c) revisit the same beam in work 6302395.

## Gradient and masking checks

- `gradient_probe.py` recomputes signed input IG at the shared E-flat 3 event from the all-zero ink-free baseline. It checks reference, input, support, model and archived event provenance. The integrated-gradient sums differ from their corresponding output-margin changes by at most 0.0197.
- `probe.py` replays both predictors and records 5,440 local 7×7 masking responses per model for pitch and duration. Candidate positions remain fixed.
- `panel_pitch.py` compares independently masked centers and four offset controls at 1,289 shared pitch predictions on the frozen ten OLiMPiC pages. `panel_pitch.json` records the manifest, checkpoint and prediction hashes.
- The attribution figure passes panel alignment, PDF text (minimum 6.8 pt), and strict collision checks.
- For the appendix figures, [the alternatives directory](../acl27/figure/alternatives/README_zh.md) contains `studies.py` for rendering and `counts.py` for the 407-page breakdown. Figure 6 counts 3,425 additional note matches. With 630 fewer rest matches, the net gain is 2,795 events.

## Reproducing the earlier diagnostic crops and checking Table 2

These optional steps use the full Staff workspace from `paper/acl27`.

1. To refresh `figure/EventNet_responses.npz` only, run `python figure/trace_eventnet.py` with the local CUDA checkpoints and original inference caches. This replays five-page adaptation with joint rest recovery and single-view VSM. Across the 34 systems of the fixed ten pages, the archived predictions and the replay agreed on all 1,972 CNN events and 1,862 dual events. The maximum absolute difference in peak scores was zero for both models.
2. Run `python figure/plot_eventnet.py` with the saved response maps. The script checks the manifest, source images, references, prediction hashes and per-page counts. It uses DejaVu Sans and writes PDF, SVG and PNG copies of `figure/EventNet_cases`. The source paths, MusicXML indices, predictions, heatmap cells and rectangle coordinates are in `figure/EventNet_figures.json`.
3. Table 2 is typeset in `tables/tab02_attributes.tex`. The plotting script also recomputes its metrics from counts in `acl_release/results/eventnet_improvement/routing.csv` for `joint5`, `vsm`, `test`. Compare the four rows with the `models` records in the JSON after rounding to two decimals.

The four hand-selected crops show a dotted chord, beamed notes and a rest, a false positive on a beam, and a remaining duration error. Every retained detection on the selected staff in each window is shown. EventNet predicts centers and scores. Each rectangle encloses the four-connected heatmap region at or above 0.25 containing a retained peak, mapped back to input pixels. Its size represents the detector response. The model does not regress symbol dimensions. Orange marks an extra detection or a pitch or duration error.

## Evidence boundaries retained in the draft

- Event-F1 is the main low-resource metric. SER remains better for Zeus.
- Cross-dataset gains are mixed. Debussy and Polish Scores favor the original CNN, and GrandStaff-LMX is nearly tied.
- Rest positions recovered from training images are estimated labels.
- Each reported configuration uses one selected checkpoint under the stated source-validation rule.
