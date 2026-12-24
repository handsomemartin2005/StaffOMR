# EventNet on OLiMPiC synthetic scores

[Fixed ten pages, PDF](OLiMPiC_10.pdf) · [All 407 pages, PDF](OLiMPiC_407.pdf) · [Per-work data](work_differences.csv) · [Analysis](../README_zh.md)

### Figure legend

**Event recognition with a shared detector and two attribute readouts.** **a** Event F1 for the original CNN and the dual readout. The ConvNeXt-style path detects events and reads pitch and rest status. The CNN path reads duration attributes at the same locations. Scores pool matched, predicted and reference events across all systems. **b** Each point gives the paired difference in Event F1 for one work, computed from counts pooled within that work. Positive values favor the dual readout. W, T and L count wins, ties and losses against the CNN. Vertical offsets separate nearby points. The horizontal position of every observation is unchanged.

The zero-page rows use source-only training, source header retrieval and four shifted views. The five-page rows use 120 updates with 18 source and six target tiles per batch, five-page header retrieval and one view. Compare architectures within each row and label policies within each block. The change from the first block to the second also changes inference. The table of [paired contrasts](../rest_paired.csv) includes same-view comparisons.

**Original** retains the original rest positions. **Source** adds 910 recovered centers during source training. **Target** adds 46 recovered centers on five target pages. **Both** uses both corrections, including the added source labels during replay. The new centers are estimates from existing training annotations and images. No evaluation examples supply training centers. Each point uses a single trained model per condition.

### Scope and source data

- [Fixed evaluation](OLiMPiC_10.svg) contains all 34 systems on 10 pages from 8 works, with 1,798 reference events.
- [Full evaluation](OLiMPiC_407.svg) contains all 1,493 systems on 407 pages from 100 works, including the fixed ten pages, with 95,369 reference events.
- The two panels show whether the aggregate gain is also present across individual works. The five rows compare the two designated architectures within the zero-label and five-page protocols. They show 540 paired work observations across two overlapping sets of pages. All works are included. The [readout comparison](../routing.csv) adds a late mean and a reversal of the two roles. The [label-recovery table](../rest_repair.csv) covers 50-page adaptation and additional viewing conditions.
- These are exploratory comparisons on previously examined panels. They measure pitch and exact duration matches including rests and do not evaluate score structure.

### Reproduction

[plot.py](plot.py) reads the two anonymous count files and the scoring tables in the parent folder. It recomputes all work scores and checks the aggregate values against the CSV before plotting. Run `python plot.py` with Matplotlib installed. The optional `--strict` flag requires the independent panel-alignment audit module. The PDF and SVG files contain editable labels. PNG previews are rendered at 600 dpi. Both figures measure 160 × 85 mm to fit the full text width of the ACL review template. The [LaTeX table](../eventnet_table.tex) uses `booktabs` and spans both columns. The [one-page summary](../EventNet_brief.pdf) also includes the fixed, full and development results.
