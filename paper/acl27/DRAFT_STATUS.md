# ACL ARR draft status

## Current artifact

- Main manuscript: `main.tex`
- Appendix: `appendix.tex`
- Bibliography: `references.bib`
- Compiled PDF: `main.pdf`
- ACL style files: `acl.sty`, `acl_natbib.bst`
- Method source and rendered figure: `figure/A_OMR_Full_v10.drawio`, `figure/A_OMR_Full_v10.pdf`
- Result figures: `figure/OLiMPiC_10.pdf`, `figure/OLiMPiC_407.pdf`

The source uses ACL review mode and an anonymous author block. The PDF compiles to 11 pages in total. The main paper occupies seven content pages before the references and appendix. References and appendix are included for internal review and are not part of the eight-page main-body budget described in `README_ARR2027.md`.

## Included experiment blocks

The AAAI manuscript's experiment forms are retained as current EventNet experiments. The draft includes protocol and baselines, low-resource comparison, matched routing ablation, Zeus and SER comparison, rest-label recovery, fixed ten-unit cross-dataset panels, runtime, and diagnostic appendix tables. The 50-page rhythm-correction result is explicitly separated as a system-level analysis and is not attributed to the five-page routing result.

## Build and checks

```powershell
cd D:\PyCharmPojects\Staff\paper\acl27
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The underlying result bundle passes `recount.py`, `recount_rests.py`, and `recount_routing.py`. The OLiMPiC 407-page row includes the fixed ten-page panel. It is not an independent second test.

## Evidence boundaries retained in the draft

- Event-F1 is the main low-resource metric. SER remains better for Zeus.
- Cross-dataset gains are mixed. Debussy and Polish Scores favor the original CNN, and GrandStaff-LMX is nearly tied.
- Rest positions recovered from training images are estimated labels.
- Each reported configuration uses one selected checkpoint under the stated source-validation rule.
