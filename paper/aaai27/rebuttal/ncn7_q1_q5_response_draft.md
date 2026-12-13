# Draft response to NCN7: Q1--Q5

We thank NCN7 for requesting an auditable evaluation. We have frozen the input manifests, rerun the comparisons with a common event projection and failure denominator, and added per-input outputs and structural diagnostics. The central result is specific to the Debussy scanned-system setting: on the same 24 inputs, RIGOR-OMR obtains 8.985 Event-F1 versus 4.827 for Audiveris, with a paired difference of +4.158 (95% document-bootstrap CI [2.196, 5.935]). The response below gives the exact sample scope and the limits of the zero-shot claim.

## Q1. Which files and splits form the reported samples?

The complete file-level manifest is provided in `outputs/rebuttal_20261025/A1/evaluation_manifest_enriched.csv`, including SHA-256 hashes, gold files, document IDs, source filenames, folio/system numbers, unit type, domain type, and selection rule.

* **Polish24:** `data/ijcv_samples/polish-scores-test24/test_0000.png` through `test_0023.png`, with the corresponding `.ekern.txt` files. These are the complete public Polish test split (train/validation/test = 83/10/24), and each item is a full page (`page_image`).
* **Debussy24:** `data/ijcv_samples/debussy-omr-transfer24/test_0000.png` through `test_0023.png`, with the corresponding `.musicxml` files. These are 24 `system_crop` inputs from 24 distinct document IDs. They were selected by sorting the 491-system/37-document candidate pool by document ID, folio, and system number, then taking evenly spaced indices. Thus the submitted set is deterministic and spans 24 documents; it is not a random sample and not the complete 491-system pool.
* **OLiMPiC200:** `data/ijcv_samples/olimpic-test200-flat/olimpic_test_00000_...` through `olimpic_test_00199_...`, with the exact IDs and source-score metadata in `A1/olimpic_domain_identity.csv`. All 200 are synthetic `system_crop` samples from 13 source-score groups. The evaluated OLiMPiC split contains no scanned subset.

As an additional coverage check, we evaluated one pre-frozen median system from each of the 13 previously unrepresented Debussy documents. The combined 37-input set covers all 37 source documents (37/491 systems); we do not describe this as full-pool evaluation.

## Q2. Were model inputs, preprocessing, conversion, failures, and training data matched?

Within each dataset, all methods receive the identical locked image files. Common preprocessing and the exact checkpoint/output protocol are recorded in `A1/baseline_protocol.csv` and `A1/model_identifiers.csv`. We then convert every valid output to the same pitch--duration multiset and recompute Event-F1 from per-input matched counts. Empty outputs, conversion errors, and failed runs remain in the full denominator; no manual correction is applied.

The models' native preprocessing and training sources are necessarily different and are disclosed rather than treated as matched: RIGOR's DEIM-D-FINE detector is trained on 1,362 DeepScores training images and 352 validation images; SAM2.1 is a released frozen foundation checkpoint; SMT uses the released FP-GrandStaff checkpoint and native beKern vocabulary; Zeus uses the released GrandStaff-LMX checkpoint (GrandStaff train/dev, 400 epochs, seed 42); and Audiveris 5.10.2 uses its bundled classifiers plus the default English OCR model. Therefore, “matched” refers to test inputs, common evaluation/projection, and failure handling, not identical training data or native model internals.

Under the harmonized zero-time grace-note projection, the full Polish split gives RIGOR/SMT/Zeus/Audiveris Event-F1 of 16.933/3.719/1.316/52.199; the Debussy and OLiMPiC values are unchanged. On Debussy, the advantage remains +4.164 [1.763, 6.240] on the 19 inputs for which both systems produce parseable exports, so it is not explained solely by failed exports.

## Q3. How were parameters selected without target inspection, and what overlap audit supports this?

No target-domain image, label, transcription, score, or target evaluation result was used for training, checkpoint selection, prompt selection, relation-threshold selection, staff-parameter selection, or postprocessing selection of the submitted pipeline. All choices were fixed from the source-domain development procedure and then applied unchanged to the target inputs. The complete parameter table, model identifiers, and frozen configuration are provided in the supplementary artifact.

We additionally audited overlap between the locally available source data and the locked evaluation inputs. The audit compared 1,714 DeepScores train/validation images against 248 Polish/Debussy/OLiMPiC target images and found no exact or pixel-identical match and no dHash candidate at Hamming distance <=12; there was also no OLiMPiC source-score-ID intersection. The audit records the tested scope and hashes for every input. Exploratory or legacy runs that are not part of the submitted configuration are excluded from the source-only claim and will not be used to define the reported results.

We will make this protocol explicit in the revised supplement: parameters are selected on source development data only, target inputs are used only for final evaluation, and the overlap audit is reported independently of the performance tables.

## Q4. Can you report structure-aware metrics and split OLiMPiC by synthetic/scanned domain?

Yes. We added a deterministic auxiliary measure: the error rate of the reconstructed measure/onset/pitch--duration sequence. It preserves measure order and onset grouping but does not evaluate voice or staff identity, and it is not presented as official SER/TEDn. On the complete 24-item splits, the values are:

| Dataset | RIGOR-OMR | SMT | Zeus | Audiveris |
| --- | ---: | ---: | ---: | ---: |
| Polish24 sequence error (%) | 95.868 | 100.000 | 96.046 | 59.635 |
| Debussy24 sequence error (%) | 186.272 | 99.326 | 123.638 | 94.469 |

Insertion errors can make this error rate exceed 100%; structurally unparseable outputs receive an empty predicted sequence while retaining the complete reference denominator. We will also state explicitly that Event-F1 supports content-recovery claims, whereas these diagnostics expose the remaining global ordering and staff/voice limitations.

The evaluated OLiMPiC200 split is entirely synthetic (200/200; 13 score groups), so there is no scanned OLiMPiC subset to report. We will mark the scanned row as not applicable rather than fabricate a result. On the same 200 outputs, the official metrics are:

| Method | Event-F1 | SER (lower is better) | SER without tuplet tokens | TEDn (lower is better) |
| --- | ---: | ---: | ---: | ---: |
| RIGOR-OMR | 8.786 | 74.421 | 73.574 | 61.342 |
| Zeus | 48.242 | 56.486 | **50.625** | 47.751 |
| SMT | 4.742 | 99.966 | 99.965 | 99.934 |

`SER without tuplet tokens` is computed on the same 200 examples after removing the specified token family; it is not a separate “no-tuplet” dataset. Zeus therefore retains a clear advantage on both SER and the no-tuplet variant.

## Q5. What bootstrap unit, aggregation, and error analysis are used?

We use 10,000 paired bootstrap resamples with seed 20261025. The resampling unit is the independent source grouping: page for Polish, document for Debussy, and score group for OLiMPiC (13 groups), rather than treating correlated systems from one score as independent. For each resample, we sum matched events, predicted events, and reference events and then recompute the pooled micro-precision, micro-recall, and micro-F1; we do not average per-item F1 values. Paired differences use the same resampled units for both methods.

The released evidence package includes every per-input prediction, matched/predicted/reference count, parse/conversion status, structural sequence status, and attribute-level diagnostics. For example, Debussy RIGOR has joint/pitch/duration F1 of 8.985/26.119/34.937, and the fixed-visual relation ablation changes full/no-relation Event-F1 from 8.985 to 4.196 (95% paired CI [2.429, 7.397]). These are stage-level diagnostics for content and relation binding. Exact ground-truth error rates for every internal stage (staff detection, masks, and all intermediate edges) are unavailable because those stage annotations are not provided for the target sets; we will state this boundary explicitly rather than report pseudo-CIs. Deterministic single-item outputs are reported as observations with per-item counts, not assigned artificial confidence intervals.

We will add the locked manifests, per-item tables, the bootstrap protocol, and the structural/error diagnostics to the supplementary artifact and revise the claims to match the evidence above.
