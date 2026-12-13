# Staff-aware SAM2 prompt ablation

This protocol isolates prompt construction while keeping detector boxes, SAM2.1 Hiera-Tiny checkpoint, mask selection, shape extraction, pruning, relation assembly, and serialization fixed.

| ID | Prompt | Purpose |
| --- | --- | --- |
| A | `box_only` | Box-only baseline |
| B | `box_positive` | Class-aware positive points |
| C | `box_pos_neg_staff_unfiltered` | Positive points plus every generated staff-line negative |
| D (ours) | `box_pos_neg_staff_protected` | Same as C, after removing staff negatives inside the detector support box |

The historical `box_pos_neg_staff` name remains an alias for C. It is retained only for reading old caches and is not a new condition.

## Required reports

For every input and condition, retain the prompt manifest, mask path, mask score, number of positive/negative points, and `removed_support_negatives`. Report paired Event-F1 and output/failed counts. Report mask metrics only against instance-level ground truth:

- mask IoU and Dice;
- boundary F1;
- foreground recall at staff intersections, defined using a fixed 2-pixel dilation of the staff-line mask as
  `|prediction ∩ gold ∩ staff_band| / |gold ∩ staff_band|`; MUSCIMA stores staff and symbol ink as separate layers, so exact pixel intersection is not a valid denominator;
- relation F1 when relation annotations and a fixed matching rule are available.

The staff-intersection denominator is zero for symbols with no gold pixels on staff lines; those instances are excluded from that metric and the excluded count is reported. Event-F1 is the downstream metric and must not be used as a substitute for mask evidence.

## Execution

```powershell
python tools/run_sam2_prompt_ablation.py --dataset grandstaff --out-root outputs/sam2_prompt_full_ablation_v2
python tools/run_sam2_prompt_ablation.py --dataset olimpic --out-root outputs/sam2_prompt_full_ablation_v2
python tools/run_sam2_prompt_ablation.py --dataset polish --out-root outputs/sam2_prompt_full_ablation_v2
```

The smoke run used one frozen GrandStaff input and produced all four conditions under `outputs/sam2_prompt_full_ablation_v2/grandstaff`. Full-dataset results remain pending until the corresponding fixed manifests finish.

## Result table (fill only from completed manifests)

| Dataset | A Event-F1 | B Event-F1 | C Event-F1 | D Event-F1 | D−C | A IoU | B IoU | C IoU | D IoU | C staff-intersection recall | D staff-intersection recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Debussy24 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| GrandStaff | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| OLiMPiC | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

No numerical improvement is claimed until the same-input C–D comparison and the mask ground truth evaluation are complete.
