from __future__ import annotations

import sys
import unittest

import numpy as np

sys.path.insert(0, "tools")

from refine_masks_sam2_legacy import build_prompt_points


class Sam2PromptStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.symbol = {
            "id": "n1",
            "class": "beam",
            "bbox": [10, 10, 30, 25],
            "attributes": {"staff": 0, "staff_space": 8},
        }
        self.staves = [{"index": 0, "lines": [12, 20, 28]}]

    def test_protected_removes_only_staff_negatives_inside_detector_box(self) -> None:
        _, labels_u, meta_u = build_prompt_points(
            self.symbol, self.staves, (64, 64), "box_pos_neg_staff_unfiltered"
        )
        _, labels_p, meta_p = build_prompt_points(
            self.symbol, self.staves, (64, 64), "box_pos_neg_staff_protected"
        )
        self.assertIsNotNone(labels_u)
        self.assertIsNotNone(labels_p)
        self.assertGreaterEqual(len(meta_u["negative_points"]), len(meta_p["negative_points"]))
        self.assertEqual(
            meta_u["removed_support_negatives"], 0
        )
        self.assertEqual(
            meta_p["removed_support_negatives"],
            len(meta_u["negative_points"]) - len(meta_p["negative_points"]),
        )

    def test_box_only_has_no_points(self) -> None:
        coords, labels, metadata = build_prompt_points(self.symbol, self.staves, (64, 64), "box_only")
        self.assertIsNone(coords)
        self.assertIsNone(labels)
        self.assertEqual(metadata["positive_points"], [])

    def test_unfiltered_staff_negatives_cover_notehead_crossings(self) -> None:
        symbol = {
            "id": "n2",
            "class": "filled_notehead",
            "bbox": [10, 10, 30, 25],
            "attributes": {"staff": 0, "staff_space": 8},
        }
        _, _, unfiltered = build_prompt_points(
            symbol, self.staves, (64, 64), "box_pos_neg_staff_unfiltered"
        )
        _, _, protected = build_prompt_points(
            symbol, self.staves, (64, 64), "box_pos_neg_staff_protected"
        )
        self.assertGreater(len(unfiltered["negative_points"]), 0)
        self.assertEqual(len(protected["negative_points"]), 0)
        self.assertGreater(protected["removed_support_negatives"], 0)


if __name__ == "__main__":
    unittest.main()
