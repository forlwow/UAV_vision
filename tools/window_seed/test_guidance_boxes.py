"""已选窗的离线候选关联回归。"""
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vb09.perception.window.guidance_boxes import select_box


class BoxTest(unittest.TestCase):
    def test_reticle_rejects_weak_merged_box(self):
        boxes = [[416, 157, 453, 255], [408, 153, 466, 313]]
        self.assertEqual(select_box(boxes, [.46, .025], aim_px=[449, 259]), 0)
        self.assertIsNone(select_box(boxes, [.46, .025], aim_px=[90, 75]))

    def test_click_inside_low_score_single_pane_beats_merged_box(self):
        boxes = [[108, 214, 254, 384], [23, 208, 185, 397],
                 [115, 213, 185, 323], [110, 255, 182, 381]]
        scores = [.170, .080, .061, .018]
        self.assertEqual(select_box(boxes, scores, click_px=[150, 320]), 3)
        self.assertEqual(select_box(boxes, scores, aim_px=[150, 320]), 0)
        self.assertIsNone(select_box(boxes, scores, click_px=[260, 320]))

    def test_click_ambiguity_and_explicit_mode(self):
        pair = [[78, 100, 178, 300], [122, 100, 222, 300]]
        self.assertIsNone(select_box(pair, [.5, .49], click_px=[150, 200]))
        with self.assertRaisesRegex(ValueError, "invalid_selection"):
            select_box(pair, [.5, .49], click_px=[150, 200], aim_px=[150, 200])

    def test_split_sash_must_not_shrink_target(self):
        ref = [350, 105, 550, 405]
        boxes = [[352, 115, 471, 418], [361, 107, 560, 413]]
        self.assertIsNone(select_box(boxes[:1], [.8], projected_box=ref))
        self.assertEqual(select_box(boxes, [.8, .4], projected_box=ref), 1)

    def test_ambiguous_shift_or_empty_is_no_measurement(self):
        ref = [100, 100, 200, 300]
        pair = [[78, 100, 178, 300], [122, 100, 222, 300]]
        self.assertIsNone(select_box(pair, [.5, .49], projected_box=ref))
        self.assertIsNone(select_box([], [], projected_box=ref))
        self.assertIsNone(select_box([ref], [0.], aim_px=[150, 200]))

    def test_invalid_candidate_or_conflicting_modes(self):
        ref = [100, 100, 200, 300]
        for b, scores in [([ref], []), ([ref], [float("nan")]), ([[1, 4, 2, 3]], [.9])]:
            with self.assertRaises(ValueError):
                select_box(b, scores, projected_box=ref)
        with self.assertRaises(ValueError):
            select_box([], [], aim_px=[100, 100], projected_box=ref)
