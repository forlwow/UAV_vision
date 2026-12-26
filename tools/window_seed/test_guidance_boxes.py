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
