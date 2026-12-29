"""首次人工点选时，不能把多行外框或本地重建的外框当成单格。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools.window_seed.fpv import WindowTrial, _selection_panes
from tools.window_seed.tests.association.test_pane_follow import pose
from tools.window_seed.tests.association.test_pane_identity import CAMERA, corners, detected, pane
from vb09.perception.window.guidance_boxes import pick_pane, spans_grid, tentative_allowed
from vb09.perception.window.settings import WindowSettings


OUTER = [20, 25, 380, 265]
HEADERS = [[30, 30, 138, 79], [146, 33, 254, 80], [264, 34, 375, 82]]
# 单格内还会有反光子框，下面两列分别缺左端和底端。
LOWER = [[67, 85, 137, 255], [146, 87, 253, 210]]
GAP = (142., 136.)


class InitialGridTest(unittest.TestCase):
    def test_hidden_grid_does_not_steal_click_from_visible_measured_pane(self):
        boxes = [OUTER] + HEADERS + LOWER
        data = detected(boxes, [pane(OUTER), pane(HEADERS[0], "single")])
        shown, blocked = _selection_panes(data)
        self.assertEqual([p["track"] for p in shown], ["single"])
        self.assertEqual([p["box"] for p in blocked], [OUTER])
        self.assertEqual(pick_pane(data, (80., 52.)), shown[0])
        self.assertIsNone(pick_pane(data, GAP))
        self.assertIsNone(pick_pane(data, (190., 56.)))  # 另一格只有框
        data["items"].append(pane(HEADERS[0], "duplicate"))
        self.assertIsNone(pick_pane(data, (80., 52.)))

    def test_grid_can_veto_outer_quad_and_unconfirmed_outer_box(self):
        for scale in (.5, 1., 2.):
            boxes = (np.asarray([OUTER] + HEADERS + LOWER) * scale).tolist()
            point = np.asarray(GAP) * scale
            for items in ([], [pane(boxes[0])]):
                data = detected(boxes, items, size=tuple(int(v*scale) for v in CAMERA[:2]), min_box_px=10.)
                self.assertTrue(spans_grid(boxes, boxes[0]))
                self.assertFalse(tentative_allowed(0, boxes, []))
                self.assertIsNone(pick_pane(data, point))

    def test_duplicates_partial_reflections_and_neighbors_are_not_a_grid(self):
        for others in (HEADERS, HEADERS + [LOWER[0]]*3,
                       [HEADERS[0], LOWER[0]]*4, HEADERS + [[100, 90, 220, 210], [203, 87, 341, 210]],
                       HEADERS + [[-90, 86, 139, 230], [146, 86, 253, 230]]):
            with self.subTest(others=others):
                boxes = [OUTER] + others
                self.assertFalse(spans_grid(boxes, OUTER))
                self.assertEqual(pick_pane(detected(boxes, [pane(OUTER)]), GAP)["box"], OUTER)
        boxes = [OUTER] + HEADERS + LOWER
        data = detected(boxes, [pane(OUTER)], scores=[1.]*5 + [0.])
        self.assertEqual(pick_pane(data, GAP)["box"], OUTER)

    def test_click_cannot_bypass_screen_veto_or_change_mission(self):
        left = np.zeros((CAMERA[1], CAMERA[0], 3), np.uint8)

        class Detector:
            def reset(self, *args):
                pass

            def detect(self, image, meta):
                return dict(detected([OUTER] + HEADERS + LOWER, items), inference_ms=0.)

        for items in ([pane(OUTER)], []):
            with self.subTest(plugin_quad=bool(items)), tempfile.TemporaryDirectory() as tmp, WindowTrial(
                    CAMERA, Detector(), WindowSettings(), Path(tmp)/"trial", dry_run=True) as trial:
                for seq in range(1, 5):
                    state = trial.step(left, left, pose(seq*.2), seq)
                self.assertEqual(state["stage"], "SELECT")
                self.assertEqual(state["panes"], [])
                if items:
                    from tools.window_seed.fpv_ui import _candidates
                    with patch("tools.window_seed.fpv_ui._box") as draw:
                        _candidates(left.copy(), state, 1.)
                        draw.assert_not_called()
                local = dict(box=OUTER, raw_quad=corners(OUTER), index=0, track=None)
                with patch("tools.window_seed.fpv.stereo_pane", return_value=local) as fallback:
                    self.assertIsNone(trial.preview_click(*GAP, seq))
                    self.assertFalse(trial.click(*GAP, seq))
                    self.assertEqual(fallback.called, not items)
                self.assertIsNone(trial.association)
                self.assertEqual(trial.mission.stage, "SELECT")
                self.assertIsNone(trial.chosen)
