"""离线合成双目覆盖连排窗同边复测、点选快照和整排否决。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tools.window_seed.fpv import WindowTrial
from tools.window_seed.tests.association.test_pane_lines import CAMERA, CLICK, scene
from vb09.perception.window.association import Association
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.guidance_image import GuidanceObserver
from vb09.perception.window.pane_follow import adjacent, follow_pane
from vb09.perception.window.settings import WindowSettings


def pose(t):
    return dict(t=t, dt=.2, p=[0.]*3, v=[0.]*3, yaw=0., pose_ok=True,
                R=np.diag([1., -1., 1.]).tolist())


class PaneFollowTest(unittest.TestCase):
    def setUp(self):
        self.camera = (640, 420, 480., 320., 210., .10)
        self.cfg = WindowConfig()
        self.image = np.full((420, 640, 3), 230, np.uint8)
        cv2.rectangle(self.image, (120, 100), (390, 300), (15, 15, 15), -1)
        for x in (210, 300):
            cv2.line(self.image, (x, 100), (x, 300), (200, 200, 200), 4)
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.right = np.roll(self.image, -6, axis=1)
        self.q = np.float32([[120, 100], [390, 100], [390, 300], [120, 300]])
        self.box = [120, 100, 390, 300]

    def follow(self, image, right):
        return follow_pane((self.gray, self.q), cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                           image, right, self.q, self.camera, self.cfg)

    def test_remeasured_shift_requires_two_eyes_and_every_edge(self):
        left, right = [np.roll(x, 3, axis=1) for x in (self.image, self.right)]
        match = self.follow(left, right)
        self.assertTrue(match["followed_edges"])
        np.testing.assert_allclose(match["raw_quad"], self.q + [3, 0], atol=.6)
        np.testing.assert_allclose(match["right_quad"], self.q - [3, 0], atol=.6)
        self.assertAlmostEqual(match["stereo_depth_m"], 8., delta=.1)
        self.assertIsNone(self.follow(left, np.zeros_like(right)))
        right[280:] = right[275]
        self.assertIsNone(self.follow(left, right))

    def test_three_matches_can_seed_search_but_not_two(self):
        with patch("vb09.perception.window.pane_follow._match", return_value=[6., 6., 2., 6.]):
            self.assertIsNotNone(self.follow(self.image, self.right))
        with patch("vb09.perception.window.pane_follow._match", return_value=[6., 6., 2., 2.]):
            self.assertIsNone(self.follow(self.image, self.right))

    def test_aligned_cells_veto_even_a_sharp_tracked_outer_row(self):
        association = Association(self.camera)
        association.bind(self.box, pose(1.), self.q, outline_image=self.gray)
        children = [[x, 100, x+90, 300] for x in (120, 210, 300)]
        self.assertTrue(adjacent(children[1], children))
        self.assertFalse(adjacent(self.box, children))
        for i in range(1, 6):
            boxes = [self.box] + (children if i >= 3 else [])
            d = dict(boxes=boxes, scores=[.95]*len(boxes), size=self.camera[:2],
                     items=[dict(polygon=self.q, boundary="frame_outer")])
            match = association.match(self.image, d, pose(1.+.2*i), right=self.right, cfg=self.cfg)
            if i < 3:
                self.assertTrue(match["followed_edges"])
                association.depth(8.)
            else:
                self.assertEqual(match["via"], "ambiguous")
                self.assertIsNone(match["raw_quad"])
                self.assertAlmostEqual(association.stamp, 1.4)

    def test_no_semantic_support_or_expired_image_cannot_refresh(self):
        for t, boxes in ((1.2, []), (1.8, [self.box])):
            a = Association(self.camera)
            a.bind(self.box, pose(1.), self.q, outline_image=self.gray)
            det = dict(boxes=boxes, scores=[.9]*len(boxes), items=[], size=self.camera[:2])
            m = a.match(self.image, det, pose(t), right=self.right, cfg=self.cfg)
            self.assertIsNone(m["raw_quad"])
            self.assertEqual(a.stamp, 1.)

    def test_stereo_measurement_is_not_refined_on_a_different_left_edge(self):
        m = self.follow(self.image, self.right)
        observer = GuidanceObserver(self.camera)
        with patch.object(observer.history, "measure", side_effect=AssertionError):
            _, report = observer.observe(self.image, self.right, pose(1.), m["box"], m["raw_quad"],
                                         corner_source="stereo_lines", right_quad=m["right_quad"])
        np.testing.assert_allclose(report["quad"], m["raw_quad"])
        np.testing.assert_allclose(observer.history.previous[1], m["raw_quad"])

    def test_preview_is_read_only_and_tied_to_displayed_pair(self):
        left, det = scene()
        right = np.roll(left, -7, axis=1)

        class Detector:
            def reset(self, *args):
                pass

            def detect(self, image, meta):
                return dict(det, inference_ms=1.)

        with tempfile.TemporaryDirectory() as temp, WindowTrial(
                CAMERA, Detector(), WindowSettings(), Path(temp)/"trial", dry_run=True) as trial:
            for seq in range(1, 8):
                state = trial.step(left, right, pose(seq*.2), seq)
                if state["stage"] == "SELECT":
                    break
            self.assertEqual(state["stage"], "SELECT")
            left.fill(0)
            right.fill(0)
            self.assertIsNone(trial.preview_click(*CLICK, seq-1))
            match = trial.preview_click(*CLICK, seq)
            self.assertEqual(match["corner_source"], "stereo_lines")
            self.assertIsNone(trial.association)
            self.assertEqual(trial.mission.stage, "SELECT")
            self.assertTrue(trial.click(*CLICK, seq))
            self.assertEqual(trial.mission.stage, "OBSERVE")
            self.assertIsNone(trial.preview_click(*CLICK, seq))
            self.assertIsNone(trial._selection_pair)
