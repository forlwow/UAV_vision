"""远距测量经过真实观测、延迟队列和交接状态机。只替代检测、角点匹配和日志。"""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.window_seed import fpv
from tools.window_seed.tests.geometry.test_far_plane import _CAM, _GOOD, _Q, _WEAK
from tools.window_seed.tests.kit.test_guidance_link import pose
from vb09.perception.window import guidance_image
from vb09.perception.window.guidance_link import Approach
from vb09.perception.window.settings import WindowSettings


class FarQueueTest(unittest.TestCase):
    def setUp(self):
        box = [400., 190., 560., 350.]
        item = dict(boundary="frame_outer", track_id="pane", score=.9, polygon=_Q.tolist())
        detector = Mock()
        detector.detect.return_value = dict(boxes=[box], scores=[.9], items=[item])
        with patch.object(fpv, "TrialLog"):
            self.trial = fpv.WindowTrial(_CAM, detector, WindowSettings(patrol_hits=1), None, dry_run=True)
        self.image = np.zeros((540, 960, 3), np.uint8)
        for i in (1, 2):
            self.trial.step(self.image, self.image, pose(i), i)
        self.assertTrue(self.trial.click(480., 270., 2))
        self.trial.association.match = Mock(return_value=dict(
            via="yolo", box=box, track="pane", raw_quad=_Q.tolist(),
            right_quad=(_Q - [6., 0.]).tolist(), corner_source="stereo_lines"))

    def step(self, i, values, *, confirm, delay=.4, **changes):
        with patch.object(guidance_image, "match_window", return_value=list(values)), \
                patch.object(guidance_image, "_slant", return_value=0.):
            return self.trial.step(self.image, self.image, pose(i, **changes), i,
                                   delay_s=delay, keys="k" if i == confirm else "")

    def test_rejected_advances_still_check_each_pose(self):
        for i in range(3, 16):
            state = self.step(i, _GOOD if i <= 11 else _WEAK, confirm=7)
            if i < 11:
                continue
            self.assertEqual(state["stage"], "APPROACH")
            self.assertEqual(state["source_seq"], i - 2)
            self.assertEqual(self.trial.mission.control.last_time, state["t"])
            if i == 11:
                self.assertGreater(state["command"]["v"][2], 0.)
            elif i <= 13:
                self.assertEqual(state["reason"], "await_verification")
                self.assertFalse(state["evidence"]["motion_requested"])
                self.assertFalse(state["evidence"]["identity_refreshed"])
            else:
                self.assertEqual(state["reason"], "far_baseline")
                self.assertGreater(state["command"]["v"][0], .29)
                self.assertFalse(state["lock_valid"])

    def test_queued_single_ranges_cannot_start_or_drive_approach(self):
        for i in range(3, 15):
            state = self.step(i, _WEAK if 5 <= i <= 11 else _GOOD, confirm=8)
            if i in (12, 13):
                self.assertEqual(state["source_seq"], i - 2)
                self.assertEqual(state["evidence"]["source_geometry"], "coarse_only")
                self.assertFalse(state["evidence"]["source_far_baseline"])
                self.assertFalse(state["evidence"]["motion_requested"])
                self.assertEqual(state["stage"], "PENDING")
                self.assertIsNone(self.trial.mission.control)
        self.assertEqual(state["reason"], "far_baseline")
        self.assertIsNone(self.trial.mission.control.coarse)

    def test_strict_support_expires_in_transit_before_handoff(self):
        for i in range(3, 11):
            state = self.step(i, _GOOD if i <= 4 else _WEAK, confirm=8, delay=.2)
            if i == 9:
                self.assertAlmostEqual(state["t"] - state["obs"]["far_strict_t"], 1.)
        self.assertEqual(state["source_seq"], 9)
        self.assertTrue(state["evidence"]["source_far_baseline"])
        self.assertFalse(state["evidence"]["motion_requested"])
        self.assertEqual(state["stage"], "PENDING")
        self.assertIsNone(self.trial.mission.control)

    def test_new_strict_preview_cannot_refresh_an_older_solution(self):
        for i in range(3, 12):
            state = self.step(i, _WEAK if 5 <= i <= 9 else _GOOD, confirm=7, delay=.2)
            if i in (9, 11):
                self.assertEqual(state["reason"], "far_baseline")
            if i == 10:
                self.assertTrue(state["far_strict_range"])
                self.assertEqual(state["source_seq"], 9)
                self.assertEqual(state["stage"], "APPROACH")
                self.assertFalse(state["evidence"]["motion_requested"])
                self.assertFalse(state["evidence"]["identity_refreshed"])

    def test_link_rejects_single_ranges_even_after_handoff(self):
        link = Approach(dry_run=True, hover=object())
        for i in (3, 4):
            obs = self.step(i, _WEAK, confirm=None)["obs"]
            self.assertTrue(obs["coarse_only"])
            self.assertNotIn("center", obs)
            cmd, _, _ = link.step(pose(i), [(i, obs)], measured_quad=True)
            self.assertFalse(any(cmd["v"]) or cmd["yaw_rate"])
            self.assertIsNone(link.coarse)
            self.assertFalse(link.control.ranges or link.control.headings)
