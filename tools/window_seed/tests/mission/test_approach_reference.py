"""首次精锁与滚动精解的边界。只驱动离线引导器。"""
import unittest

import numpy as np

from tools.window_seed.tests.mission import test_pane_recheck as harness
from tools.window_seed.tests.kit.test_guidance_link import fit
from vb09.perception.window.guidance import WindowGuidance
from vb09.perception.window.hover import WindowHover
from vb09.perception.window.settings import WindowSettings


class ApproachReferenceTest(unittest.TestCase):
    def start(self):
        h = harness.PaneRecheckTest()
        h.start()
        return h

    def test_small_steps_cannot_walk_to_neighbor_before_arrival(self):
        for axis in (0, 1):
            h = self.start()
            guide = h.host.control.control
            for i in range(1, 5):
                delta = np.eye(3)[axis] * (.04 * i)
                cmd = h.tick(center=(delta + [0., 0., 8.]).tolist(), pose=dict(p=delta.tolist()))
                if i < 4:
                    self.assertEqual(cmd["reason"], "current_fit")
                    previous = guide.identity
            # 第四步和近期平滑中心相差不到 9 cm，距首锁已偏离 16 cm。
            h.stopped(cmd, "lock_conflict")
            self.assertEqual(h.host.stage, "HOLD")
            self.assertIs(guide.identity, previous)

    def test_gradual_normal_rotation_cannot_refresh_reference(self):
        h = self.start()
        for i in range(1, 5):
            a = np.radians(i)
            cmd = h.tick(normal=[np.sin(a), 0., -np.cos(a)])
            if i < 4:
                self.assertEqual(cmd["reason"], "current_fit")
        h.stopped(cmd, "lock_conflict")

    def test_oblique_initial_depth_can_converge_along_original_ray(self):
        guide = WindowGuidance(hover=WindowHover(WindowSettings()))
        first = np.array([4., 0., 6.])
        ray = first / np.linalg.norm(first)
        optical = np.array([0., 0., 1.])

        def measure(i, commit=True):
            center = first - .04 * i * ray
            guide._check_fit(fit(i, center=center), .2*i, np.zeros(3), ray, optical,
                             center[2], commit=commit)

        measure(0, commit=False)
        self.assertIsNone(guide.approach_reference)
        for i in range(13):
            measure(i)
        # 横坐标变化超过 15 cm，但始终沿原视线纠正深度。
        self.assertGreater(first[0] - guide.lock[1][0], .15)
        with self.assertRaisesRegex(ValueError, "lock_conflict"):
            measure(13)

    def test_expired_lock_does_not_forget_initial_reference(self):
        h = self.start()
        guide = h.host.control.control
        for offset in (.04, .08, .12):
            h.tick(center=[offset, 0., 8.], pose=dict(p=[offset, 0., 0.]))
        t = guide.identity[0] + 2.1
        guide.expire_lock(t)
        self.assertTrue(guide.relocking)
        with self.assertRaisesRegex(ValueError, "lock_conflict"):
            guide.verify_reference(fit(0, t=t, p=[.16, 0., 0.], center=[.16, 0., 8.], z=8.), None)
        self.assertIsNone(guide.lock)

    def test_preview_and_turning_cannot_bypass_reference(self):
        h = self.start()
        for offset in (.04, .08, .12):
            h.tick(center=[offset, 0., 8.], pose=dict(p=[offset, 0., 0.]))
        obs = fit(h.i + 1, p=[.16, 0., 0.], center=[.16, 0., 8.], z=8.)
        h.host.veto_prediction(dict(t=obs["t"], via="yolo", obs=obs, fit_reason="fit"))
        self.assertEqual(h.host.motion_after, obs["t"])
        h.stopped(h.tick(center=obs["center"], pose=dict(p=obs["p"], yaw=12.)), "lock_conflict")
        self.assertEqual(h.host.stage, "HOLD")
