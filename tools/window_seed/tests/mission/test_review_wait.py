"""只用合成双目、位姿和 dry-run 任务，检查等图与授权运动的边界。"""
import unittest

import numpy as np

from tools.window_seed.tests.mission import test_brake_recheck as packet
from tools.window_seed.tests.mission import test_landmark_hold as dock
from tools.window_seed.tests.mission import test_pane_recheck as pane
from vb09.perception.window.hover import landmark_hold
from vb09.perception.window.review_wait import ReviewWait
from vb09.perception.window.settings import WindowSettings


def pose(t, **kw):
    return dict(dict(t=t, p=np.zeros(3), R=np.diag([1., -1., 1.]),
                     pose_ok=True, v=[0.]*3, dt=.2, yaw=0.), **kw)


class ReviewWaitTest(unittest.TestCase):
    def test_bands_never_roll_with_identity_only(self):
        cfg = WindowSettings()
        for d, budget in [(7., 3.), (6.99, 2.), (5., 2.), (4.99, 1.5)]:
            with self.subTest(d=d):
                w = ReviewWait(cfg)
                self.assertEqual(w.budget("APPROACH", 2.), cfg.lost_timeout)
                w.observe(pose(2.), d)
                self.assertEqual(w.budget("APPROACH", 2.), budget)
                self.assertAlmostEqual(w.budget("PENDING", 2.25), budget - .25)
                self.assertEqual(w.budget("APPROACH", 8.), cfg.lost_timeout)
                self.assertEqual(w.budget("OBSERVE", 2.), cfg.lost_timeout)
                self.assertEqual(w.budget("DOCKED", 2.), cfg.hover_recovery_s)
        cfg = WindowSettings(far_review_s=0., hover_recovery_s=3., confirm_timeout_s=2.)
        w = ReviewWait(cfg)
        w.observe(pose(1.), 8.)
        self.assertEqual(w.budget("APPROACH", 1.), cfg.lost_timeout)
        self.assertEqual(w.budget("DOCKED", 1.), 3.)

    def test_bad_pose_revokes_extension_even_if_pose_returns(self):
        a = np.deg2rad(5.1)
        s, c = np.sin(a), np.cos(a)
        for kw in [dict(p=[.301, 0., 0.]), dict(reset=True), dict(quality=.74),
                   dict(pose_ok=False), dict(R=[[c, 0, s], [0, -1, 0], [-s, 0, c]])]:
            with self.subTest(kw=kw):
                w = ReviewWait(WindowSettings())
                w.observe(pose(2.), 8.)
                w.check(pose(2.2, **kw))
                w.check(pose(2.4))
                self.assertEqual(w.budget("APPROACH", 2.), w.cfg.lost_timeout)
                w.observe(pose(2.6), 5.)
                w.check(pose(2.8, p=[.201, 0., 0.]))
                self.assertFalse(w.enabled)

    def waiting(self):
        b = packet.BrakeRecheckTest()
        h = b.h = pane.PaneRecheckTest()
        h.start()
        b.step()
        for _ in range(6):
            h.stopped(h.tick(None))
        self.assertTrue(h.host.control.rechecking)
        return h, b

    def test_extension_needs_fresh_pair_and_stops_without_it(self):
        h, b = self.waiting()
        stamp = h.host.last_seen
        h.stopped(b.step(delay=.6))
        h.stopped(b.step(), "recheck_once")
        self.assertEqual(h.host.last_seen, stamp)
        self.assertEqual(b.step()["reason"], "current_fit")
        h, b = self.waiting()
        for _ in range(9):
            h.stopped(h.tick(None))
        self.assertEqual(h.host.stage, "APPROACH")
        h.stopped(h.tick(None), "recheck_timeout")
        self.assertEqual(h.host.stage, "HOLD")

    def test_operator_overrides_first_vote(self):
        h, b = self.waiting()
        h.stopped(b.step(), "recheck_once")
        h.stopped(h.tick(None, key="m"), "operator_takeover")
        self.assertEqual(h.host.stage, "MANUAL")

    def test_tilt_does_not_create_vertical_drift_at_true_center_height(self):
        h = dock.LandmarkHoldTest().setup_trial()
        m, g = h.host.landmark, h.host.control.control
        t, center, _ = m.reference
        n = np.array([0., -np.sin(.014), -np.cos(.014)])
        g.lock = m.fixed = m.reference = (t, center, n)
        self.assertIsNone(landmark_hold(m, pose(t, p=[0., 0., 4.]), g))
        cmd = landmark_hold(m, pose(t, p=[0., -.06, 4.]), g)
        self.assertGreater(cmd["v"][1], 0.)
        self.assertAlmostEqual(np.dot(cmd["v"], n), 0.)
