"""远距补视角与近距短基线。纯离线、局部世界坐标。"""
import unittest

import numpy as np

from tools.window_seed.tests.kit.test_guidance_link import fit, pose, Approach

from vb09.perception.window.mission import _handoff_distance
from vb09.perception.window.settings import WindowSettings


def far(i, **changes):
    data = fit(i, far_guide=True, far_strict_t=.2*i, coarse_only=True, precise=False, sigma_d=.28, sigma_a=3.2,
               center=[0., 0., 8.], normal=[-.24, 0., -.97], z=8.,
               guard_plane=[[0., 0., 8.], [0., 0., -1.]])
    return dict(data, **changes)


class ActiveViewTest(unittest.TestCase):
    def test_first_baseline_keeps_k_reference_as_veto_only(self):
        from tools.window_seed.tests.mission.test_pane_recheck import PaneRecheckTest
        h = PaneRecheckTest()
        h.select()
        h.tick()
        h.tick()
        h.tick(key="k")
        for i in (6, 7):
            obs = far(i, angle=0.)
            frame = dict(seq=i, t=obs["t"], via="yolo", obs=obs, fit_reason="fit",
                         raw_quad=[[100, 100], [180, 100], [180, 210], [100, 210]],
                         right_quad=[[94, 100], [174, 100], [174, 210], [94, 210]],
                         disp=[6.] * 4)
            h.host.veto_prediction(frame)
            cmd = h.host.update(pose(i), frame, visible_pane=True)
            self.assertEqual(cmd["reason"], "far_baseline")
            self.assertIsNone(h.host.control.coarse)
            self.assertFalse(h.host.control.suspend())
        h.i = 7
        last = h.host.last_identity
        cmd = h.tick(center=[.22, 0., 8.], box_ray=[.0275, 0., 1.])
        self.assertFalse(any(cmd["v"]))
        self.assertEqual(h.host.last_identity, last)
        self.assertIsNone(h.host.control.control.lock)

    def test_intersection_of_handoff_ranges(self):
        cfg = WindowSettings(handoff_min_m=7., handoff_max_m=10.)
        self.assertEqual(_handoff_distance(far(0, angle=0., z=6.9), cfg), 6.9)
        self.assertEqual(_handoff_distance(far(0, angle=0., z=8.2), cfg), 8.2)
        self.assertIsNone(_handoff_distance(far(0, angle=0., center=[0., 0., 6.9]), cfg))

    def test_weak_current_disparity_vetoes_delayed_advance(self):
        from tools.window_seed.tests.mission.test_pane_recheck import PaneRecheckTest
        for strict in (False, True):
            h = PaneRecheckTest()
            h.select()
            h.tick()
            h.tick()
            h.tick(key="k")
            h.tick(precise=False)
            h.host.veto_prediction(dict(via="yolo", t=1.4, obs=far(7, angle=0.),
                                        fit_reason="fit", far_strict_range=strict))
            cmd = h.tick(stamp=1.3, precise=False)
            self.assertEqual(bool(any(cmd["v"])), strict)

    def test_weak_preview_before_handoff_prevents_old_lock(self):
        from tools.window_seed.tests.mission.test_pane_recheck import PaneRecheckTest
        h = PaneRecheckTest()
        h.select()
        h.tick()
        h.tick()
        h.tick(key="k")
        h.tick(None)
        h.host.veto_prediction(dict(via="yolo", t=1.4, obs=far(7, angle=0.), fit_reason="fit"))
        cmd = h.tick(seq=6, stamp=1.2)
        self.assertFalse(any(cmd["v"]))
        self.assertEqual(h.host.stage, "PENDING")
        self.assertIsNone(h.host.control)

    def test_consecutive_same_pane_baselines_allow_only_lateral_motion(self):
        from tools.window_seed.tests.mission.test_pane_recheck import PaneRecheckTest
        for offset in (0., .24):
            h = PaneRecheckTest()
            h.select()
            h.tick()
            h.tick()
            h.tick(key="k")
            h.tick(None)
            preview = far(7, angle=0., center=[offset, 0., 8.], box_ray=[offset/8., 0., 1.])
            h.host.veto_prediction(dict(via="yolo", t=1.4, obs=preview, fit_reason="fit"))
            frame = dict(seq=6, t=pose(6)["t"], via="yolo", obs=far(6, angle=0.), fit_reason="fit",
                         raw_quad=[[100, 100], [180, 100], [180, 210], [100, 210]],
                         right_quad=[[94, 100], [174, 100], [174, 210], [94, 210]],
                         disp=[6.] * 4)
            cmd = h.host.update(pose(7), frame, visible_pane=True)
            self.assertFalse(any(cmd["v"][1:]))
            self.assertEqual(bool(cmd["v"][0]), not offset)
            self.assertFalse(cmd["arrived"])

    def test_lateral_only_no_votes_no_history_no_rearm(self):
        a = Approach(dry_run=True, hover=object())
        distance = 0.
        for i in range(16):
            packets = [] if 1 <= i <= 5 else [(i, far(i))]
            cmd, _, frozen = a.step(pose(i), packets, measured_quad=True)
            if i == 0:
                self.assertEqual(cmd["reason"], "far_baseline")
                self.assertLess(cmd["v"][0], 0.)
            if 1 <= i <= 5 or i >= 8:
                self.assertFalse(any(cmd["v"]))
            self.assertFalse(frozen or cmd["arrived"] or any(cmd["v"][1:]))
            self.assertLessEqual(np.linalg.norm(cmd["v"]), .3)
            distance += .2 * abs(cmd["v"][0])
        self.assertLessEqual(distance, .14)
        self.assertFalse(a.control.ranges or a.control.headings or a.control.arrival_votes)
        self.assertIsNone(a.control.identity)
        self.assertIsNone(a.coarse)

    def test_neither_plane_can_override_veto(self):
        for changes in (dict(guard_plane=None), dict(hits=4), dict(sigma_d=-.1),
                        dict(guard_plane=[[0., 0., 6.1], [0., 0., -1.]]),
                        dict(center=[0., 0., 6.2], z=6.2), dict(precise=True),
                        dict(coarse_only=False), dict(identity_only=True),
                        dict(sigma_a=10.1), dict(sigma_d=.51), dict(z=None)):
            a = Approach(dry_run=True, hover=object())
            cmd, _, _ = a.step(pose(0), [(0, far(0, **changes))], measured_quad=True)
            self.assertEqual(cmd["stage"], "hold", changes)
            self.assertIsNone(a.control.far_probe)
            self.assertIsNone(a.control.lock)

    def test_expired_missing_quad_or_after_precision(self):
        for i, measured in ((0, False), (3, True)):
            a = Approach(dry_run=True, hover=object())
            cmd, _, _ = a.step(pose(i), [(0, far(0))], measured_quad=measured)
            self.assertEqual(cmd["stage"], "hold")
        a = Approach(dry_run=True, hover=object())
        a.step(pose(0), [(0, fit(0, center=[0., 0., 8.], z=8.))], measured_quad=True)
        self.assertIsNotNone(a.control.identity)
        cmd, _, _ = a.step(pose(1), [(1, far(1))], measured_quad=True)
        self.assertEqual(cmd["stage"], "hold")
        self.assertIsNone(a.control.far_probe)

    def test_short_baseline_on_weak_axis(self):
        for yaw, pitch, axis in ((.6, 2., 1), (2., .6, 0)):
            a = Approach(dry_run=True, hover=object())
            sample = fit(0, precise=False, parallax=.12, sigma_yaw=yaw, sigma_pitch=pitch)
            cmd, _, _ = a.step(pose(0), [(0, sample)], measured_quad=True)
            self.assertEqual(cmd["stage"], "probe")
            self.assertAlmostEqual(cmd["v"][axis], .08)
            self.assertAlmostEqual(cmd["v"][1-axis], 0.)
            self.assertFalse(cmd["arrived"])

    def test_weak_pitch_from_eight_metres_without_lock(self):
        a = Approach(dry_run=True, hover=object())
        p = np.zeros(3)
        for i in range(55):
            ray = (np.array([0., 0., 8.]) - p).tolist()
            sample = fit(i, p=p.tolist(), center=[0., 0., 8.], box_ray=ray, ray=ray,
                         z=ray[2], precise=False, sigma_a=2., sigma_pitch=2., sigma_yaw=.6)
            cmd, _, _ = a.step(pose(i, p=p.tolist()), [(i, sample)], measured_quad=True)
            p += .2 * np.asarray(cmd["v"])
            self.assertFalse(cmd["arrived"])
        self.assertAlmostEqual(p[0], 0.)
        self.assertAlmostEqual(p[1], .08, places=4)
        self.assertAlmostEqual(8.-p[2], 4.45, places=3)
        self.assertIsNone(a.control.lock)
