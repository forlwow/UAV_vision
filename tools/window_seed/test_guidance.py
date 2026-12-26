"""纯几何单元测试。构造传感器读数，不渲染场景，不访问设备。"""
from math import atan2, cos, degrees, radians, sin
from pathlib import Path
import sys
import unittest

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vb09.perception.window.guidance import WindowGuidance


def frame(i, **changes):
    row = dict(t=.2*i, dt=.2, p=[0., 0., 0.], v=[0., 0., 0.], yaw=0.,
               pose_ok=True, seen=True, ray=[0., 0., 1.])
    return dict(row, **changes)


def fitted(i, d=4., **changes):
    row = frame(i, center=[0., 0., d], normal=[0., 0., -1.], precise=True,
                sigma_d=.04, sigma_a=.7, hits=5, parallax=.75, z=d)
    return dict(row, **changes)


class GuidanceTest(unittest.TestCase):
    def assertHold(self, result):
        self.assertEqual(result["stage"], "hold")
        self.assertEqual(result["v"], [0., 0., 0.])
        self.assertEqual(result["yaw_rate"], 0.)
        self.assertFalse(result["arrived"])

    def test_invalid_and_stale_inputs_fail_closed(self):
        for obs in [None, {}, frame(0), frame(0, pose_ok=False, z=10.),
                    frame(0, p=[0., np.nan, 0.], z=10.), frame(0, ray=[0.]*3, z=10.),
                    frame(0, dt=0., z=10.), frame(0, yaw=180., z=10.)]:
            self.assertHold(WindowGuidance().step(obs))
        g = WindowGuidance()
        g.step(fitted(0))
        self.assertHold(g.step(fitted(0)))
        self.assertHold(g.step(fitted(1, seen=False)))
        with self.assertRaises(ValueError):
            WindowGuidance(target_m=3., safety_m=3.)

    def test_plane_distance_and_braking_margin(self):
        self.assertHold(WindowGuidance().step(fitted(0, z=2.95)))
        self.assertHold(WindowGuidance().step(fitted(0, 3.8, normal=[-.66, 0., -.75])))
        self.assertHold(WindowGuidance().step(fitted(0, 3.6, v=[0., 0., 1.2])))
        retreat = WindowGuidance().step(fitted(0, 3.6))
        self.assertLess(retreat["v"][2], 0.)

    def test_view_only_needs_consistent_side_and_is_bounded(self):
        for sign in (-1, 1):
            g = WindowGuidance()
            self.assertHold(g.step(frame(0, angle=40.*sign)))
            cmd = g.step(frame(1, angle=39.*sign))
            self.assertEqual(cmd["reason"], "view_only")
            self.assertLess(sign * cmd["v"][0], 0.)
            self.assertEqual(cmd["v"][2], 0.)
            self.assertGreater(sign * cmd["yaw_rate"], 0.)
            self.assertHold(g.step(frame(2, angle=-40.*sign)))
            self.assertHold(g.step(frame(3, angle=39.*sign, p=[-.95*sign, 0., 0.])))
        g = WindowGuidance()
        for i in range(4):
            self.assertHold(g.step(frame(i, angle=4.)))

    def test_tighter_fit_gates_near_glass(self):
        for d, sd, sa in [(9., .50, 10.), (6., .25, 5.), (4.8, .15, 3.)]:
            obs = fitted(0, d, precise=False, z=None, sigma_d=sd, sigma_a=sa)
            self.assertNotEqual(WindowGuidance().step(obs)["stage"], "hold")
            for change in [dict(sigma_d=sd+.01), dict(sigma_a=sa+.01)]:
                self.assertHold(WindowGuidance().step(dict(obs, **change)))

    def test_no_arrival_on_low_quality_or_unconfirmed_fit(self):
        for change in [dict(hits=4), dict(parallax=.74), dict(precise=False),
                       dict(sigma_d=.081), dict(sigma_a=1.51), dict(yaw=1.1),
                       dict(center=[.11, 0., 4.]), dict(ray=[0., .03, 1.]),
                       dict(center=[0., 0., 4.11])]:
            g = WindowGuidance()
            for i in range(5):
                self.assertFalse(g.step(fitted(i, **change))["arrived"], change)

    def test_geometry_margin_for_frame_depth(self):
        # 基础引导估计侧保留 5 cm 余量，FPV 首次停车和外部真值评分另行检查。
        for d, expected in [(3.949, False), (3.951, True), (4.049, True), (4.051, False)]:
            g = WindowGuidance()
            for i in range(3):
                cmd = g.step(fitted(i, d))
            self.assertEqual(cmd["arrived"], expected, d)

    def test_short_loss_then_live_reconfirmation(self):
        g = WindowGuidance()
        for i in range(3):
            cmd = g.step(fitted(i))
            self.assertEqual(cmd["arrived"], i == 2)
        self.assertHold(g.step(frame(3, seen=False)))
        # 初次锁定已经具备横向基线，悬停时同窗新拟合可小视差复核。
        for i in range(4, 7):
            cmd = g.step(fitted(i, precise=False, parallax=.05))
            self.assertEqual(cmd["arrived"], i == 6)

    def test_docked_never_restarts_probing_on_fit_loss(self):
        g = WindowGuidance()
        for i in range(3):
            cmd = g.step(fitted(i))
        self.assertTrue(cmd["arrived"])
        for i in range(3, 12):
            cmd = g.step(frame(i, z=4.03))
            self.assertEqual(cmd["stage"], "maintain")
            self.assertFalse(cmd["arrived"])
            self.assertLessEqual(np.linalg.norm(cmd["v"]), .20)
            self.assertAlmostEqual(cmd["v"][0], 0.)
        self.assertHold(g.step(frame(12)))  # 必须有当前帧实测距离
        self.assertHold(g.step(frame(13, z=4.03)))  # 两秒内的修正未续期
        self.assertHold(g.step(frame(14, z=4.03, angle=0.)))
        self.assertFalse(g.step(fitted(15))["arrived"])

    def test_first_unqualified_ray_does_not_trigger_probe(self):
        g = WindowGuidance()
        self.assertHold(g.step(frame(0, z=7., angle=.2)))
        cmd = g.step(frame(1, z=7., angle=0.))
        self.assertEqual(cmd["stage"], "approach")
        self.assertLess(abs(cmd["v"][0]), .001)  # 0.1° 的小法向投影
        self.assertGreater(cmd["v"][2], 0.)

    def test_low_parallax_recheck_expires_after_two_seconds(self):
        for frame_gap in (10, 11):
            g = WindowGuidance()
            g.step(fitted(0))
            for j in range(1, frame_gap):
                cmd = g.step(frame(j, z=4.02))
                self.assertFalse(cmd["arrived"])
                self.assertEqual(cmd["stage"], "maintain")
            cmd = g.step(fitted(frame_gap, precise=False, parallax=.6))
            self.assertFalse(cmd["arrived"])
            if frame_gap == 10:
                self.assertEqual(cmd["stage"], "refine")
            else:
                self.assertEqual(cmd["stage"], "probe")
                self.assertLessEqual(abs(cmd["v"][0]), .08)

    def test_probe_stays_within_short_baseline_at_goal(self):
        g = WindowGuidance()
        x = 0.
        for i in range(40):
            cmd = g.step(frame(i, z=4., angle=0., p=[x, 0., 0.]))
            self.assertFalse(cmd["arrived"])
            self.assertLessEqual(abs(cmd["v"][0]), .08)
            x += cmd["v"][0] * .2
            self.assertLessEqual(x, .080001)
        self.assertGreater(x, .06)

    def test_missing_direction_is_not_treated_as_frontal(self):
        g = WindowGuidance()
        p = np.zeros(3)
        v = np.zeros(3)
        n = np.array([sin(radians(45.)), 0., cos(radians(45.))])
        center = np.array([0., 0., 7.])
        for i in range(50):
            q = center - p
            cmd = g.step(frame(i, z=q[2], ray=q, p=p, v=v))
            self.assertFalse(cmd["arrived"])
            v = np.array(cmd["v"])
            p += .2*v
            self.assertGreater((center - p) @ n, 3.)
            self.assertLess(abs(p[0]), .30)

    def test_synthetic_feedback(self):
        # 单独验证速度符号、坐标变换、末段复核和时间预算。双目和图像误差
        # 仍需独立的 Unity 试验。此处仅模拟速度跟踪滞后和两个短缺测点。
        for d in (7., 10.):
            for angle in (-40., -20., 0., 20., 40.):
                for height in (-.9, 0., .9):
                    with self.subTest(d=d, angle=angle, height=height):
                        self._approach(d, angle, height)

    def _approach(self, d, angle, height):
        g = WindowGuidance()
        a = radians(angle)
        forward = np.array([sin(a), 0., cos(a)])
        right = np.array([cos(a), 0., -sin(a)])
        center = np.array([0., 0., d/cos(a)])
        p, v = np.array([0., height, 0.]), np.zeros(3)
        yaw = 0.
        for i in range(80):
            q = center - p
            side = angle - degrees(atan2(q[0], q[2]))
            z = q[0]*sin(radians(yaw)) + q[2]*cos(radians(yaw))
            obs = frame(i, p=p, v=v, yaw=yaw, z=z, ray=q, angle=side, seen=i not in (6, 21))
            if abs(side) < 25. and i >= 5:
                near = q @ forward < 5.
                obs.update(center=center, normal=-forward, parallax=.8, hits=6, precise=near,
                           sigma_d=.04 if near else .15, sigma_a=.8 if near else 3.)
            cmd = g.step(obs)
            want = np.array(cmd["v"])
            self.assertLessEqual(np.linalg.norm(want), 1.300001)
            self.assertLessEqual(abs(cmd["yaw_rate"]), 20.)
            if cmd["stage"] != "hold":
                self.assertLessEqual(np.linalg.norm(want - v), .500001)
            v = .28*v + .72*want
            p = p + .2*v
            yaw += .2*cmd["yaw_rate"]
            self.assertGreater((center - p) @ forward, 3.)
        self.assertTrue(cmd["arrived"])
        self.assertAlmostEqual((center - p) @ forward, 4., delta=.10)
        self.assertAlmostEqual((center - p) @ right, 0., delta=.10)
        self.assertAlmostEqual(p[1], 0., delta=.10)
        self.assertAlmostEqual(yaw, angle, delta=1.)


if __name__ == "__main__":
    unittest.main()
