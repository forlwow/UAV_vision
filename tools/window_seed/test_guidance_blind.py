"""盲段只用合成的本地位姿。无图像、设备或飞行层依赖。"""
from math import cos, radians, sin
from pathlib import Path
import sys
import unittest

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vb09.perception.window.guidance import WindowGuidance
from vb09.perception.window.guidance_blind import BlindTerminal


def pose(i, **changes):
    row = dict(t=.2*i, dt=.2, p=[0., 0., 0.], v=[0., 0., 0.], yaw=0., pose_ok=True)
    return dict(row, **changes)


def view(i, **changes):
    return dict(pose(i, center=[0., 0., 4.], normal=[0., 0., -1.], seen=True,
                     hits=7, sigma_d=.03, sigma_a=.55), **changes)


def command(stage):
    return dict(stage=stage, arrived=stage == "arrived")


def locked(target=1., switch=4., yaw=0., **health):
    g = BlindTerminal(target_m=target, switch_m=switch, dry_run=True)
    facing = np.array([sin(radians(yaw)), 0., cos(radians(yaw))])
    for i, stage in enumerate(("refine", "refine", "arrived", "refine")):
        g.observe(view(i, center=facing*switch, normal=-facing, yaw=yaw, **health),
                  command(stage))
    if not g.active:
        raise AssertionError(g.reason)
    return g


class BlindTerminalTest(unittest.TestCase):
    def test_explicit_and_independent(self):
        for options in (dict(target_m=1.), dict(target_m=2., dry_run=1),
                        dict(target_m=.99, dry_run=True), dict(target_m=3.01, dry_run=True),
                        dict(target_m=True, dry_run=True), dict(target_m=3., switch_m=3.2,
                                                               dry_run=True)):
            with self.assertRaises(ValueError):
                BlindTerminal(**options)
        self.assertEqual((WindowGuidance().target, WindowGuidance().safety), (4., 3.))
        g = BlindTerminal(target_m=1.5, dry_run=True)
        self.assertFalse(g.active)
        self.assertEqual(g.step(pose(1))["stage"], "blind_wait")
        self.assertIsNone(g.anchor)

    def test_first_report_and_maintain_never_authorize(self):
        g = BlindTerminal(target_m=2.5, dry_run=True)
        for i in range(4):
            self.assertFalse(g.observe(view(i), command("refine")))
        self.assertFalse(g.observe(view(4), command("arrived")))
        self.assertFalse(g.observe(view(5), command("maintain")))
        self.assertFalse(g.observe(view(6), command("maintain")))
        # 新拟合证据，低视差复核也可由上游已锁定的控制器认可。
        self.assertTrue(g.observe(view(7, precise=False, parallax=.1), command("refine")))
        self.assertEqual(g.anchor["samples"], 6)

    def test_delay_limit_monotonicity_and_no_replayed_frames(self):
        for delay in (0., .2, .4, .8):
            g = BlindTerminal(target_m=1., dry_run=True)
            for i in range(5, 9):
                g.observe(view(i, capture_t=.2*i-delay), command("arrived"))
            self.assertEqual(g.active, delay <= .4)
        g = BlindTerminal(target_m=1., dry_run=True)
        for i in range(5):
            self.assertFalse(g.observe(view(i, capture_t=0.), command("arrived")))
        self.assertEqual(g.reason, "stale_observation")

    def test_requires_stable_same_window_and_pose(self):
        for change in [dict(center=[.15, 0., 4.]), dict(center=[0., .13, 4.]),
                       dict(center=[0., 0., 4.11]), dict(yaw=2.), dict(seen=False),
                       dict(v=[.19, 0., 0.]), dict(sigma_d=.06), dict(sigma_a=1.1),
                       dict(hits=4), dict(quality=.2), dict(reset=True)]:
            g = BlindTerminal(target_m=2., dry_run=True)
            for i in range(5):
                self.assertFalse(g.observe(view(i, **change), command("arrived")), change)
        g = BlindTerminal(target_m=2., dry_run=True)
        for i in range(12):
            # 逐帧都落在门限内，却来回跳变，或里程计原点切换。
            self.assertFalse(g.observe(view(i, center=[(-1)**i*.08, 0., 4.]),
                                       command("arrived")))
            self.assertFalse(g.active)

    def test_frozen_anchor_and_blind_input_isolation(self):
        g, control = locked(), locked()
        copy = g.anchor
        copy["center"][2] = 200.
        self.assertEqual(g.anchor["center"][2], 4.)
        self.assertFalse(g.observe(view(4, center=[0., 0., 50.]), command("arrived")))
        # 即使上游误带视觉字段也不能改变盲段输出。
        out = g.step(pose(4, center=[1., 3., 8.], normal=[0., 1., 0.],
                          ray=None, seen=False, z=.1, angle=34.))
        self.assertEqual(out, control.step(pose(4)))
        self.assertTrue(out["estimate_only"])
        self.assertFalse(out["arrived"])

    def assertAborted(self, g, sample, reason):
        cmd = g.step(sample)
        self.assertTrue(g.aborted)
        self.assertEqual(cmd["stage"], "blind_abort")
        self.assertEqual(cmd["reason"], reason)
        self.assertFalse(cmd["arrived"])
        self.assertEqual(cmd["v"], [0., 0., 0.])
        self.assertEqual(cmd["yaw_rate"], 0.)
        self.assertEqual(g.step(pose(40)), cmd)

    def test_stop_on_reset_even_without_id_or_after_recovery(self):
        self.assertAborted(locked(), pose(4, reset=True), "pose_reset")
        self.assertAborted(locked(reset_id=1), pose(4, reset_id=2), "pose_reset")
        self.assertAborted(locked(world_id="a"), pose(4, world_id="b"), "pose_reset")

    def test_abort_on_invalid_stale_or_inconsistent_odometry(self):
        for obs, reason in [
                (None, "invalid_pose"), (pose(4, pose_ok=False), "invalid_pose"),
                (pose(4, yaw=np.inf), "invalid_pose"), (pose(4, quality=.64), "low_quality"),
                (pose(4, pose_t=.5), "stale_pose"), (pose(3), "pose_gap"), (pose(5), "pose_gap"),
                (pose(4, p=[.15, 0., 0.]), "pose_jump"), (pose(4, yaw=5.), "pose_jump"),
                (pose(4, v=[0., 0., .84]), "overspeed")]:
            self.assertAborted(locked(), obs, reason)
        self.assertAborted(locked(quality=.90), pose(4), "missing_health")
        self.assertAborted(locked(visual=[0.]*3), pose(4, visual=[0., 0., .15]),
                           "odometry_conflict")
        self.assertAborted(locked(baro=2.), pose(4, baro=2.4), "barometer_conflict")

    def test_integral_check_catches_small_repeated_slip(self):
        g = locked()
        for i in range(4, 7):
            self.assertFalse(g.step(pose(i, v=[0., 0., .25]))["arrived"])
        self.assertAborted(g, pose(7, v=[0., 0., .25]), "velocity_conflict")

    def test_limits_time_and_cumulative_motion(self):
        g = locked(3., 3.5)
        for i in range(4, 36):
            cmd = g.step(pose(i))
        self.assertEqual(cmd["reason"], "timeout")
        g = locked(3., 3.5)
        p = v = 0.
        for i in range(4, 36):
            speed = .55 * sin((i-3)*np.pi/3)
            p += .1 * (v+speed)
            v = speed
            cmd = g.step(pose(i, v=[v, 0., 0.], p=[p, 0., 0.]))
            if g.aborted:
                break
        self.assertEqual(cmd["reason"], "travel_limit")

    def test_insufficient_braking_margin_stops_before_target(self):
        g = locked(3., 3.5)
        for i in range(1, 5):
            z = .018*i*i
            cmd = g.step(pose(i+3, p=[0., 0., z], v=[0., 0., .18*i]))
            if g.aborted:
                break
        self.assertGreater(3.5-z, 3.)
        self.assertEqual(cmd["reason"], "braking_margin")
        self.assertEqual(cmd["v"], [0., 0., 0.])

    def test_pose_only_feedback_across_distances_and_headings(self):
        for switch in (3.5, 4.):
            for target in (1., 1.5, 2., 2.5, 3.):
                for yaw in (-45., 0., 45.):
                    with self.subTest(switch=switch, target=target, yaw=yaw):
                        self._run(switch, target, yaw)

    def _run(self, switch, target, yaw):
        g = locked(target, switch, yaw)
        p, v = np.zeros(3), np.zeros(3)
        since = None
        for i in range(4, 75):
            cmd = g.step(pose(i, p=p, v=v, yaw=yaw))
            self.assertFalse(g.aborted, g.reason)
            self.assertTrue(cmd["estimate_only"])
            self.assertLessEqual(np.linalg.norm(cmd["v"]), .480001)
            self.assertLessEqual(abs(cmd["yaw_rate"]), 5.)
            if cmd["arrived"]:
                self.assertEqual(cmd["stage"], "blind_hold")
                if since is None:
                    since = i
                elif i - since >= 5:
                    break
            nxt = .5 * (v + cmd["v"])
            p += .1 * (v+nxt)
            v = nxt
        self.assertIsNotNone(since)
        self.assertAlmostEqual(cmd["d_m"], target, delta=.04)
        self.assertAlmostEqual(np.linalg.norm(p), switch - target, delta=.04)


if __name__ == "__main__":
    unittest.main()
