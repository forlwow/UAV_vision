"""仅测试离线交接、延时和传感独立性。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from tools.window_seed import near_replay
else:
    import near_replay

from vb09.perception.window.guidance_link import Approach, compensate


def pose(i, **extra):
    state = dict(t=.2*i, p=[0., 0., 0.], yaw=0., dt=.2, v=[0.]*3, pose_ok=True,
                 R=np.diag([1., -1., 1.]).tolist())
    return dict(state, **extra)


def fit(i, **extra):
    data = dict(pose(i), center=[0., 0., 4.], normal=[0., 0., -1.], precise=True,
                parallax=.9, hits=6, sigma_d=.03, sigma_a=.55, z=4., seen=True,
                optical=[0., 0., 1.], box_ray=[0., 0., 1.], ray=[0., 0., 1.])
    return dict(data, **extra)


class LinkTest(unittest.TestCase):
    def test_offline_only_and_no_implicit_blind(self):
        with self.assertRaises(ValueError):
            Approach(dry_run=False)
        with self.assertRaises(ValueError):
            Approach(dry_run=True, max_age_s=.8)
        g = Approach(dry_run=True)
        for i in range(12):
            cmd, _, freeze = g.step(pose(i), [(i, fit(i))])
            self.assertFalse(freeze or g.blind)
        self.assertTrue(cmd["arrived"])

    def test_off_axis_first_turn_no_translation_then_exit_hysteresis(self):
        for sign in (-1., 1.):
            g = Approach(dry_run=True)
            for i, x in enumerate([.4, .13, .055]):
                sample = fit(i, box_ray=[sign*x, 0., 1.], center=None, normal=None)
                cmd, _, _ = g.step(pose(i), [(i, sample)])
                if i < 2:
                    self.assertEqual(cmd["stage"], "center")
                    self.assertEqual(cmd["v"], [0.]*3)
                    self.assertGreater(sign*cmd["yaw_rate"], 0.)
                else:
                    self.assertNotEqual(cmd["stage"], "center")

    def test_compensation_subtracts_motion_preserves_independent_ray(self):
        old = fit(0, center=[.05, 0., 4.])
        new = compensate(old, pose(2, p=[.2, 0., .3]))
        self.assertAlmostEqual(new["z"], 3.7)
        self.assertAlmostEqual(new["box_ray"][0]/new["box_ray"][2], -.2/3.7)
        self.assertAlmostEqual(new["ray"][0]/new["ray"][2], -.15/3.7)
        self.assertEqual((new["capture_t"], new["t"], old["z"]), (0., .4, 4.))
        with self.assertRaisesRegex(ValueError, "uncompensated_motion"):
            compensate(dict(old, z=None), pose(2, p=[.2, 0., 0.]))

    def test_old_reordered_and_future_packets_do_not_arm(self):
        g = Approach(dry_run=True, blind_target_m=1.)
        cmd, src, _ = g.step(pose(4), [(1, fit(0)), (4, fit(3)), (2, fit(2)), (6, fit(5))])
        self.assertEqual(src, 4)
        for i in range(5, 10):
            cmd, src, frozen = g.step(pose(i), [(4, fit(3)), (i-4, fit(i-4))])
            self.assertIsNone(src)
            self.assertFalse(frozen)
            self.assertEqual(cmd["v"], [0.]*3)
            self.assertEqual(cmd["reason"], "await_fresh_frame")

    def test_loss_does_not_trigger_blind_and_pose_reset_latches(self):
        for broken in (None, pose(3, quality=.2), pose(3, reset=True),
                       pose(3, reset_id=5), pose(3, pose_t=.01), pose(3, pose_ok=False)):
            g = Approach(dry_run=True, blind_target_m=1.)
            for i in range(3):
                cmd, _, frozen = g.step(pose(i), [(i, fit(i))])
                self.assertFalse(cmd["arrived"] or frozen)
            g.step(broken)
            self.assertEqual(g.step(pose(4), [(4, fit(4))])[0]["reason"], "restart_after_pose_loss")
            self.assertFalse(g.blind)
        g = Approach(dry_run=True, blind_target_m=2.)
        for i in range(3):
            g.step(pose(i), [(i, fit(i))])
        cmd, _, frozen = g.step(pose(3), [(3, fit(3, seen=False))])
        self.assertFalse(frozen or g.blind)
        self.assertEqual(cmd["reason"], "missing_target")

    def test_pose_only_after_switch_ignores_queue(self):
        g = Approach(dry_run=True, blind_target_m=2.)
        for i in range(4):
            cmd, _, frozen = g.step(pose(i+2), [(i, fit(i))])
            self.assertFalse(cmd["arrived"])
        self.assertTrue(g.blind and frozen)
        self.assertEqual(cmd["v"], [0.]*3)
        original = g.terminal.anchor
        cmd, src, event = g.step(pose(6), [(6, fit(6, center=[3., 0., .1]))])
        self.assertEqual(cmd["stage"], "blind")
        self.assertTrue(cmd["estimate_only"])
        self.assertEqual(g.terminal.anchor, original)
        self.assertIsNone(src)
        self.assertFalse(event)
        self.assertEqual(g.step(None)[0]["stage"], "blind_abort")
        self.assertEqual(g.step(pose(8))[0]["stage"], "blind_abort")

    def test_manifest_delay_and_no_image_access_after_freeze(self):
        def observe(a, b, sensor, *args, **kwargs):
            return fit(round(sensor["t"]*5)), {}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.json"
            rows = [dict(t_cap=.2*i, delay_ms=200, pose=pose(i)) for i in range(8)]
            data = dict(camera=dict(size=[960, 540], fx=800., cx=480., cy=270., baseline=.06),
                        period_s=.2, frames=rows)
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                list(near_replay.replay(path, target_m=2.))
            with self.assertRaisesRegex(ValueError, "missing_blind_target"):
                list(near_replay.replay(path, target_m=None, dry_run=True))
            with patch.object(near_replay, "_pair", return_value=(None, None)) as read, \
                    patch.object(near_replay.GuidanceObserver, "observe", side_effect=observe):
                out = list(near_replay.replay(path, target_m=2., dry_run=True))
            self.assertEqual(read.call_count, 5)
            self.assertIsNone(out[0]["source_seq"])
            self.assertEqual(out[4]["source_seq"], 4)
            self.assertTrue(out[4]["freeze"])
            self.assertTrue(all(x["phase"] == "blind" and x["source_seq"] is None for x in out[5:]))
            self.assertFalse(any(x["published"] for x in out))
            for broken in (rows[:5] + [dict(rows[5], pose=None)] + rows[6:],
                           rows[:5] + rows[6:]):
                path.write_text(json.dumps(dict(data, frames=broken)))
                with patch.object(near_replay, "_pair", return_value=(None, None)) as read, \
                        patch.object(near_replay.GuidanceObserver, "observe", side_effect=observe):
                    stopped = list(near_replay.replay(path, target_m=2., dry_run=True))
                self.assertEqual(read.call_count, 5)
                self.assertTrue(all(x["guidance"]["stage"] == "blind_abort" and
                                    x["guidance"]["v"] == [0.]*3 for x in stopped[5:]))
            rows[0]["delay_ms"] = -10
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "invalid_delay"):
                list(near_replay.replay(path, target_m=2., dry_run=True))


if __name__ == "__main__":
    unittest.main()
