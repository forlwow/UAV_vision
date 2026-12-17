"""主高度闭环、指令仲裁、档案和故障回归。仅使用进程内 ROS 桩。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim" / "stubs"), str(ROOT), str(ROOT / "tools")]

from height_protection_test import (F, GroundClearanceInput, HeightConfig, HeightControl, HeightFault,
                                    MissionCtx, PX4_SETTINGS, SetpointState, estimate, launcher, observation)
from vb09.flight.laser_hold import LaserHold
from vb09.flight.steps.base import StepBack


class LaserTests(unittest.TestCase):
    def setUp(self):
        self.cfg = HeightConfig.from_knobs(dict(agl_primary="全局", agl_surface="短草地"))
        self.filter = LaserHold(self.cfg)
        self.ref = ("patrol", 10.)
        self.obs = observation(0., 1.6)
        self.est = estimate(z=11.5)
        self.sp, self.pub = SetpointState(), Mock()
        self.sp.set_zhold_mode(1., 2., 11.5, .8, .32, -.1, laser_ref=self.ref)
        self.source = GroundClearanceInput(lambda: self.obs, (.05, 5.), (.05, .2))
        self.control = self.make(self.cfg)

    def make(self, cfg):
        h = HeightControl(cfg, self.source, lambda _: self.est)
        h.policy.initialize(self.est, .1)
        return h

    def sample(self, t, h=1.6, local=11.5, ref=None, target=11.5):
        return self.filter.update(t, ref or self.ref, target, .1, observation(t, h),
                                  estimate(z=local), (.05, 5.))

    def publish(self, t, seg="patrol_transit", *, phase="gate", takeover=None, land=False):
        with patch("vb09.flight.height_control.time.monotonic", return_value=t):
            self.control.publish(self.pub, self.sp, phase, seg, takeover, land, 15.)
        return self.control.latest

    def test_drift_without_real_motion_and_grass(self):
        for i in range(80):
            h = .5 if i in (15, 35, 36) else 1.6 + .01 * (-1) ** i
            self.assertEqual(self.sample(i / 30., h, 11.5 + min(.5, i / 120.)), 0.)
        self.assertAlmostEqual(self.filter.target, 1.6)
        self.assertIsNone(self.filter.fault)

    def test_true_vertical_disturbance_and_washout(self):
        for sign in (1, -1):
            self.filter.leave()
            h, v = 1.6, 0.
            for i in range(240):
                # 前 2 s 叠加 0.25 m/s 外扰。简化一阶速度响应，局部 Z 完全不变。
                cmd = self.sample(i / 30., h)
                self.assertLessEqual(abs(cmd), .35)
                v += (cmd - v) / 6.
                h += (v + (sign * .25 if i < 60 else 0.)) / 30.
                if i == 59:
                    self.assertLess(sign * cmd, -.15)
                    self.assertLess(abs(h - 1.6), .23)
            self.assertLess(abs(h - 1.6), .04)
            self.assertIsNone(self.filter.fault)

    def test_sustained_obstruction_timeout_and_latch(self):
        for i in range(30):
            self.assertEqual(self.sample(i / 30., 1.6 if i < 8 else .3), 0.)
        self.assertTrue(self.filter.fault)
        self.filter.leave()
        self.assertEqual(self.sample(3., 1.8), 0.)
        self.assertTrue(self.filter.fault)

    def test_frozen_values_with_advancing_stamps(self):
        for i in range(50):
            t = i / 30.
            self.filter.update(t, self.ref, 11.5, .1, observation(t, 1.4),
                               estimate(z=11.5 + t * .2, vz=.2), (.05, 5.))
        self.assertIn("无进展", self.filter.fault)
        self.assertEqual(self.filter.vz, 0.)

    def test_waypoint_range_includes_mount_and_protection(self):
        route = dict(outbound=[dict(id="P1", z_m=2.3)])
        self.assertIsNone(self.cfg.patrol_range_error(route, (.05, 2.5), .1))
        self.assertIn("P1", self.cfg.patrol_range_error(route, (.05, 2.5), .22))
        cfg = HeightConfig(agl_primary="仅巡逻", agl_mode="启用", agl_max_enable="启用")
        self.assertIn("P1", cfg.patrol_range_error(route, (.05, 12.), .1))

    def test_protection_and_emergency_override_laser(self):
        self.control = self.make(HeightConfig(agl_primary="仅巡逻", agl_mode="启用", agl_max_enable="启用"))
        self.obs = observation(.01, 2.6)
        frame = self.publish(.01)
        self.assertEqual(frame["effective"]["mode"], "XY_HOLD_VZ")
        self.assertLess(frame["effective"]["vz"], 0.)
        self.assertEqual(self.publish(.02, land=True)["effective"]["vz"], 0.)
        self.control = self.make(self.cfg)
        frame = self.publish(.03, land=True)
        self.assertEqual(frame["effective"]["vz"], 0.)
        self.assertIsNone(frame["effective"]["vx"])

    def test_repeated_stamp_and_no_first_sample(self):
        for h in (1.6, None):
            self.setUp()
            self.obs = observation(0., h)
            for i in range(26):
                self.publish(i * .02)
            with self.assertRaises(HeightFault):
                self.control.decision()
            self.assertEqual(self.control.latest["effective"]["mode"], "XY_HOLD_VZ")

    def test_short_gap_and_time_reversal(self):
        for i in range(10):
            self.sample(i / 30., 1.5)
        self.assertGreater(self.filter.vz, 0.)
        self.assertEqual(self.sample(.35, None), 0.)
        for i in range(4):
            self.assertEqual(self.sample(.38 + i / 30., 1.5), 0.)
        self.assertGreater(self.sample(.52, 1.5), 0.)
        self.assertEqual(self.sample(.5, 1.5), 0.)
        self.assertTrue(self.filter.fault)

    def test_dock_captures_local_offset_once(self):
        for i in range(24):
            self.assertEqual(self.sample(i / 30., 1.8, 11.5 if i < 6 else 12., ("dock", None)), 0.)
        self.assertAlmostEqual(self.filter.target, 1.8)

    def test_manual_bounds_referenced_to_ground_after_local_drift(self):
        for i in range(10):
            self.sample(i / 30., 1.6, local=12., ref=("manual", None), target=12.)
        datum = self.filter.snapshot()["datum_z"]
        self.assertAlmostEqual(datum, 10.5)
        self.sample(.34, 1.6, local=12.5, ref=("manual", None), target=datum + .5)
        self.assertAlmostEqual(self.filter.target, .6)
        self.assertEqual(self.filter.snapshot()["datum_z"], datum)

    def test_preserve_xy_and_yaw_no_duplicate_publish(self):
        for i in range(24):
            self.obs = observation(i / 30., 1.5)
            r = self.publish(i / 30.)
        self.assertEqual(self.pub.publish.call_count, 24)
        self.assertEqual(r["requested"]["pz"], 11.5)
        self.assertIsNone(r["effective"]["pz"])
        self.assertGreater(r["effective"]["vz"], 0.)
        for key in ("px", "py", "vx", "vy", "yaw"):
            self.assertEqual(r["requested"][key], r["effective"][key])
        self.sp.set_zhold_mode(1., 2., 12., .8)
        self.assertEqual(self.publish(1., "wait")["effective"]["pz"], 12.)

    def test_no_override_of_vision_dash_brake_or_untagged_hold(self):
        for seg in ("wait", "align", "commit", "dash", "brake", "abort"):
            self.assertEqual(self.publish(.1, seg)["effective"]["mode"], "ZHOLD")
        self.sp.set_zhold_mode(1., 2., 11.5, .8)
        self.assertEqual(self.publish(.2, "hold")["effective"]["mode"], "ZHOLD")
        self.sp.set_traj_mode(lambda _: ((1., 2., 11.), (1., 2., 3.), (0., 0., 0.)), 0., .8)
        self.assertEqual(self.publish(.3, "dash")["effective"]["mode"], "TRAJ")

    def test_estimate_loss_and_takeover(self):
        self.assertEqual(self.publish(0., takeover="POSCTL")["effective"]["mode"], "WITHHELD")
        self.est = estimate(z=11.5, resets=2)
        self.assertEqual(self.publish(.1)["effective"]["mode"], "WITHHELD")
        with self.assertRaises(HeightFault):
            self.control.decision()

    def test_manual_fallback_requires_keyboard_and_clears_authorization(self):
        self.control = self.make(HeightConfig(agl_primary="仅巡逻", agl_loss="转手动"))
        self.publish(0.)
        self.publish(.51)
        ctx = SimpleNamespace(keys=None, clear_pending_auth=Mock())
        with patch.multiple(F, height=self.control, tele=Mock(), setpoint=self.sp):
            F.tele.height_estimate.return_value = self.est
            with self.assertRaises(HeightFault):
                MissionCtx.check_laser(ctx)
            ctx.keys = Mock()
            with self.assertRaises(StepBack):
                MissionCtx.check_laser(ctx)
            self.assertTrue(self.control.laser_released)
            ctx.clear_pending_auth.assert_called_once()
            self.assertEqual(self.publish(.55, "manual")["effective"]["pz"], 11.5)

    def test_old_defaults_and_independence(self):
        cfg = HeightConfig()
        self.assertFalse(cfg.requires_range)
        self.assertTrue(HeightConfig(agl_primary="全局").laser_takeoff)
        self.assertTrue(HeightConfig(agl_primary="全局").laser_landing)
        for c in (self.cfg, HeightConfig(agl_primary="仅巡逻")):
            with self.assertRaisesRegex(HeightFault, "相互独立"):
                self.make(c).preflight(dict(PX4_SETTINGS, EKF2_RNG_AID=1))
        self.control = self.make(cfg)
        self.assertEqual(self.publish(0.)["effective"]["mode"], "ZHOLD")
        self.pub.publish.assert_called_once()

    def test_profile_scope_and_preview(self):
        args = SimpleNamespace(script=str(ROOT / "stage14_mission.py"), fake=True, task="gate",
                               scripts={"gate": str(ROOT / "stage14_mission.py")})
        for scope, actual in (("全局", "全局"), ("仅巡逻", "关闭"), ("巡逻和停靠", "仅停靠")):
            r = launcher.dry_run(args, dict(agl_primary=scope, mode="停靠", target="红点"), [])
            self.assertTrue(r["ok"], r)
            cfg = r["derived"]["height_protection"]
            self.assertEqual(cfg["agl_primary"], actual)
            for key in ("agl_takeoff", "agl_landing"):
                self.assertEqual(cfg[key], "激光辅助" if scope == "全局" else "局部 Z")
        self.assertFalse(launcher.dry_run(args, dict(mode="停靠", agl_cruise_vz=1.), [])["ok"])


if __name__ == "__main__":
    unittest.main()
