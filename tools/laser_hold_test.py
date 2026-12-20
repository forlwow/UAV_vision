"""主高度闭环、指令仲裁、档案和故障回归。仅使用进程内 ROS 桩。"""
import sys
import unittest
from dataclasses import replace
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
        for i in range(110):
            self.assertEqual(self.sample(i / 30., 1.6 if i < 8 else .3), 0.)
        self.assertTrue(self.filter.fault)
        self.filter.leave()
        self.assertEqual(self.sample(4., 1.8), 0.)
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
            for i in range(152):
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
        for i in range(19):
            self.assertEqual(self.sample(.52 + i / 30., 1.5), 0.)
        self.assertTrue(self.filter.resume(1.13, self.est, observation(1.13, 1.5)))
        self.assertAlmostEqual(self.sample(1.15, 1.5), .02)
        self.assertEqual(self.sample(1.1, 1.5), 0.)
        self.assertTrue(self.filter.fault)

    def test_true_displacement_and_false_step_during_dropout(self):
        for dz in (0., .20):
            self.filter.leave()
            for i in range(10):
                self.sample(i / 30.)
            self.sample(.34, None)
            for i in range(32):
                self.sample(.86 + i / 30., 1.8, local=11.5 + dz)
            self.assertEqual(self.filter.resume(1.90, estimate(z=11.5 + dz), observation(1.90, 1.8)), bool(dz))
            self.assertAlmostEqual(self.filter.target, 1.6)
            if not dz:
                self.assertIn("变化不一致", self.filter.reason)
            else:
                self.assertLess(self.sample(1.92, 1.8, local=11.7), 0.)

    def test_new_drop_or_drift_between_publish_and_resume_requires_recheck(self):
        for est, obs in ((self.est, observation(1.4, None)), (estimate(z=11.8), observation(1.4, 1.6)),
                         (replace(self.est, position=(1., 0., 11.5)), observation(1.4, 1.6))):
            self.filter.leave()
            for i in range(42):
                self.sample(i / 30., None if i == 10 else 1.6)
            self.assertTrue(self.filter.ready)
            self.assertFalse(self.filter.resume(1.4, est, obs))
            self.assertFalse(self.filter.ready)
            self.assertTrue(self.filter.snapshot()["paused"])
            self.sample(1.42)
            self.assertFalse(self.filter.ready)

    def test_unstable_or_replayed_samples_cannot_extend_deadline(self):
        for i in range(10):
            self.sample(i / 30.)
        self.sample(.34, None)
        for i in range(90):
            t = .40 + i / 30.
            if i < 30:
                obs = observation(.40, 1.6)  # 一直重复同一帧
            else:
                obs = observation(t, None if i % 12 == 0 else 1.6)
            self.filter.update(t, self.ref, 11.5, .1, obs, self.est, (.05, 5.))
            self.assertFalse(self.filter.ready)
        self.assertTrue(self.filter.fault)

    def warm_control(self, cfg):
        self.control = self.make(cfg)
        for i in range(10):
            self.obs = observation(i / 30., 1.6)
            self.publish(i / 30.)
        self.obs = observation(.34, None)

    def test_bridge_locks_xyz_and_yaw_and_restarts_without_old_velocity(self):
        cfg = replace(self.cfg, agl_mode="启用", agl_min_enable="启用", agl_max_enable="启用")
        self.warm_control(cfg)
        first = self.publish(.34)
        self.assertEqual(first["decision"]["state"], "range_wait")
        self.assertEqual(first["effective"]["mode"], "LASER_WAIT")
        self.est = replace(self.est, position=(.2, -.2, 11.54), yaw=.5)
        for i in range(45):
            t = .36 + i / 30.
            self.obs = observation(t, 1.64 if t > .85 else None)
            hold = self.publish(t)["effective"]
            for k in ("px", "py", "pz", "yaw"):
                self.assertEqual(hold[k], first["effective"][k])
            self.assertTrue(all(hold[k] is None for k in ("vx", "vy", "vz")))
        with patch("vb09.flight.height_control.time.monotonic", return_value=1.84):
            self.assertFalse(self.control.resume_laser(self.sp, ("dock", None)))
            self.assertTrue(self.control.resume_laser(self.sp, self.ref))
            self.assertFalse(self.control.resume_laser(self.sp, self.ref))
        self.obs = observation(1.86, 1.64)
        msg = self.publish(1.86)["effective"]
        self.assertEqual(msg["mode"], "LASER_VZ")
        self.assertEqual([msg[k] for k in ("px", "py", "yaw")], [.2, -.2, .5])
        self.assertFalse(msg["vx"] or msg["vy"] or msg["vz"])

    def test_custom_window_bridges_three_and_a_half_seconds(self):
        self.warm_control(replace(self.cfg, agl_wait_s=4.5, agl_reacquire_s=.7,
                                  agl_mode="启用", agl_max_enable="启用"))
        for i in range(177):
            t = .34 + i * .02
            self.assertEqual(self.publish(t)["effective"]["mode"], "LASER_WAIT")
        for i in range(45):
            t = 3.88 + i * .02
            self.obs = observation(t, 1.6)
            self.assertEqual(self.publish(t)["effective"]["mode"], "LASER_WAIT")
            if i < 39:
                self.assertFalse(self.control.laser_status()["ready"])
        with patch("vb09.flight.height_control.time.monotonic", return_value=4.77):
            self.assertTrue(self.control.resume_laser(self.sp, self.ref))
            self.assertEqual(self.control.laser_status()["resumes"], 1)

    def test_guard_and_emergency_have_priority_while_waiting(self):
        cfg = replace(self.cfg, agl_mode="启用", agl_max_enable="启用", agl_loss="转手动")
        for bad in (estimate(z=12.3), estimate(z=11.5, resets=1), estimate(valid=False)):
            self.est = estimate(z=11.5)
            self.warm_control(cfg)
            self.assertEqual(self.publish(.34)["effective"]["mode"], "LASER_WAIT")
            self.est = bad
            self.assertEqual(self.publish(.4)["decision"]["state"], "fault")
        self.est = estimate(z=11.5)
        self.warm_control(cfg)
        self.publish(.34)
        self.obs = observation(.4, 2.6)
        self.assertEqual(self.publish(.4)["decision"]["state"], "holding")
        self.obs = observation(.42, None)
        self.assertEqual(self.publish(.42)["decision"]["state"], "fault")
        self.warm_control(self.cfg)
        self.publish(.34)
        self.assertEqual(self.publish(.4, takeover="POSCTL")["effective"]["mode"], "WITHHELD")
        self.warm_control(self.cfg)
        self.publish(.34)
        self.assertEqual(self.publish(.4, land=True)["effective"]["mode"], "XY_HOLD_VZ")

    def test_recovery_to_manual_is_not_auto_resume(self):
        h = Mock(config=replace(self.cfg, agl_recovery="恢复后转手动"))
        h.laser_status.return_value = dict(paused=True)
        h.resume_laser.return_value = True
        ctx = SimpleNamespace(seg="hold", laser_ref=("dock", None), patrol=False, keys=Mock(),
                              laser_pause_s=0., clear_pending_auth=Mock(), _poll_operator=Mock(),
                              wait_height_protection=Mock(), check_laser=Mock())
        with patch.multiple(F, height=h, tele=Mock(), setpoint=self.sp):
            with self.assertRaisesRegex(StepBack, "回手动"):
                MissionCtx.wait_laser(ctx)
            ctx.clear_pending_auth.assert_called_once()
            ctx.keys = None
            with self.assertRaises(HeightFault):
                MissionCtx.wait_laser(ctx)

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
        self.control = self.make(HeightConfig(agl_primary="仅巡逻", agl_loss="转手动", agl_recovery="直接处置"))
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
        for scope in ("全局", "仅巡逻", "巡逻和停靠"):
            r = launcher.dry_run(args, dict(agl_primary=scope, mode="停靠", target="红点"), [])
            self.assertTrue(r["ok"], r)
            cfg = r["derived"]["height_protection"]
            self.assertEqual(cfg["agl_primary"], scope)
            self.assertEqual(cfg["agl_manual"], "激光定高" if scope == "全局" else "局部 Z")
            self.assertEqual(cfg["agl_patrol"], "局部 Z")
            self.assertEqual(cfg["agl_dock"], "局部 Z" if scope == "仅巡逻" else "激光定高")
            for key in ("agl_takeoff", "agl_landing"):
                self.assertEqual(cfg[key], "激光辅助" if scope == "全局" else "局部 Z")
        self.assertFalse(launcher.dry_run(args, dict(mode="停靠", agl_cruise_vz=1.), [])["ok"])
        knobs = dict(agl_primary="全局", agl_takeoff="局部 Z", agl_manual="局部 Z",
                     agl_landing="激光辅助", agl_dock="激光定高", mode="停靠", target="红点")
        cfg = launcher.dry_run(args, knobs, [])["derived"]["height_protection"]
        for key in ("agl_manual", "agl_dock", "agl_takeoff", "agl_landing"):
            self.assertEqual(cfg[key], knobs[key])
        follow = launcher.dry_run(args, dict(knobs, dock_follow="跟随红点"), [])
        self.assertEqual(follow["derived"]["height_protection"]["agl_dock"], "局部 Z")
        independent = dict(mode="停靠", target="红点", agl_manual="激光定高")
        cfg = launcher.dry_run(args, independent, [])["derived"]["height_protection"]
        self.assertEqual(cfg["agl_manual"], "激光定高")
        self.assertEqual(cfg["agl_dock"], "局部 Z")
        for invalid in (dict(agl_wait_s=6), dict(agl_reacquire_s=.2), dict(agl_wait_s=1, agl_reacquire_s=.8)):
            self.assertFalse(launcher.dry_run(args, dict(independent, **invalid), [])["ok"])


if __name__ == "__main__":
    unittest.main()
