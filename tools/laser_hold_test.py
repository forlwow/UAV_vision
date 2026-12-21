"""主高度闭环、指令仲裁、档案和故障回归。仅使用进程内 ROS 桩。"""
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim" / "stubs"), str(ROOT), str(ROOT / "tools")]

from height_protection_test import (F, GroundClearanceInput, HeightConfig, HeightControl, HeightFault,
                                    MissionCtx, PX4_SETTINGS, SetpointState, Telemetry, estimate, launcher,
                                    observation, rospy)
from nav_msgs.msg import Odometry
from vb09.common.geom import quat_from_euler
from vb09.flight import config as C
from vb09.flight.height_policy import VinsHeight
from vb09.flight.laser_hold import LaserHold
from vb09.flight.steps import patrol as patrol_step
from vb09.flight.steps.base import StepBack
from vb09.perception.ground_clearance import GroundClearance, GroundClearanceConfig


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

    def test_raw_vins_evidence_rejects_wrong_frame_stale_clock_replay_jump_and_gap(self):
        tele = Telemetry()

        def send(stamp, z=0., frame="world", delay=.04):
            odom = Odometry()
            odom.header.stamp, odom.header.frame_id = rospy.Time(stamp), frame
            odom.pose.pose.position.z = z
            now = rospy.Time(stamp + delay)
            with patch.object(rospy.Time, "now", return_value=now):
                tele.set_vins_odom(odom)
            return tele.height_estimate(now).vins

        first = send(100.)
        self.assertEqual(send(100.1, .03).epoch, first.epoch)
        self.assertIsNone(tele.height_estimate(rospy.Time(100.4)).vins)
        repeated = send(100.1, .03)
        self.assertGreater(repeated.epoch, first.epoch)
        jump = send(100.2, .53)
        self.assertGreater(jump.epoch, repeated.epoch)
        gap = send(100.6, .53)
        self.assertGreater(gap.epoch, jump.epoch)
        self.assertGreater(send(100.5, .53).epoch, gap.epoch)
        self.assertIsNone(send(100.7, frame="camera"))
        self.assertIsNone(send(100.8, math.nan))
        self.assertIsNone(send(100.9, delay=.35))
        self.assertEqual(tele.height_reset_count, 0)

    def test_combined_tilt_dropout_and_baro_bias(self):
        # 原始斜距量化到厘米，姿态与测距错开 10 ms。局部 Z 和 VINS 各有自己的零点。
        for surface in ("硬地", "短草地"):
            for stage in ("manual", "patrol", "dock"):
                for bias in (-.5, .5):
                    for moved in (True, False):
                        with self.subTest(surface=surface, stage=stage, bias=bias, moved=moved):
                            self.run_drift(surface, stage, bias, moved)

    def run_drift(self, surface, stage, bias, moved):
        laser = LaserHold(replace(self.cfg, agl_surface=surface))
        laser.barometric = True
        ref = (stage, 10. if stage == "patrol" else None)
        sensor = GroundClearance(GroundClearanceConfig(
            (.05, 0., -.04), quat_from_euler(0., math.pi / 2, 0.)))
        h, v, cmd = 1.6, 0., 0.
        maximum = tilt_peak = 0.

        def angles(t):
            scale = max(.45, min(1., (1.95 - t) * 2.))
            return (scale * .20 * math.sin(3 * t), scale * .32 * math.cos(4 * t), 2. * t)

        for i in range(510):
            t = i / 50.
            stamp = 100. + t
            drift = bias * min(1., max(0., (t - .45) / 1.75))
            if t <= 2.4:
                h = 1.6 - drift if moved else 1.6
            else:
                v += (cmd - v) * .10
                h += v * .02
            roll, pitch, yaw = angles(t)
            cos_tilt = math.cos(roll) * math.cos(pitch)
            tilt = math.degrees(math.acos(cos_tilt))
            tilt_peak = max(tilt_peak, tilt)
            for delta in (-.01, .01):
                sensor.add_attitude(stamp + delta, quat_from_euler(*angles(t + delta)))
            if not .4 < t <= 2.4:
                grass = .012 * math.sin(15 * t) if surface == "短草地" else 0.
                slant = (h + grass - .05 * math.sin(pitch)) / cos_tilt - .04
                sensor.add_range(stamp, round(slant, 2))
            obs = sensor.snapshot(stamp + .01)
            est = replace(estimate(z=9.9 + h + drift, vz=v), tilt_deg=tilt, yaw=yaw,
                          vins=VinsHeight(stamp, 20. + h, 1))
            previous = cmd
            # 暂停后即便传入了尚未执行的新任务高度，也必须回到原来的目标。
            nominal = 11.5 if t <= .55 else 11.9
            cmd = laser.update(t, ref, nominal, .1, obs, est, (.05, 5.))
            self.assertIsNone(laser.fault, laser.snapshot())
            if not laser.restoring:
                if t >= .56:
                    self.assertEqual(cmd, 0.)
                self.assertFalse(laser.ready)
                continue
            self.assertGreaterEqual(t, 2.9)
            self.assertAlmostEqual(laser.target, 1.6, delta=.02)
            self.assertLessEqual(abs(cmd), .15)
            self.assertLessEqual(abs(cmd - previous), .006001)
            maximum = max(maximum, abs(cmd))
            if laser.ready:
                self.assertLess(abs(h - 1.6), .05)
                self.assertTrue(laser.resume(t, est, obs))
                self.assertEqual(laser.resumes, 1)
                self.assertGreater(tilt_peak, 19.)
                self.assertAlmostEqual(maximum, .15 if moved else 0., delta=.01)
                return
        self.fail(laser.snapshot())

    def drift_sample(self, i, height, actual, bias=.5, epoch=0, stamp_offset=0.):
        t = i * .02
        self.obs = observation(t, height)
        vins = None if epoch is None else VinsHeight(100. + t + stamp_offset, actual + 7., epoch)
        self.est = replace(estimate(z=9.9 + actual + bias), vins=vins)
        return self.publish(t)

    def start_drift(self, baro=True, cfg=None):
        self.est = estimate(z=11.5)
        self.control = self.make(cfg or self.cfg)
        self.control.laser.barometric = baro
        for i in range(16):
            self.drift_sample(i, 1.6, 1.6, bias=0.)
        for i in range(16, 66):
            self.drift_sample(i, None, 1.6, bias=0.)

    def test_false_platform_or_unverified_drift_cannot_authorize_motion(self):
        for baro, h, actual, bias, epoch, skew in (
                (True, 1.1, 1.6, 0., 0, 0.),    # 错误平台持续稳定，VINS 显示未升降
                (True, 1.6, 1.1, .5, 0, 0.),    # 假回波与漂移的局部 Z 恰好一致
                (False, 1.1, 1.1, .5, 0, 0.),   # PX4 主高度源未经确认
                (True, 1.1, 1.1, .5, 1, 0.),    # VINS 断代
                (True, 1.1, 1.1, .5, None, 0.), # VINS 不可用
                (True, 1.1, 1.1, .5, 0, -.4),   # 旧里程计
                (True, 1.1, 1.1, .7, 0, 0.)):   # 超出漂移范围
            self.start_drift(baro)
            for i in range(66, 167):
                frame = self.drift_sample(i, h, actual, bias, epoch, skew)
                self.assertFalse(frame["laser_hold"]["ready"])
                self.assertNotEqual(frame["effective"]["mode"], "LASER_RESTORE")
            self.assertEqual(frame["handoff"]["state"], "requested")

    def test_second_gap_locks_current_z_and_does_not_extend_correction_budget(self):
        self.start_drift()
        for i in range(66, 112):
            frame = self.drift_sample(i, 1.1, 1.1)
        self.assertGreater(frame["effective"]["vz"], 0.)
        start = self.control.laser.restore_started
        frame = self.drift_sample(112, None, 1.15)
        self.assertEqual(frame["effective"]["mode"], "LASER_WAIT")
        self.assertAlmostEqual(frame["effective"]["pz"], 11.55)
        self.assertIsNone(frame["effective"]["vz"])
        for i in range(113, 470):
            h = None if (i - 112) % 50 == 0 else 1.15
            frame = self.drift_sample(i, h, 1.15)
            if i == 150:
                self.assertTrue(frame["laser_hold"]["restoring"])
            if frame["handoff"]:
                break
        self.assertAlmostEqual(.02 * i - start, 7., delta=.03)
        self.assertEqual(frame["laser_hold"]["resumes"], 0)
        self.assertIn("修正或再次复核超时", frame["laser_hold"]["fault"])

    def test_conflicting_vins_then_stale_cannot_fall_back_to_false_agreement(self):
        self.start_drift()
        for i in range(66, 166):
            frame = self.drift_sample(i, 1.6, 1.1, epoch=0 if i < 85 else None)
            self.assertFalse(frame["laser_hold"]["ready"])
        self.assertEqual(frame["handoff"]["state"], "requested")

    def test_guard_preempts_restore_and_simple_step_cannot_use_new_path(self):
        self.start_drift(cfg=replace(self.cfg, agl_mode="启用", agl_min_enable="启用"))
        for i in range(66, 110):
            frame = self.drift_sample(i, 1.1, 1.1)
        self.assertTrue(frame["laser_hold"]["restoring"])
        emergency = self.drift_sample(110, .55, 1.1)
        self.assertEqual(emergency["decision"]["state"], "holding")
        self.assertEqual(emergency["effective"]["mode"], "XY_HOLD_VZ")
        self.assertFalse(emergency["laser_hold"]["restoring"])
        self.control = self.make(self.cfg)
        self.control.laser.barometric = True
        for i in range(171):
            h = 1.6 if i < 15 else 1.1
            frame = self.drift_sample(i, h, h, bias=1.6 - h)
            self.assertFalse(frame["laser_hold"]["restoring"])
        self.assertEqual(frame["handoff"]["state"], "requested")

    def test_stalled_restore_fails_and_emergency_commands_win(self):
        for event in ("stuck", "takeover", "land", "reset", "vins"):
            self.start_drift()
            for i in range(66, 112):
                frame = self.drift_sample(i, 1.1, 1.1)
            self.assertEqual(frame["effective"]["mode"], "LASER_RESTORE")
            if event == "stuck":
                for i in range(112, 168):
                    frame = self.drift_sample(i, 1.1, 1.1)
                self.assertIn("无进展", frame["laser_hold"]["fault"])
                self.assertEqual(frame["handoff"]["state"], "requested")
            elif event == "vins":
                self.assertEqual(self.drift_sample(112, 1.1, 1.1, epoch=1)["effective"]["mode"], "LASER_WAIT")
            else:
                if event == "reset":
                    self.est = replace(self.est, reset_count=1)
                msg = self.publish(2.24, takeover="POSCTL" if event == "takeover" else None,
                                   land=event == "land")["effective"]
                self.assertEqual(msg["mode"], "XY_HOLD_VZ" if event == "land" else "WITHHELD")

    def test_final_resume_rechecks_vins_and_target(self):
        for event in ("vins", "laser"):
            self.start_drift()
            for i in range(66, 119):
                self.drift_sample(i, 1.6, 1.6)
            self.assertTrue(self.control.laser.ready)
            if event == "vins":
                self.est = replace(self.est, vins=None)
            else:
                self.obs = observation(2.38, 1.68)
            with patch("vb09.flight.height_control.time.monotonic", return_value=2.38):
                self.assertFalse(self.control.resume_laser(self.sp, self.ref))
            self.assertFalse(self.control.laser.ready)
            self.assertEqual(self.control.laser.resumes, 0)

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

    def test_slow_frozen_range_in_all_holds_and_moving_control(self):
        # 50 Hz 发布、30 Hz 测距。6 cm 误差对应 0.096 m/s，速度内环用一阶响应近似。
        for segment, ref in (("manual", ("manual", 10.)), ("patrol_transit", self.ref),
                             ("hold", ("dock", None))):
            for sign in (-1, 1):
                for frozen in (True, False):
                    with self.subTest(segment=segment, sign=sign, frozen=frozen):
                        self.est = estimate(z=11.5)
                        self.control = self.make(replace(self.cfg, agl_mode="启用", agl_min_enable="启用",
                                                         agl_max_enable="启用"))
                        self.sp.set_zhold_mode(.1, -.1, 11.5 + sign * .06, .3, laser_ref=ref)
                        dz = vz = 0.
                        for i in range(150):
                            t, stamp = i / 50., (i * 30 // 50) / 30.
                            if i == 0 or self.obs.stamp_s != 100. + stamp:
                                self.obs = observation(stamp, 1.6 if frozen else round(1.6 + dz, 2))
                            self.est = estimate(z=11.5 + dz, vz=vz)
                            result = self.publish(t, segment)
                            cmd = result["effective"]["vz"]
                            if self.control.laser.fault:
                                break
                            vz += (cmd - vz) * .02 / .18
                            dz += vz * .02
                        if frozen:
                            self.assertIn("无进展", self.control.laser.fault or "")
                            self.assertEqual(result["decision"]["state"], "fault")
                            self.assertEqual(cmd, 0.)
                            self.assertLess(abs(dz), .15)
                        else:
                            self.assertIsNone(self.control.laser.fault)
                            self.assertAlmostEqual(dz, sign * .06, delta=.035)

    def test_slow_progress_uses_direction_and_resets_on_reversal(self):
        def step(i, direction, h):
            t = i / 30.
            self.filter.update(t, self.ref, 11.5 + direction * .2, .1,
                               observation(t, h), estimate(vz=direction * .08), (.05, 5.))

        # 微小反向抖动和升降换向不应累计为同一个方向的卡值。
        for i in range(120):
            direction = 1 if (i // 26) % 2 else -1
            step(i, direction, 1.6 + .01 * (-1) ** i)
        self.assertIsNone(self.filter.fault)
        # 真正的反向回波不能当作前进，每 0.6 s 反向变化 3 cm。
        self.filter.leave()
        for i in range(72):
            step(i, 1, 1.6 - .03 * (i // 18))
        self.assertIn("无进展", self.filter.fault or "")

    def test_reanchor_uses_stable_manual_samples_and_preserves_hold(self):
        route = dict(speed_mps=1., turn_rate_deg_s=30., height_range_m=[.5, 3.5], outbound=[
            dict(id="A", x_m=0., y_m=0., z_m=1.5), dict(id="P1", x_m=3., y_m=0., z_m=1.5)])
        for manual in (True, False):
            with self.subTest(manual=manual):
                self.control = self.make(self.cfg if manual else replace(self.cfg, agl_manual="局部 Z"))
                # 局部 Z 已偏高 0.5 m。按 V 不能把它写回原来的激光悬停目标。
                self.est = estimate(z=12.)
                ref = ("manual", 10.) if manual else None
                self.sp.set_zhold_mode(.1, -.1, 11.5 if manual else 12., .3, laser_ref=ref)
                step = patrol_step.PatrolObserve(route, 0, heading=.3, takeoff_z=11.5)
                with patch.multiple(F, height=self.control, setpoint=self.sp, tele=Mock(pose=None),
                                    INITIAL_X=0., INITIAL_Y=0., INITIAL_Z=10., site_report=None), \
                        patch.object(patrol_step, "navigation_estimate", return_value=self.est), \
                        patch.object(MissionCtx, "pos", return_value=self.est.position), \
                        patch.object(MissionCtx, "set_mission_state"), patch.object(MissionCtx, "clear_pending_auth"), \
                        patch("vb09.flight.mission.telem_put"), patch.object(rospy, "logwarn"):
                    ctx = MissionCtx(11.5, patrol=True)
                    ctx._patrol_step, ctx.laser_ref, ctx.flags = step, ref, {"v"}

                    def press(t):
                        with patch("vb09.flight.height_control.time.monotonic", return_value=t):
                            return ctx._reanchor_patrol()

                    for i in range(10):
                        self.obs = observation(i / 30., 1.6)
                        self.publish(i / 30., "manual")
                    self.assertTrue(press(.3))
                    self.assertAlmostEqual(step.anchor_clearance, 1.6)
                    self.assertEqual(ctx.laser_ref, ref)
                    previous = step.anchor
                    # 新帧刚到尚未发布、已经进窗两种时序均拒绝。失败保留原 A。
                    for i, spike in ((10, 2.1), (11, 1.1)):
                        self.obs = observation(i / 30., spike)
                        self.assertFalse(press(i / 30.))
                        self.publish(i / 30., "manual")
                        self.assertFalse(press(i / 30.))
                        self.assertIs(step.anchor, previous)
                        self.assertAlmostEqual(step.anchor_clearance, 1.6)
                    for i in range(12, 18):
                        self.obs = observation(i / 30., 1.6)
                        r = self.publish(i / 30., "manual")
                        if manual:
                            self.assertAlmostEqual(r["laser_hold"]["target_m"], 1.6)
                            self.assertEqual(r["effective"]["vz"], 0.)
                    self.assertTrue(press(17 / 30.))
                    self.assertFalse(press(.8))   # 旧窗口过期
                    self.obs = observation(.82, None)
                    self.publish(.82, "manual")
                    self.obs = observation(.84, 1.6)
                    for _ in range(8):
                        self.publish(.84, "manual")
                    self.assertFalse(press(.84))  # 同一帧不能填满窗口

    def test_manual_v_keeps_laser_target_after_half_metre_local_drift(self):
        tele = Mock(pose=None)
        tele.yaw_measured.return_value = .3
        step = Mock(anchor_clearance=1.6)
        step.has_progress.return_value = False
        step.reanchor.return_value = ((.1, -.1, 12.), .3)
        with patch.multiple(F, height=self.control, setpoint=self.sp, tele=tele, INITIAL_X=0., INITIAL_Y=0.,
                            INITIAL_Z=10., site_report=None, sub_mode_ref=["manual"]), \
                patch.multiple(C, create=True, TELEOP_XY_MAX=8., TELEOP_DZ_MAX=3.5, GATE_PRE_VEL_LIM=1.2), \
                patch("vb09.flight.mission.set_phase"), patch("vb09.flight.mission.telem_put"), \
                patch.object(rospy, "logwarn"), patch.object(MissionCtx, "clear_pending_auth"), \
                patch.object(MissionCtx, "set_mission_state"):
            ctx = MissionCtx(11.5, patrol=True)
            ctx.keys, ctx._patrol_step, ctx.t_log = Mock(), step, float("inf")
            keys = iter(("v", "t"))

            def tick():
                ctx.flags, ctx.nkeys = {next(keys)}, 1
                return .02

            ctx.tick = tick
            self.assertEqual(ctx.manual(), "start")
            step.reanchor.assert_called_once()
            msg, _, ref = self.sp.build_msg(with_reference=True)
            self.assertEqual(ref, ("manual", 10.))
            self.assertEqual((msg.position.x, msg.position.y, msg.position.z), (.1, -.1, 11.5))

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

    def reach(self, *, surface="短草地", manual="激光定高", height=1.5, sparse=False):
        self.est = estimate(z=0.)
        self.source = GroundClearanceInput(lambda: self.obs, (.05, 10.), (.05, .2))
        self.control = self.make(replace(self.cfg, agl_mode="启用", agl_max_enable="启用",
                                         agl_max_m=height + 1., agl_manual=manual, agl_surface=surface))
        self.control.policy.takeoff_h = height
        self.sp.set_velocity_mode(0., 0., 0.)
        for i in range(600):
            t = i / 50.
            rise = min(t, height)
            self.est = replace(estimate(z=rise), vins=VinsHeight(100. + t, 20. + rise, 3))
            if not sparse or rise < height - .2 or i % 7 == 0:
                self.obs = observation(t, .1 + rise)
            d = self.publish(t, "", phase="takeoff")["decision"]
            self.assertNotEqual(d["state"], "fault", d)
            if d["state"] == "takeoff_reached":
                self.assertAlmostEqual(rise, height)
                ref = ("manual", 0.) if manual == "激光定高" else None
                self.sp.set_zhold_mode(.1, -.1, height, .3, laser_ref=ref)
                return t
        self.fail("未到高")

    def test_first_gate_frame_can_wait_and_resume_on_the_original_datum(self):
        for surface in ("硬地", "短草地"):
            for height in (1.5, 8.):
                with self.subTest(surface=surface, height=height):
                    start = self.reach(surface=surface, height=height)
                    last = self.control.laser.last_good
                    self.assertEqual(self.control.laser.last_vins.epoch, 3)
                    for i in range(1, 91):
                        t = start + i / 50.
                        self.obs = observation(t, None if i <= 44 else height + .1)
                        r = self.publish(t, "" if i <= 2 else "manual")
                        self.assertEqual(r["effective"]["mode"], "LASER_WAIT", r)
                        self.assertEqual(self.control.laser.last_good, last)
                        self.assertAlmostEqual(self.control.laser.target, height + .1)
                    with patch("vb09.flight.height_control.time.monotonic", return_value=t):
                        self.assertTrue(self.control.resume_laser(self.sp, ("manual", 0.)))

    def test_takeoff_does_not_authorize_other_stages_or_invalid_evidence(self):
        for case in ("local", "sparse", "vision", "attitude", "reset", "pilot", "land", "timeout"):
            with self.subTest(case=case):
                t = self.reach(manual="局部 Z" if case == "local" else "激光定高", sparse=case == "sparse")
                self.obs = observation(t, None)
                if case == "attitude":
                    self.obs = replace(self.obs, reason="stale_attitude")
                if case == "reset":
                    self.est = replace(self.est, reset_count=1)
                r = self.publish(t + (3.01 if case == "timeout" else .02),
                                 "align" if case == "vision" else "manual",
                                 takeover="POSCTL" if case == "pilot" else None, land=case == "land")
                self.assertNotEqual(r["effective"]["mode"], "LASER_WAIT")
                if case == "pilot":
                    self.assertEqual(r["effective"]["mode"], "WITHHELD")
                elif case != "land":
                    self.assertEqual(r["decision"]["state"], "fault", r)

    def test_patrol_check_handoff_preserves_pause_and_original_deadline(self):
        t = self.reach()
        self.obs = observation(t, None)
        for i, (seg, ref) in enumerate((("manual", ("manual", 0.)), ("patrol_start", ("manual", 0.)),
                                        ("patrol_start", ("check", .35)), ("patrol_transit", ("patrol", .35)))):
            self.sp.set_zhold_mode(2., 3., 1.5, .8, .2, -.1, laser_ref=ref)
            r = self.publish(t + .2 + i * .3, seg)
            self.assertEqual(r["effective"]["mode"], "LASER_WAIT", r)
            self.assertEqual(self.control.laser.ref, ref)
            self.assertEqual(self.control.laser.last_good, t)
            self.assertAlmostEqual(r["effective"]["px"], .1)
            self.assertIsNone(r["effective"]["vx"])
        self.assertEqual(self.publish(t + 3.)["decision"]["state"], "fault")

    def test_extra_takeoff_ticks_can_revoke_but_never_refresh_arrival(self):
        for case in ("gap", "duplicate", "out_of_band", "attitude", "replayed", "order"):
            t = self.reach()
            self.obs = {"gap": observation(t, None), "duplicate": self.obs,
                        "out_of_band": observation(t + .02, 2.6),
                        "attitude": replace(observation(t, None), reason="stale_attitude"),
                        "replayed": observation(t - .1, 1.6), "order": observation(t + .02, 1.6)}[case]
            self.publish(t + .02, "", phase="takeoff")
            self.obs = observation(t + (.01 if case == "order" else .04), 1.6)
            self.publish(t + .04, "", phase="takeoff")
            self.obs = observation(t + .06, None)
            r = self.publish(t + .06, "manual")
            if case in ("gap", "duplicate"):
                self.assertEqual(r["effective"]["mode"], "LASER_WAIT", case)
                self.assertEqual(self.control.laser.last_good, t)
            else:
                self.assertEqual(r["decision"]["state"], "fault", case)

    def test_arrival_tracks_new_frames_without_refreshing_the_recovery_clock(self):
        for delta in (-.02, 0., .02):
            t = self.reach()
            for i in range(1, 7):
                self.obs = observation(t + .02 * i, 1.6)
                self.publish(t + .02 * i, "", phase="takeoff")
            self.obs = observation(t + .12 + delta, 1.6)
            r = self.publish(t + .14, "manual")
            if delta < 0:
                self.assertEqual(r["decision"]["state"], "fault")
            else:
                self.assertEqual(r["effective"]["mode"], "LASER_VZ")
                self.assertAlmostEqual(self.control.laser.last_good, t if delta == 0 else t + .14)

    def test_arrival_cannot_bridge_over_the_last_raw_height_or_brake_boundary(self):
        for h, vz in ((1.67, 0.), (1.60, .12)):
            laser = LaserHold(replace(self.cfg, agl_max_enable="启用", agl_max_m=1.66, agl_margin_m=.05))
            p = SimpleNamespace(baseline=.1, takeoff_h=1.5, takeoff_lifted=True, takeoff_tolerance=.12,
                                takeoff_z=None)
            for i in range(4):
                laser.prepare_takeoff(i / 50., p, observation(i / 50., 1.6), self.est)
            p.takeoff_z = 11.5
            laser.prepare_takeoff(.08, p, observation(.08, h), estimate(11.5, vz))
            self.assertFalse(laser.can_bridge(.1, self.est, observation(.1, None)))

    def test_patrol_check_rejects_vins_counterevidence_even_if_phase_read_races(self):
        t = self.reach()
        self.control.laser.barometric = True
        ref = ("check", 0.)
        self.sp.set_zhold_mode(.1, -.1, 1.5, .3, laser_ref=ref)
        self.obs = observation(t, None)
        # 发布器可能先取到旧段名，再取到新设定值。
        self.assertEqual(self.publish(t + .02, "manual")["effective"]["mode"], "LASER_WAIT")
        for i in range(1, 61):
            now = t + .2 + i / 50.
            self.obs = observation(now, 1.6)
            self.est = replace(self.est, vins=VinsHeight(100. + now, 21.7, 3))
            r = self.publish(now, "patrol_start")
            self.assertFalse(r["laser_hold"]["ready"])
        self.assertTrue(self.control.laser.vins_disputed)

    def test_patrol_check_requires_an_entire_new_stable_window(self):
        for first in (1.6, 1.9):
            t = self.reach()
            self.sp.set_zhold_mode(.1, -.1, 1.5, .3, laser_ref=("check", 0.))
            for i in range(1, 6):
                self.obs = observation(t + i / 50., first if i == 1 else 1.6)
                r = self.publish(t + i / 50., "patrol_start")
                if i < 5 or first == 1.9:
                    self.assertNotEqual(r["laser_hold"]["reason"], "正常")
                    self.assertEqual(self.control.laser.last_good, t)
                else:
                    self.assertEqual(r["laser_hold"]["reason"], "正常")

    def test_request_manual_during_wait_is_deferred_until_verified(self):
        for key in ("m", "w"):
            h = Mock(config=self.cfg)
            h.laser_status.return_value = dict(paused=True)
            h.resume_laser.return_value = True
            with patch.object(F, "tele", Mock(pose=None)):
                ctx = MissionCtx(1.5)
            ctx.keys, ctx.seg, ctx.back_ok, ctx.laser_ref = Mock(), "patrol_start", True, ("check", 0.)
            ctx.keys.poll.side_effect = [(None, {"m"}, False, 1) if key == "m" else ("w", set(), False, 1),
                                         (None, set(), False, 0)]
            ctx.check_laser, ctx.wait_height_protection, ctx.clear_pending_auth = Mock(), Mock(), Mock()
            with patch.multiple(F, height=h, tele=Mock(), setpoint=self.sp, takeover=[None], land_flag=Mock()), \
                    patch("vb09.flight.mission.check_abort"):
                F.land_flag.is_set.return_value = False
                ctx._poll_operator(dash=False)
                self.assertTrue(ctx._back_after_laser)
                self.assertIsNone(ctx.move)
                with self.assertRaisesRegex(StepBack, "请求回手动"):
                    ctx.wait_laser()
                h.resume_laser.assert_called_once()
                ctx.clear_pending_auth.assert_called_once()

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
