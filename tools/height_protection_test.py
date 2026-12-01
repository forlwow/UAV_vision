# -*- coding: utf-8 -*-
"""离地高度保护回放、ROS 发布流与网页档案的离线测试。"""

import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim" / "stubs"), str(ROOT)]

import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import EstimatorStatus, PositionTarget

from vb09.flight import config as C
from vb09.flight.ctx import F
from vb09.flight.devices import SetpointState, Telemetry
from vb09.flight.ground_clearance_input import GroundClearanceInput
from vb09.flight.height_config import HeightConfig
from vb09.flight.height_control import HeightControl, HeightFault, RestartMission
from vb09.flight.height_policy import Estimate, HeightPolicy
from vb09.flight.log import build_telemetry, effective_z_setpoint, publisher_loop
from vb09.flight.mission import MissionCtx
from vb09.flight.phases import confirm_height_land
from vb09.monitor import launcher
from vb09.perception.ground_clearance import GroundClearanceObservation
from vb09.profile.core import load_site, schema_json


def observation(t, height):
    if height is None:
        return GroundClearanceObservation(reason="stale_range")
    return GroundClearanceObservation(stamp_s=100.0 + t, clearance_m=height, valid=True, reason="ok")


def estimate(z=1.0, vz=0.0, vx=0.0, valid=True, resets=0):
    return Estimate((0.1, -0.1, z), (vx, 0.0, vz), 0.3, 5.0, valid, resets)


class PolicyTest(unittest.TestCase):
    def policy(self, **knobs):
        defaults = {"agl_mode": "启用", "agl_max_enable": "启用"}
        config = HeightConfig(**dict(defaults, **knobs))
        policy = HeightPolicy(config, takeoff_h=1.5, takeoff_tolerance=0.2, takeoff_dwell=0.5)
        policy.initialize(estimate(z=0.0), baseline=0.24)
        return policy

    def tick(self, policy, t, height, segment="manual", phase="gate", **kinematics):
        return policy.update(t, phase, segment, observation(t, height), estimate(**kinematics))

    def test_default_lower_disabled_and_record_only(self):
        p = self.policy()
        self.assertEqual(self.tick(p, 0, 0.30).state, "local_z")
        p = self.policy(agl_mode="只记录")
        d = self.tick(p, 0, 2.61)
        self.assertEqual((d.state, d.reason), ("holding", "above_max"))
        self.assertFalse(d.blocks_mission)
        self.assertIsNone(d.vz)

    def test_upper_anticipates_velocity_and_lower_can_recover(self):
        p = self.policy(agl_min_enable="启用")
        d = self.tick(p, 0, 2.33, vz=0.5)
        self.assertLess(d.vz, 0)
        p = self.policy(agl_min_enable="启用")
        self.assertEqual(self.tick(p, 0, 0.72).state, "pending")
        self.assertGreater(self.tick(p, 0.16, 0.72).vz, 0)
        self.assertEqual(self.tick(p, 0.4, 0.90).state, "holding")
        self.assertEqual(self.tick(p, 1.0, 0.90).state, "ready")
        self.assertTrue(p.restart())
        self.assertEqual(self.tick(p, 1.1, 0.90).state, "local_z")

    def test_protection_does_not_bypass_existing_hold_at_commit(self):
        p = self.policy()
        self.assertTrue(self.tick(p, 0, 2.6).blocks_mission)
        self.assertTrue(self.tick(p, .1, 2.6, "commit").blocks_mission)

    def test_commit_dash_and_brake_ignore_range_and_rearm_only_when_stable(self):
        p = self.policy()
        for t, seg, height in ((0, "commit", None), (1, "dash", 8.0), (2, "brake", None)):
            d = self.tick(p, t, height, seg)
            self.assertEqual(d.state, "observe")
            self.assertIsNone(d.vz)
        self.assertEqual(self.tick(p, 3, 2.6, "hold", vx=0.8).state, "rearming")
        self.assertEqual(self.tick(p, 3.1, 2.6, "hold").state, "rearming")
        self.assertEqual(self.tick(p, 3.7, 2.6, "hold").state, "holding")

    def test_faults_latch_until_end_of_flight(self):
        for expected, kwargs, height in (("range_stale_range", {}, None),
                                         ("estimate_invalid", {"valid": False}, 1.2),
                                         ("suspected_local_reset", {"resets": 1}, 1.2)):
            with self.subTest(expected=expected):
                p = self.policy()
                self.assertEqual(self.tick(p, 0, height, **kwargs).reason, expected)
                self.assertEqual(self.tick(p, 1, 1.2).reason, expected)
                self.assertFalse(p.restart())
        p = self.policy()
        self.tick(p, 0, 2.6)
        self.assertEqual(self.tick(p, 6.1, 2.6).reason, "hold_timeout")
        p = self.policy()
        self.tick(p, 0, 2.6)
        self.assertEqual(self.tick(p, .7, 2.7, z=1.11).reason, "height_motion_reversed")

    def test_takeoff_and_landing_cross_cruise_floor(self):
        p = self.policy(agl_min_enable="启用", agl_takeoff="激光辅助", agl_landing="激光辅助")
        self.assertEqual(self.tick(p, 0, 0.24, phase="takeoff", z=0).state, "laser_takeoff")
        self.assertGreater(self.tick(p, 1, 0.50, phase="takeoff", z=.26).vz, 0)
        self.tick(p, 5, 1.74, phase="takeoff", z=1.5)
        self.assertEqual(self.tick(p, 5.6, 1.74, phase="takeoff", z=1.5).state, "takeoff_reached")
        self.assertEqual(p.takeoff_z, 1.5)
        self.assertLess(self.tick(p, 6, 0.75, phase="descend", z=.51).vz, 0)
        self.assertLess(self.tick(p, 7, 0.50, phase="descend", z=.26).vz, 0)
        self.assertEqual(self.tick(p, 8, 0.39, phase="descend", z=.15).state, "land_settling")
        self.assertEqual(self.tick(p, 8.25, 0.39, phase="descend", z=.15).state, "land_handoff")
        self.assertEqual(self.tick(p, 9, None, phase="descend", z=.14).state, "land_handoff")

    def test_assist_rejects_early_dropout_and_untrusted_takeoff(self):
        p = self.policy(agl_landing="激光辅助")
        self.tick(p, 0, 0.9, phase="descend", z=.66)
        self.assertEqual(self.tick(p, 1, None, phase="descend").reason, "range_stale_range")
        p = self.policy(agl_takeoff="激光辅助")
        self.assertEqual(self.tick(p, 0, 0.38, phase="takeoff", z=0).reason, "takeoff_baseline_changed")
        p = self.policy(agl_takeoff="激光辅助")
        self.tick(p, 0, 0.24, phase="takeoff", z=0)
        self.assertEqual(self.tick(p, 1, 0.10, phase="takeoff", z=-.14).reason, "height_motion_reversed")

    def test_laser_takeoff_slight_overshoot_settles_and_mid_climb_reversal_faults(self):
        p = self.policy(agl_takeoff="激光辅助")
        self.tick(p, 0.0, 0.24, phase="takeoff", z=0.0)
        # 略微超调 14 cm (目标 1.74 m -> 1.88 m) 时应温和回落，不死锁也不误触发反向
        d = self.tick(p, 1.0, 1.88, phase="takeoff", z=1.64)
        self.assertEqual(d.state, "laser_takeoff")
        self.assertLess(d.vz, 0.0)
        self.tick(p, 1.5, 1.74, phase="takeoff", z=1.50)
        self.assertEqual(self.tick(p, 2.1, 1.74, phase="takeoff", z=1.50).state, "takeoff_reached")

        # 爬升中段掉高 > 10 cm 应触发反向故障
        p2 = self.policy(agl_takeoff="激光辅助")
        self.tick(p2, 0.0, 0.24, phase="takeoff", z=0.0)
        self.tick(p2, 0.4, 1.04, phase="takeoff", z=0.80)
        self.assertEqual(self.tick(p2, 0.7, 0.89, phase="takeoff", z=0.65).reason, "height_motion_reversed")

        # 激光卡死而局部 Z 上升应触发高度不一致
        p3 = self.policy(agl_takeoff="激光辅助")
        self.tick(p3, 0.0, 0.24, phase="takeoff", z=0.0)
        self.assertEqual(self.tick(p3, 0.5, 0.24, phase="takeoff", z=0.35).reason, "height_motion_disagrees")

    def test_record_only_clears_holding_on_commit_and_dropout(self):
        p = self.policy(agl_mode="只记录")
        self.assertEqual(self.tick(p, 0.0, 2.65).state, "holding")
        self.assertEqual(self.tick(p, 0.1, 2.65, segment="dash").state, "observe")
        self.assertEqual(self.tick(p, 0.2, 2.65, segment="manual").state, "rearming")
        p2 = self.policy(agl_mode="只记录")
        self.assertEqual(self.tick(p2, 0.0, 2.65).state, "holding")
        self.assertEqual(self.tick(p2, 0.1, None).reason, "range_stale_range")
        self.assertEqual(self.tick(p2, 0.2, 1.50).state, "local_z")

    def test_dash_not_interrupted_by_reset_until_exit_and_phase_isolation(self):
        p = self.policy()
        self.assertEqual(self.tick(p, 0.0, 1.2, segment="dash", resets=1).state, "observe")
        self.assertEqual(self.tick(p, 0.5, 1.2, segment="brake", resets=1).state, "observe")
        self.assertEqual(self.tick(p, 1.0, 1.2, segment="hold", resets=1).reason, "suspected_local_reset")

        # 仅开激光起飞、巡航保护关闭时，gate 阶段不因 reset 抢占任务
        p_to = self.policy(agl_mode="关闭", agl_max_enable="关闭", agl_takeoff="激光辅助")
        self.assertEqual(self.tick(p_to, 0.0, 1.2, segment="manual", resets=1).state, "local_z")

    def test_narrow_band_clamps_recovery_target_inside_deadband(self):
        # 带宽 0.52 m > 2 * (0.15 + 0.10) = 0.50 m，中点 1.26 m 位于恢复死区 [1.25, 1.27] 内
        p = self.policy(agl_min_enable="启用", agl_min_m=1.0, agl_max_enable="启用", agl_max_m=1.52)
        d = self.tick(p, 0.0, 0.95)
        self.assertEqual(d.state, "holding")
        self.assertGreater(d.vz, 0.0)
        d_mid = self.tick(p, 0.2, 1.26)
        self.assertEqual(d_mid.vz, 0.0)
        self.assertEqual(self.tick(p, 0.8, 1.26).state, "ready")


class FlightIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.obs = observation(0, 2.7)
        self.estimate = estimate()
        source = GroundClearanceInput(lambda: self.obs, (.12, 4.0))
        c = HeightConfig(agl_mode="启用", agl_max_enable="启用")
        self.control = HeightControl(c, source, lambda _: self.estimate)
        self.sp = SetpointState()
        self.sp.set_zhold_mode(4.0, 5.0, 3.0, 1.0, .3, .1, .5)
        self.pub = Mock()

    def publish(self, segment="manual", takeover=None):
        self.control.publish(self.pub, self.sp, "gate", segment, takeover, False, 3.5)
        return self.pub.publish.call_args.args[0] if self.pub.publish.called else None

    def test_publisher_uses_actual_xy_hold_vz_mask_and_logs_both_packets(self):
        with patch.multiple(F, height=self.control, setpoint=self.sp, tele=Telemetry(),
                            phase_ref=["gate"], sub_mode_ref=["manual"]):
            with patch.object(rospy, "is_shutdown", side_effect=[False, True]):
                publisher_loop(self.pub)
            msg = self.pub.publish.call_args.args[0]
            self.assertTrue(msg.type_mask & PositionTarget.IGNORE_PZ)
            self.assertTrue(msg.type_mask & PositionTarget.IGNORE_VX)
            self.assertFalse(msg.type_mask & PositionTarget.IGNORE_VZ)
            self.assertEqual((msg.position.x, msg.position.y), (0.1, -0.1))
            self.assertLess(msg.velocity.z, 0)
            self.assertIsNone(effective_z_setpoint())
            with patch.object(C, "PHASE_ENVELOPE", {"_default": (1.0, 1.0)}, create=True):
                telem = build_telemetry()
            self.assertEqual(telem["requested_setpoint"]["pz"], 3.0)
            self.assertIsNone(telem["setpoint"]["pz"])
            self.assertEqual(telem["height_protection"]["latest"]["requested"]["vz"], .5)

    def test_dash_keeps_original_z_position_and_feedforward(self):
        self.obs = observation(0, None)
        msg = self.publish("dash")
        self.assertFalse(msg.type_mask & PositionTarget.IGNORE_PZ)
        self.assertEqual((msg.position.z, msg.velocity.z), (3.0, .5))

    def test_mission_restarts_with_fresh_target_and_no_old_climb(self):
        with patch("vb09.flight.height_control.time.monotonic", side_effect=[0, .1, .8, .9]):
            self.publish()
            self.obs = observation(.1, 2.15)
            self.publish()
            self.obs = observation(.8, 2.15)
            self.publish()
            run = SimpleNamespace(_poll_operator=Mock(), rate=Mock())
            with patch.multiple(F, height=self.control, setpoint=self.sp):
                with self.assertRaises(RestartMission):
                    MissionCtx.wait_height_protection(run)
            msg = self.publish()
        self.assertEqual((msg.position.x, msg.position.y, msg.position.z), self.estimate.position)

    def test_estimator_invalid_withholds_stale_command_and_mode_confirmation(self):
        self.estimate = replace(self.estimate, valid=False)
        self.assertIsNone(self.publish())
        self.assertEqual(self.control.latest["effective"]["mode"], "WITHHELD")
        with self.assertRaisesRegex(HeightFault, "estimate_invalid"):
            self.control.decision()
        state = SimpleNamespace(mode="OFFBOARD")
        def set_mode(custom_mode):
            state.mode = custom_mode
        with patch.multiple(F, height=self.control, tele=SimpleNamespace(state=state),
                            takeover=[None], voluntary_land=[False]):
            self.assertTrue(confirm_height_land(set_mode))
        self.assertEqual(self.control.telemetry()["handoff"]["state"], "confirmed")
        self.assertIsNone(self.publish())

    def test_preflight_validates_px4_separation_and_calibrated_limits(self):
        settings = dict(EKF2_HGT_MODE=3, EKF2_RNG_AID=0, MPC_ALT_MODE=0, COM_OBL_ACT=0, COM_OBL_RC_ACT=4)
        for key, value in (("EKF2_HGT_MODE", 2), ("EKF2_RNG_AID", 1), ("MPC_ALT_MODE", 1), ("COM_OBL_ACT", 2)):
            with self.assertRaises(HeightFault):
                self.control.preflight(dict(settings, **{key: value}))
        self.control.limits = (.12, 2.6)
        with self.assertRaisesRegex(HeightFault, "测距范围"):
            self.control.preflight(settings)

    def test_preflight_checks_recovery_targets_against_calibrated_range(self):
        settings = dict(EKF2_HGT_MODE=3, EKF2_RNG_AID=0, MPC_ALT_MODE=0, COM_OBL_ACT=0, COM_OBL_RC_ACT=4)
        cases = (
            (dict(agl_min_enable="启用", agl_min_m=1.84), "下限恢复目标 2.115 m"),
            (dict(agl_min_enable="启用", agl_min_m=1.725), "下限恢复目标 2.000 m"),
            (dict(agl_max_enable="启用", agl_max_m=.46), "上限恢复目标 0.185 m"),
            (dict(agl_min_enable="启用", agl_min_m=1.70), None),
            (dict(agl_max_enable="启用", agl_max_m=.50), None),
            (dict(agl_min_enable="启用", agl_max_enable="启用", agl_min_m=.60, agl_max_m=1.11), None),
        )
        for knobs, expected_error in cases:
            with self.subTest(knobs=knobs), patch("vb09.flight.height_control.time.sleep"):
                samples = iter(observation(t, .25) for t in (0.0, .25, .50))
                reader = Mock(side_effect=lambda: next(samples))
                control = HeightControl(HeightConfig(agl_mode="启用", **knobs),
                                        GroundClearanceInput(reader, (.20, 2.0)),
                                        lambda _: self.estimate)
                if expected_error is None:
                    control.preflight(settings)
                    self.assertEqual(control.policy.baseline, .25)
                else:
                    with self.assertRaises(HeightFault) as ctx:
                        control.preflight(settings)
                    self.assertIn(expected_error, str(ctx.exception))
                    reader.assert_not_called()

    def test_pose_discontinuity_and_stale_estimator_are_observable(self):
        tele = Telemetry()
        vs, pose, status = TwistStamped(), PoseStamped(), EstimatorStatus()
        now = rospy.Time.now()
        vs.header.stamp = pose.header.stamp = now
        pose.pose.orientation.w = 1.0
        for field in ("attitude", "velocity_horiz", "velocity_vert", "pos_vert_abs", "pos_horiz_rel"):
            setattr(status, field + "_status_flag", True)
        status.pos_horiz_abs_status_flag = status.const_pos_mode_status_flag = False
        tele.set_velocity(vs)
        tele.set_pose(pose)
        tele.set_estimator_status(status)
        self.assertTrue(tele.height_estimate(now).valid)
        jumped = PoseStamped()
        jumped.header.stamp = now + rospy.Duration(.02)
        jumped.pose.position.z = .30
        jumped.pose.orientation.w = 1.0
        tele.set_pose(jumped)
        self.assertEqual(tele.height_estimate(jumped.header.stamp).reset_count, 1)
        self.assertFalse(tele.height_estimate(now + rospy.Duration(3)).valid)

        # 陈旧速度消息不应导致正常飞行误判为坐标跳变
        tele2 = Telemetry()
        old_vs = TwistStamped()
        old_vs.header.stamp = now - rospy.Duration(2.0)
        old_vs.twist.linear.z = 5.0
        tele2.set_velocity(old_vs)
        tele2.set_pose(pose)
        next_pose = PoseStamped()
        next_pose.header.stamp = now + rospy.Duration(0.1)
        next_pose.pose.position.z = 0.02
        next_pose.pose.orientation.w = 1.0
        tele2.set_pose(next_pose)
        self.assertEqual(tele2.height_estimate(next_pose.header.stamp).reset_count, 0)

    def test_pilot_takeover_handoff_withholds_setpoints_and_sanitizes_nan(self):
        self.sp.set_zhold_mode(float("nan"), 1.0, 2.0, 0.0)
        self.publish()
        payload = json.dumps(self.control.telemetry(), allow_nan=False)
        self.assertIn('"px": null', payload)

        self.pub.publish.reset_mock()
        self.control.hold_for_handoff("auto_land")
        self.control.handoff_result("pilot_takeover")
        self.assertIsNone(self.publish())
        self.assertEqual(self.control.latest["effective"]["mode"], "WITHHELD")


class WebProfileTest(unittest.TestCase):
    def test_preview_and_save_share_constraints_and_can_reload(self):
        declared = {k["key"]: k for k in schema_json()["knobs"]}
        self.assertEqual(declared["agl_min_enable"]["default"], "关闭")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"PYTHONUTF8": "1"}):
            script = str(ROOT / "stage14_mission.py")
            args = SimpleNamespace(sites_dir=tmp, script=script, scripts={"gate": script}, task="gate")
            base = {"mode": "影子", "d_back": 4.0, "agl_mode": "启用", "agl_max_enable": "启用"}
            bad = dict(base, agl_min_enable="启用", agl_min_m=2.45)
            preview = launcher.dry_run(args, bad, [])
            self.assertFalse(preview["ok"], preview)
            self.assertTrue(any("制动" in e for e in preview["errors"]), preview)
            self.assertEqual(launcher.save_site(args, {"name": "height", "knobs": bad})[0], 422)

            slow_takeoff = dict(base, agl_takeoff="激光辅助", agl_vz_max=0.15)
            preview_slow = launcher.dry_run(args, slow_takeoff, [])
            self.assertFalse(preview_slow["ok"], preview_slow)
            self.assertTrue(any("起飞超时" in e for e in preview_slow["errors"]), preview_slow)

            good = launcher.dry_run(args, base, [])
            self.assertTrue(good["ok"], good)
            self.assertEqual(good["derived"]["height_protection"]["agl_min_enable"], "关闭")
            code, body = launcher.save_site(args, {"name": "height", "knobs": base})
            self.assertEqual(code, 200, body)
            knobs, _, _, errors = load_site("height", tmp)
            self.assertFalse(errors)
            self.assertEqual(knobs, base)

            legacy = launcher.dry_run(args, {"mode": "停靠"}, [])
            self.assertTrue(legacy["ok"], legacy)
            self.assertNotIn("height_protection", legacy["derived"])


if __name__ == "__main__":
    unittest.main()
