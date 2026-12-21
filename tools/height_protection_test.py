# -*- coding: utf-8 -*-
"""离地高度保护回放、ROS 发布流与网页档案的离线测试。"""

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim" / "stubs"), str(ROOT)]

import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import EstimatorStatus, ExtendedState, PositionTarget, State

from vb09.flight import config as C, devices, height_control, mission, phases
from vb09.flight.ctx import F
from vb09.flight.devices import SetpointState, Telemetry
from vb09.flight.ground_clearance_input import BootstrapInput, GroundClearanceInput
from vb09.flight.height_config import HeightConfig, TakeoffBootstrap
from vb09.flight.height_control import HeightControl, HeightFault, RestartMission
from vb09.flight.height_policy import Estimate, HeightPolicy
from vb09.flight.log import build_telemetry, effective_z_setpoint, publisher_loop
from vb09.flight.mission import MissionCtx
from vb09.monitor import launcher
from vb09.perception.ground_clearance import GroundClearanceObservation
from vb09.profile.core import load_site, schema_json


PX4_SETTINGS = dict(EKF2_HGT_MODE=3, EKF2_RNG_AID=0, MPC_ALT_MODE=0, COM_OBL_ACT=0,
                    COM_OBL_RC_ACT=4, COM_OF_LOSS_T=1.0)


def observation(t, height, slant=None):
    if height is None:
        return GroundClearanceObservation(reason="stale_range")
    return GroundClearanceObservation(stamp_s=100.0 + t, clearance_m=height,
                                      slant_m=height if slant is None else slant,
                                      valid=True, reason="ok", beam_down_cos=1.0)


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

    def test_cruise_latches_reversal_from_mid_correction_peak(self):
        p = self.policy(agl_min_enable="启用")
        self.assertGreater(self.tick(p, 0, .40, z=1.00).vz, 0)
        self.assertGreater(self.tick(p, .7, .60, z=1.20, vz=.1).vz, 0)
        self.assertEqual(self.tick(p, 1.4, .41, z=1.01, vz=-.2).reason, "height_motion_reversed")
        self.assertFalse(p.restart())

    def test_range_plateau_during_reported_climb_latches(self):
        p = self.policy(agl_takeoff="激光辅助")
        for i in range(15):
            decision = self.tick(p, i * .06, .24, phase="takeoff", z=0, vz=.34)
        self.assertEqual(decision.reason, "takeoff_range_stalled")
        self.assertEqual(decision.vz, 0.0)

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

    def test_takeoff_after_slow_liftoff_gets_a_separate_climb_budget(self):
        p = self.policy(agl_takeoff="激光辅助")
        p.takeoff_timeout = 10.0
        self.tick(p, 0, .24, phase="takeoff", z=0)
        self.tick(p, 5.5, .28, phase="takeoff", z=.04)
        for t, height in ((7, .44), (7.25, .48), (10.1, .94)):
            d = self.tick(p, t, height, phase="takeoff", z=height - .24, vz=.30)
            self.assertEqual(d.state, "laser_takeoff")
        self.assertTrue(p.takeoff_lifted)
        self.tick(p, 13.5, 1.74, phase="takeoff", z=1.50)
        self.assertEqual(self.tick(p, 14.1, 1.74, phase="takeoff", z=1.50).state, "takeoff_reached")

    def test_takeoff_0035_brakes_before_the_unchanged_ceiling(self):
        p = self.policy(agl_takeoff="激光辅助", agl_takeoff_vz_max=2.)
        p.takeoff_h, p.baseline = 7., .089
        self.assertEqual(p.config.resolved_takeoff_max_m(7.), 7.75)
        self.assertEqual(self.tick(p, 0, .089, phase="takeoff", z=2.177).vz, 2.)
        self.tick(p, 1, .40, phase="takeoff", z=2.488)
        d = self.tick(p, 7, 6.50, phase="takeoff", z=8.588, vz=.95)
        self.assertLess(d.vz, .95)
        self.assertEqual(d.reason, "braking")
        self.assertGreater(d.vz, 0.)
        # 继续上升并已触线时仍立即保护。故障报告的速度只有两位小数。
        d = self.tick(p, 7.2, 6.696, phase="takeoff", z=8.922, vz=.951)
        self.assertEqual((d.reason, d.vz), ("takeoff_upper_limit", 0.))

    def test_braking_to_zero_cannot_hide_frozen_range_during_ascent(self):
        p = self.policy(agl_takeoff="激光辅助", agl_takeoff_vz_max=2.)
        p.takeoff_h, p.baseline = 7., .089
        for i in range(700):
            t = i * .02
            z, dh = min(7.2, t * .6), min(6.94, max(0., t - .12) * .6)
            obs = replace(observation(t - .12, p.baseline + dh), age_s=.12)
            d = p.update(t, "takeoff", "", obs, estimate(z, .6 if z < 7.2 else 0.))
            if d.state == "fault":
                break
        self.assertEqual(d.reason, "takeoff_range_stalled")

    def test_laser_takeoff_brakes_with_tracking_lag_and_delayed_range(self):
        for cap, tracking in ((2., .95), (2., 2.), (1., 1.), (.45, .45)):
            with self.subTest(cap=cap, tracking=tracking):
                p = self.policy(agl_takeoff="激光辅助", agl_takeoff_vz_max=cap)
                p.takeoff_h, p.baseline = 7., .089
                z = vz = 0.
                history = [0., 0., 0.]
                for i in range(1500):
                    # 每拍 20 ms，测距落后两拍，速度响应有 0.25 s 的一阶滞后。
                    t = i * .02
                    obs = replace(observation(t - .04, p.baseline + history[-3]), age_s=.04)
                    d = p.update(t, "takeoff", "", obs, estimate(2.177 + z, vz))
                    self.assertNotEqual(d.state, "fault", (i, z, vz, d))
                    self.assertLessEqual(d.vz, cap)
                    if d.state == "takeoff_reached":
                        break
                    vz += (min(tracking, d.vz) - vz) * .02 / .25
                    z += vz * .02
                    history.append(z)
                self.assertEqual(d.state, "takeoff_reached")
                self.assertAlmostEqual(z, 7., delta=p.takeoff_tolerance)

    def test_configured_takeoff_speed_and_total_deadline(self):
        p = self.policy(agl_takeoff="激光辅助", agl_vz_max=0.45,
                        agl_takeoff_vz_max=1.0, takeoff_max_s=8.0)
        p.takeoff_timeout = 4.0
        p.takeoff_climb_timeout = 2.0
        first = self.tick(p, 0, .24, phase="takeoff", z=0)
        self.assertEqual(first.vz, 1.0)
        self.assertEqual(p.config.agl_vz_max, 0.45)
        for t, height in ((1, .44), (1.25, .48), (5.0, .82), (7.9, 1.1)):
            self.assertEqual(self.tick(p, t, height, phase="takeoff", z=height - .24).state,
                             "laser_takeoff")
        self.assertEqual(self.tick(p, 8, 1.2, phase="takeoff", z=.96).reason,
                         "takeoff_total_timeout")

        p = self.policy(agl_takeoff="激光辅助", takeoff_max_s=8.0)
        p.takeoff_timeout = 4.0
        self.tick(p, 0, .24, phase="takeoff", z=0)
        self.assertEqual(self.tick(p, 4, .24, phase="takeoff", z=0).reason, "takeoff_no_liftoff")

    def test_takeoff_never_lifts_from_local_z_drift_on_its_own(self):
        p = self.policy(agl_takeoff="激光辅助")
        p.takeoff_timeout = 10.0
        for t, height, z in ((0, .24, 0), (5, .24, .05), (8, .25, .08), (9.9, .25, .12)):
            self.assertEqual(self.tick(p, t, height, phase="takeoff", z=z).reason, "waiting_for_liftoff")
        self.assertEqual(self.tick(p, 10, .25, phase="takeoff", z=.12).reason, "takeoff_no_liftoff")
        self.assertFalse(p.takeoff_lifted)

    def test_sustained_range_progress_does_not_accumulate_past_stall_error(self):
        p = self.policy(agl_takeoff="激光辅助")
        for i in range(1, 31):
            height = .24 + i * .01
            d = self.tick(p, i * .1, height, phase="takeoff", z=i * .01, vz=.23)
            self.assertEqual(d.state, "laser_takeoff")

    def test_low_speed_takeoff_detects_stuck_range_after_liftoff(self):
        for cap in (.05, .08, .09):
            with self.subTest(cap=cap):
                p = self.policy(agl_takeoff="激光辅助", agl_takeoff_vz_max=cap)
                for step in range(200):
                    t = step * .05
                    z = cap * t
                    d = self.tick(p, t, .24 + min(z, .30), phase="takeoff", z=z, vz=cap)
                    if d.state == "fault":
                        break
                self.assertTrue(p.takeoff_lifted)
                self.assertEqual(d.reason, "takeoff_range_stalled")
                self.assertLess(z - .30, .16)

    def test_low_speed_takeoff_detects_reversal_from_mid_climb_peak(self):
        p = self.policy(agl_takeoff="激光辅助", agl_takeoff_vz_max=.08)
        for t, z in ((0, 0), (1.5, .12), (1.7, .136), (3.75, .30)):
            d = self.tick(p, t, .24 + z, phase="takeoff", z=z)
            self.assertEqual(d.state, "laser_takeoff")
        self.assertTrue(p.takeoff_lifted)
        d = self.tick(p, 4.2, .43, phase="takeoff", z=.19)
        self.assertEqual(d.reason, "height_motion_reversed")

    def test_takeoff_0037_stops_ascending_while_rechecking_and_cannot_reset_guard(self):
        p = self.policy(agl_takeoff="激光辅助")
        for t, dz in ((0., 0.), (.3, .12), (.5, .25)):
            self.tick(p, t, .24 + dz, phase="takeoff", z=dz)
        d = self.tick(p, 1., 1.07, phase="takeoff", z=1.17)
        self.assertEqual((d.state, d.reason, d.vz), ("laser_takeoff", "checking_height_motion", 0.))
        d = self.tick(p, 1.21, 1.07, phase="takeoff", z=1.17)
        self.assertEqual(d.reason, "height_motion_disagrees")

    def test_transient_disagreement_requires_settled_distinct_samples(self):
        p = self.policy(agl_takeoff="激光辅助", agl_takeoff_max_m=4.)
        for t, dz in ((0., 0.), (.3, .12), (.5, .25)):
            self.tick(p, t, .24 + dz, phase="takeoff", z=dz)
        for t, dz, dh, vz in ((1., 1.17, .83, 1.3), (1.02, 1.19, .96, 1.3), (1.2, 1.2, 1.2, 0.)):
            d = self.tick(p, t, .24 + dh, phase="takeoff", z=dz, vz=vz)
            self.assertEqual((d.reason, d.vz), ("checking_height_motion", 0.))
        d = p.update(1.22, "takeoff", "", observation(1.2, 1.44), estimate(z=1.2))
        self.assertEqual(d.vz, 0.)
        self.assertGreater(self.tick(p, 1.24, 1.44, phase="takeoff", z=1.2).vz, 0.)

    def test_recheck_does_not_accept_replay_or_unsettled_range(self):
        p = self.policy(agl_takeoff="激光辅助")
        for t, dz in ((0., 0.), (.3, .12), (.5, .25)):
            self.tick(p, t, .24 + dz, phase="takeoff", z=dz)
        for i, (stamp, dh) in enumerate(((1., .83), (.90, .83), (.92, .96), (.94, .96), (1.1, .96), (1.12, 1.11))):
            d = p.update(1. + .02 * i, "takeoff", "", observation(stamp, .24 + dh), estimate(z=1.17))
            self.assertEqual(d.reason, "checking_height_motion")
        self.assertGreater(self.tick(p, 1.14, 1.36, phase="takeoff", z=1.17).vz, 0.)

    def test_bootstrap_uses_the_on_ground_time_origin_for_paired_motion(self):
        p = self.boot_policy()
        p.takeoff_sample = lambda t: ((t - 100.) * .16, (t - 100.) * .16, 0)
        for i in range(101):
            t, z = i * .02, i * .02 * .16
            laser = observation(t, .15 + z, .05 + z) if t >= 1.1 else observation(t, None)
            d = p.update(t, "takeoff", "", laser, estimate(z=z, vz=.16), observation(t, .15 + z))
            self.assertNotEqual(d.state, "fault", d)
        self.assertEqual(d.state, "laser_takeoff")
        self.assertAlmostEqual(p.takeoff_comparison["paired_dz_m"], .32)

    def test_takeoff_aligned_local_and_vins_increments_do_not_rebase_local_control(self):
        p = self.policy(agl_takeoff="激光辅助")
        tele = Telemetry()
        p.takeoff_sample = tele.takeoff_sample
        # 故意给局部 Z 增加固定零偏，给激光 0.16 s 时延。
        def rise(t):
            return max(0., t - 100.2) + max(0., t - 100.6)

        for i in range(51):
            t = 100. + .02 * i
            z = rise(t)
            pose = PoseStamped()
            pose.header.stamp = rospy.Time(t)
            pose.pose.position.z = z + 2.2
            pose.pose.orientation.w = 1.
            vins = SimpleNamespace(header=SimpleNamespace(stamp=rospy.Time(t), frame_id="world"),
                                   pose=SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(z=z-8.))))
            with patch.object(rospy.Time, "now", return_value=rospy.Time(t)):
                tele.set_pose(pose)
                tele.set_vins_odom(vins)
            if i >= 8:
                dh = rise(t - .16)
                d = self.tick(p, t - 100.16, .24 + dh, phase="takeoff", z=z + 2.2)
                self.assertEqual(d.state, "laser_takeoff", (t, d, p.takeoff_comparison))
        self.assertTrue(p.takeoff_comparison["used_pair"])
        self.assertAlmostEqual(p.takeoff_comparison["paired_dz_m"], .88)
        self.assertAlmostEqual(p.takeoff_comparison["vins_dz_m"], .88)
        self.assertAlmostEqual(p.takeoff_comparison["latest_dz_m"], 1.2)
        self.assertIsNone(tele.takeoff_sample(101.01)[0])
        # 序列回退后不能跨重置插值。
        with patch.object(rospy.Time, "now", return_value=rospy.Time(100.35)):
            pose.header.stamp = rospy.Time(100.35)
            tele.set_pose(pose)
        self.assertIsNone(tele.takeoff_sample(100.4)[0])

    def test_takeoff_multirate_smooth_climb_with_delayed_range(self):
        def rise(t):
            return max(0., t) ** 2 if t < 1. else 2. * t - 1.

        for rate in (8, 10, 15):
            p = self.policy(agl_takeoff="激光辅助", agl_takeoff_vz_max=2.)
            p.takeoff_h = 7.
            local, vision = devices._HeightWindow(), devices._HeightWindow()
            p.takeoff_sample = lambda s: (local.at(s), vision.at(s), (local.epoch, vision.epoch))
            paired = False
            # 600 Hz 离散时基；位姿 15 Hz，测距 30 Hz，发布 50 Hz。
            for i in range(-300, 1000):
                t = i / 600.
                if i % 40 == 0:
                    local.add(100. + t, rise(t) + 2.2, 100. + t)
                if i % (600 // rate) == 0:
                    vision.add(100. + t, rise(t) - 8., 100. + t, vision=True)
                if i % 12 or i < -120:
                    continue
                measured = (i // 20 * 20) / 600. - .16
                obs = replace(observation(measured, .24 + rise(measured)), age_s=t - measured)
                est = estimate(2.2 + rise(i // 40 * 40 / 600.), max(0., min(2., 2. * t)))
                d = p.update(t + .2, "takeoff", "", obs, est)
                self.assertNotEqual(d.state, "fault", (rate, t, d, p.takeoff_comparison))
                c = p.takeoff_comparison
                if abs(c["latest_dz_m"] - c["range_dh_m"]) > .25 and c["used_pair"]:
                    paired = True
            self.assertTrue(paired, rate)
            self.assertEqual(vision.epoch, 0)
            vision.add(101.75, 0., 101.75, vision=True)
            self.assertGreater(vision.epoch, 0)

    def test_takeoff_time_pair_rejects_broken_streams_and_no_extrapolation(self):
        window = devices._HeightWindow()
        window.add(1., .10, 1.)
        window.add(1.10, .16, 1.11)
        self.assertAlmostEqual(window.at(1.05), .13)
        self.assertIsNone(window.at(1.11))
        for t, z, received in ((1.10, .16, 1.11), (1.12, 1., 1.12), (1.60, 1., 1.60),
                               (1.62, float("nan"), 1.62)):
            epoch = window.epoch
            window.add(t, z, received, vision=True)
            self.assertGreater(window.epoch, epoch)
        self.assertIsNone(window.at(1.60))

    def test_vins_reversal_or_conflict_is_not_corroboration(self):
        for vins in (-.105, .02):
            p = self.policy(agl_takeoff="激光辅助")
            p.takeoff_sample = lambda t: (0., 0., 0) if t == 100. else (.29, vins, 0)
            for t, dz in ((0., 0.), (.3, .12), (.5, .14)):
                self.tick(p, t, .24 + dz, phase="takeoff", z=dz)
            d = self.tick(p, .6, .38, phase="takeoff", z=.40)
            self.assertFalse(p.takeoff_comparison["used_pair"])
            self.assertEqual(d.reason, "checking_height_motion")

    def test_takeoff_alignment_keeps_gross_disagreement_and_vins_counterevidence(self):
        for latest, vins in ((.95, .42), (.73, .73)):
            p = self.policy(agl_takeoff="激光辅助")
            p.takeoff_sample = lambda t: (0., 0., 0) if t == 100. else (.42, vins, 0)
            self.tick(p, 0., .24, phase="takeoff", z=0.)
            self.tick(p, .3, .66, phase="takeoff", z=.42)
            d = self.tick(p, .6, .66, phase="takeoff", z=latest)
            if latest == .95:
                self.assertEqual(d.reason, "height_motion_disagrees")
            else:
                self.assertEqual(d.vz, 0.)
                self.assertEqual(self.tick(p, .81, .66, phase="takeoff", z=latest).reason,
                                 "height_motion_disagrees")

    def test_takeoff_disagreement_recovers_briefly_but_sustained_disagreement_faults(self):
        p = self.policy(agl_takeoff="激光辅助")
        for t, height, z in ((0, .24, 0), (.5, .44, .20), (.75, .49, .25),
                             (1.0, .54, .57), (1.1, .60, .59), (1.2, .65, .69)):
            self.assertEqual(self.tick(p, t, height, phase="takeoff", z=z).state, "laser_takeoff")
        self.assertEqual(self.tick(p, 1.45, .68, phase="takeoff", z=.72).reason, "height_motion_disagrees")
        fault = HeightFault(p.decision.reason, p.motion_fault_details)
        message = fault.terminal_message()
        self.assertIn("飞控在局部坐标系中估算的竖直位置", message)
        self.assertIn("下视激光测距的离地高度比本段起点变化 +0.44 m", message)
        self.assertIn("两路高度变化之差连续超过判定门限 0.25 s", message)
        self.assertIn("已确认离地", message)

    def test_takeoff_climb_deadline_remains_bounded(self):
        p = self.policy(agl_takeoff="激光辅助")
        p.takeoff_timeout = 10.0
        self.tick(p, 0, .24, phase="takeoff", z=0)
        self.tick(p, 1, .44, phase="takeoff", z=.20)
        self.tick(p, 1.25, .49, phase="takeoff", z=.25)
        self.assertEqual(self.tick(p, 11.25, .70, phase="takeoff", z=.46).reason, "protected_takeoff_timeout")

    def test_laser_descent_brakes_before_handoff_and_delegates_above_range(self):
        p = self.policy(agl_landing="激光辅助")
        d = self.tick(p, 0, .51, phase="descend", z=.27, vz=-.4)
        self.assertEqual((d.state, d.vz), ("land_settling", 0.0))
        p = self.policy(agl_landing="激光辅助")
        obs = replace(observation(0, 6.0), valid=False, reason="above_calibrated_range")
        d = p.update(0, "descend", "", obs, estimate())
        self.assertEqual((d.state, d.reason, d.vz), ("land_handoff", "above_laser_range", 0.0))

    def boot_policy(self):
        policy = HeightPolicy(HeightConfig(agl_takeoff="激光辅助"), 1.5, .2, .5)
        boot = TakeoffBootstrap(max_vz_mps=.18, timeout_s=2.0, max_clearance_m=.44, agreement_m=.025)
        policy.initialize(estimate(z=0), .15, ground_slant_limits=(.04, .06),
                          bootstrap=boot, sensor_floor=.20, sensor_slant_min=.10)
        return policy

    def test_bootstrap_cannot_arm_laser_from_fake_ground_plateau(self):
        p = self.boot_policy()
        for t in (0, .2, .4, .6, .8):
            fake = observation(t, .35, slant=.25)
            decision = p.update(t, "takeoff", "", fake, estimate(z=0), observation(t, .15))
            self.assertEqual((decision.state, decision.vz), ("takeoff_bootstrap", .18))
        d = p.update(2, "takeoff", "", fake, estimate(z=0), observation(2, .15))
        self.assertEqual(d.reason, "takeoff_range_acquire_timeout")

    def test_bootstrap_uses_independent_slant_bound_and_new_matched_samples(self):
        p = self.boot_policy()
        self.assertEqual(p.update(0, "takeoff", "", observation(0, .35, .25),
                                  estimate(z=0), observation(0, .15)).state, "takeoff_bootstrap")
        # 读数彼此接近，但参考净空对应的实际斜距下界仍在近端。
        for t in (.15, .40, .70):
            d = p.update(t, "takeoff", "", observation(t, .245, .12),
                         estimate(z=.08), observation(t, .23))
            self.assertEqual(d.state, "takeoff_bootstrap")
        # 两路同步、新鲜、且独立投影证明主光束实际离开近端。
        fixes = ((.80, .27), (1.05, .30), (1.35, .32))
        for t, height in fixes:
            d = p.update(t, "takeoff", "", observation(t, height, height - .10),
                         estimate(z=height - .18, vz=.12), observation(t, height))
        self.assertEqual(d.state, "laser_takeoff")
        self.assertEqual(p.baseline, .15)
        self.assertFalse(p.bootstrap_pending)

    def test_bootstrap_reference_loss_stops_climb(self):
        p = self.boot_policy()
        p.update(0, "takeoff", "", observation(0, .35), estimate(z=0), observation(0, .15))
        d = p.update(.15, "takeoff", "", observation(.15, .35), estimate(z=.02), observation(.15, None))
        self.assertEqual((d.reason, d.vz), ("range_stale_range", 0.0))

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

    def test_local_z_descent_requires_a_trusted_estimate_but_can_lose_range(self):
        self.obs = observation(0, None)
        self.control.publish(self.pub, self.sp, "descend", "", None, False, 3.5)
        self.pub.publish.assert_called_once()
        self.assertEqual(self.control.effective["pz"], 3.0)

        for kwargs, reason in (({"valid": False}, "estimate_invalid"),
                               ({"resets": 1}, "suspected_local_reset")):
            with self.subTest(reason=reason):
                controller = HeightControl(self.control.config, self.control.read_ground_clearance,
                                           lambda _: estimate(**kwargs))
                self.pub.reset_mock()
                controller.publish(self.pub, self.sp, "descend", "", None, False, 3.5)
                self.pub.publish.assert_not_called()
                self.assertEqual(controller.effective["mode"], "WITHHELD")
                with self.assertRaisesRegex(HeightFault, reason):
                    controller.decision()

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
        tele = Telemetry()
        state = State()
        state.mode = "OFFBOARD"
        clock = [10.0]

        def set_mode(custom_mode):
            state_now = State()
            state_now.mode = custom_mode
            clock[0] += 0.01
            tele.set_state(state_now)
            return SimpleNamespace(mode_sent=True)
        fake_time = SimpleNamespace(monotonic=lambda: clock[0])
        immediate = SimpleNamespace(Thread=lambda target, **_: SimpleNamespace(start=target))
        with patch.object(devices, "time", fake_time), patch.object(phases, "time", fake_time), \
                patch.object(phases, "threading", immediate), \
                patch.multiple(F, height=self.control, tele=tele, abort_flag=Event(),
                               takeover=[None], voluntary_land=[False], landing_handoff=[None]):
            tele.set_state(state)
            self.assertTrue(phases.confirm_auto_land(set_mode))
        self.assertEqual(self.control.telemetry()["handoff"]["state"], "confirmed")
        self.assertIsNone(self.publish())

    def test_preflight_validates_px4_separation_and_calibrated_limits(self):
        settings = PX4_SETTINGS
        for key, value in (("EKF2_HGT_MODE", 2), ("EKF2_RNG_AID", 1), ("MPC_ALT_MODE", 1), ("COM_OBL_ACT", 2)):
            with self.assertRaises(HeightFault):
                self.control.preflight(dict(settings, **{key: value}))
        self.control.limits = (.12, 2.6)
        with self.assertRaisesRegex(HeightFault, "测距范围"):
            self.control.preflight(settings)
        configured = HeightControl(HeightConfig(agl_takeoff="激光辅助", agl_px4_height_source="GPS"),
                                   None, lambda _: self.estimate)
        with self.assertRaisesRegex(HeightFault, "期望的 GPS 不一致"):
            configured.preflight(settings)

    def test_preflight_warns_on_tight_takeoff_time_and_still_checks_ground_slant(self):
        source = GroundClearanceInput(lambda: self.obs, (.12, 4.0))
        cfg = HeightConfig(agl_takeoff="激光辅助", agl_vz_max=.20, takeoff_max_s=8)
        control = HeightControl(cfg, source, lambda _: self.estimate)
        with patch("vb09.flight.height_control.rospy.logwarn") as logwarn:
            with self.assertRaisesRegex(HeightFault, "ground_slant_limits_m"):
                control.preflight(PX4_SETTINGS)
        self.assertTrue(any("起飞时限" in str(call.args[0]) for call in logwarn.call_args_list))

    def test_protected_takeoff_completes_with_budget_based_on_speed_cap(self):
        config = HeightConfig(agl_takeoff="激光辅助", agl_takeoff_vz_max=.10)
        with patch.object(C, "TAKEOFF_HEIGHT", 1.5):
            control = HeightControl(config, None, lambda _: self.estimate)
        self.assertEqual(control.takeoff_climb_timeout, 18)
        policy = control.policy
        policy.initialize(estimate(z=0), baseline=.24)
        for step in range(320):
            t = step * .05
            z = min(t * .10, 1.5)
            d = policy.update(t, "takeoff", "", observation(t, .24 + z), estimate(z=z, vz=.10))
            self.assertNotEqual(d.state, "fault", d)
            if d.state == "takeoff_reached":
                break
        self.assertEqual(d.state, "takeoff_reached")

    def test_preflight_checks_recovery_targets_against_calibrated_range(self):
        settings = PX4_SETTINGS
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
                                        GroundClearanceInput(reader, (.20, 2.0), (.23, .27)),
                                        lambda _: self.estimate)
                if expected_error is None:
                    control.preflight(settings)
                    self.assertEqual(control.policy.baseline, .25)
                else:
                    with self.assertRaises(HeightFault) as ctx:
                        control.preflight(settings)
                    self.assertIn(expected_error, str(ctx.exception))
                    reader.assert_not_called()

    def test_blind_ground_rejects_valid_looking_plateau_without_reference(self):
        source = GroundClearanceInput(lambda: observation(0, .35, .25), (.18, 4.0), (.04, .06))
        control = HeightControl(HeightConfig(agl_takeoff="激光辅助"), source, lambda _: estimate(z=0))
        with self.assertRaisesRegex(HeightFault, "独立近距参考"):
            control.preflight(PX4_SETTINGS)

    def test_static_slant_at_spec_minimum_allows_projected_ground_clearance(self):
        slant = struct.unpack("f", struct.pack("f", .05))[0]
        samples = Mock(side_effect=[observation(t, .0492, slant) for t in (0, .25, .50, .55)])
        source = GroundClearanceInput(samples, (.05, 12.0), (.05, .20))
        control = HeightControl(HeightConfig(agl_takeoff="激光辅助"), source, lambda _: estimate(z=0))
        with patch("vb09.flight.height_control.time.sleep"):
            control.preflight(PX4_SETTINGS)
        self.assertAlmostEqual(control.policy.baseline, .0492)
        control.prepare_stage((0.0, 0.0, 0.0))
        control.publish(self.pub, self.sp, "takeoff", "", None, False, 3.5)
        self.assertEqual(control.latest["decision"]["state"], "laser_takeoff")
        self.assertEqual(control.latest["effective"]["vz"], .45)

    def test_local_takeoff_checks_measured_manual_laser_handoff_only(self):
        # 1.50 m 起飞、0.10 m 静置、0.15 m 余量，接管至少需要超过 1.75 m 的装机上限。
        manual = HeightConfig(agl_manual="激光定高", agl_takeoff_max_m=1.)
        self.assertFalse(manual.active)
        for cfg, upper, start, reject in ((manual, 1.55, True, True), (manual, 1.75, True, True),
                                         (manual, 1.76, True, False), (manual, 1.55, False, False),
                                         (HeightConfig(agl_dock="激光定高"), 1.55, True, False)):
            with self.subTest(upper=upper, stage=cfg.hold_summary, manual_start=start):
                samples = Mock(side_effect=[observation(t, .1) for t in (0., .25, .50)])
                source = GroundClearanceInput(samples, (.05, upper), (.05, .20))
                control = HeightControl(cfg, source, lambda _: estimate(z=0.))
                with patch("vb09.flight.height_control.time.sleep"), \
                        (self.assertRaisesRegex(HeightFault, "手动激光") if reject else nullcontext()):
                    control.preflight(PX4_SETTINGS, manual_start=start)

    def test_slant_rounding_does_not_allow_blind_range_or_bypass_flight_limits(self):
        for slant, clearance, reason in ((.04, .05, "below_reliable_slant"),
                                          (.05, .0492, "below_calibrated_range")):
            source = GroundClearanceInput(lambda: observation(0, clearance, slant), (.05, 12.0), (.05, .20))
            control = HeightControl(HeightConfig(agl_takeoff="激光辅助"), source, lambda _: estimate(z=0))
            self.assertEqual(control.observe().reason, reason)
            if slant < .05:
                self.assertEqual(control.observe(allow_ground_baseline=True).reason, reason)

    def test_takeoff_reuses_preflight_float_rounding_at_static_window_upper_edge(self):
        # 20 cm 作为窗口上限时，float32 舍入会让斜距比十进制上限略大。
        slant = struct.unpack("f", struct.pack("f", .20))[0]
        samples = Mock(side_effect=[observation(t, .19, slant) for t in (0, .25, .50, .55)])
        source = GroundClearanceInput(samples, (.10, 4.0), (.18, .20))
        control = HeightControl(HeightConfig(agl_takeoff="激光辅助"), source, lambda _: estimate(z=0))
        with patch("vb09.flight.height_control.time.sleep"):
            control.preflight(PX4_SETTINGS)
        control.publish(self.pub, self.sp, "takeoff", "", None, False, 3.5)
        self.assertEqual(control.latest["decision"]["state"], "laser_takeoff")

    def test_static_ground_band_rejects_plausible_but_wrong_ranges(self):
        clock = Mock(side_effect=[0.0, .01, 5.0])
        source = GroundClearanceInput(lambda: observation(0, .35, .25), (.18, 4.0), (.12, .14))
        control = HeightControl(HeightConfig(agl_takeoff="激光辅助"), source, lambda _: estimate(z=0))
        with patch.object(height_control, "time", SimpleNamespace(monotonic=clock, sleep=Mock())):
            with self.assertRaisesRegex(HeightFault, "静置激光斜距 0.250 m 超出装机标定范围"):
                control.preflight(PX4_SETTINGS)
        record = control.records[-1]
        self.assertEqual(record["event"], "preflight_failed")
        self.assertEqual(record["ground_slant_limits"], (.12, .14))

    def test_bootstrap_preflight_uses_independent_ground_measurement(self):
        samples = iter(observation(t, .15) for t in (0, .25, .50))
        boot = BootstrapInput(TakeoffBootstrap(.18, 2.0, .44, .025), lambda: next(samples), lambda: True)
        primary = Mock(return_value=observation(0, .35, .25))
        source = GroundClearanceInput(primary, (.18, 4.0), (.04, .06), bootstrap=boot)
        control = HeightControl(HeightConfig(agl_takeoff="激光辅助"), source, lambda _: estimate(z=0))
        with patch("vb09.flight.height_control.time.sleep"):
            control.preflight(PX4_SETTINGS)
        self.assertEqual(control.policy.baseline, .15)
        self.assertTrue(control.policy.bootstrap_pending)
        primary.assert_not_called()

    def test_laser_takeoff_keeps_local_ceiling_guard_even_at_zero_demand(self):
        cfg = HeightConfig(agl_takeoff="激光辅助")
        source = GroundClearanceInput(lambda: self.obs, (.05, 12.))
        for last_dh in (6.94, 5.30):
            with patch.object(C, "TAKEOFF_HEIGHT", 7.):
                c = HeightControl(cfg, source, lambda _: self.estimate)
            c.policy.initialize(estimate(z=.42), .089)
            for t, dz, vz in ((0., 0., 0.), (.5, .25, .55), (.8, .40, .55), (12., 6.94, .55)):
                self.obs = replace(observation(t, .089 + (last_dh if t == 12. else dz)), age_s=.12)
                self.estimate = estimate(.42 + dz, vz)
                with patch("vb09.flight.height_control.time.monotonic", return_value=t):
                    c.publish(self.pub, self.sp, "takeoff", "", None, False, 7.5)
            self.assertEqual(c.latest["decision"]["reason"], "local_z_ceiling_margin")

    def test_local_z_takeoff_is_velocity_limited_and_agl_ceiling_stops_climb(self):
        self.obs = observation(0, .24)
        self.estimate = estimate(z=0)
        self.control.config = replace(self.control.config, agl_takeoff_max_m=1.0)
        self.control.policy.config = self.control.config
        self.control.policy.initialize(self.estimate, .24)
        self.control.publish(self.pub, self.sp, "takeoff", "", None, False, 3.5)
        self.assertIsNone(self.control.effective["pz"])
        self.assertEqual(self.control.effective["vz"], .45)
        self.obs = observation(.2, 1.10)
        self.control.publish(self.pub, self.sp, "takeoff", "", None, False, 3.5)
        self.assertEqual(self.control.latest["decision"]["reason"], "takeoff_upper_limit")
        self.assertIsNone(self.control.effective["pz"])
        self.assertEqual(self.control.effective["vz"], 0)

    def test_land_during_local_z_takeoff_blocks_old_position_target(self):
        self.control.publish(self.pub, self.sp, "takeoff", "", None, True, 3.5)
        self.assertEqual(self.control.effective["mode"], "XY_HOLD_VZ")
        self.assertIsNone(self.control.effective["pz"])
        self.assertEqual(self.control.effective["vz"], 0)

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


class ManualLandingTest(unittest.TestCase):
    def setUp(self):
        self.control = Mock(config=HeightConfig(agl_landing="激光辅助"))
        self.control.decision.return_value = SimpleNamespace(state="local_z", blocks_mission=False)
        change = patch.multiple(F, height=self.control, takeover=[None], land_flag=Event(), direct_land=Event(),
                                land_reason=[None], abort_flag=Event(), abort_reason=[None],
                                sub_mode_ref=["manual"])
        change.start()
        self.addCleanup(change.stop)
        self.ctx = SimpleNamespace(keys=Mock(), seg="manual", back_ok=False, land_deferred=None)
        self.ctx.keys.poll.return_value = (None, {"l"}, False, 1)

    def test_manual_j_uses_normal_exit_for_both_height_references(self):
        self.ctx.keys.poll.return_value = (None, {"j"}, False, 1)
        for control in (self.control, None, Mock(config=HeightConfig())):
            if control is not None:
                control.decision.return_value.blocks_mission = False
            with patch.object(F, "height", control), self.assertRaises(mission._ManualLanding):
                MissionCtx._poll_operator(self.ctx, False)
            self.assertFalse(F.land_flag.is_set())
            self.assertFalse(F.direct_land.is_set())
            self.assertIsNone(F.land_reason[0])

    def test_j_ignored_outside_manual_or_during_protection(self):
        self.ctx.keys.poll.return_value = (None, {"j"}, False, 1)
        for seg in ("patrol_review", "commit", "dash", "brake", "manual"):
            self.ctx.seg = seg
            self.control.decision.return_value.blocks_mission = seg == "manual"
            MissionCtx._poll_operator(self.ctx, seg in ("dash", "brake"))
            self.assertFalse(F.land_flag.is_set())
        self.control.decision.return_value.blocks_mission = False
        MissionCtx._poll_operator(self.ctx, False, allow_back=False)

    def test_terminal_j_and_repeated_l_both_orders(self):
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        with os.fdopen(slave) as tty, patch.object(sys, "stdin", tty), devices.KeyReader() as keys:
            self.ctx.keys = keys
            os.write(master, b"Jjj")
            with self.assertRaises(mission._ManualLanding):
                MissionCtx._poll_operator(self.ctx, False)
            for batch in (b"jLlJ", b"Lj", b"LLLLL", b"l"):
                os.write(master, batch)
                with self.assertRaises(mission.GateStop):
                    MissionCtx._poll_operator(self.ctx, False)
                self.assertTrue(F.direct_land.is_set())
                self.assertEqual(F.land_reason[0], "gate L 键")

    def test_manual_transition_only_preserves_safety_keys(self):
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        with os.fdopen(slave) as tty, patch.object(sys, "stdin", tty):
            os.write(master, b"jtwgL")
            with devices.KeyReader(preserve_pending=True) as keys:
                os.write(master, b"xtj")
                keys.drain()
                self.assertEqual(keys.poll()[:2], (None, {"l", "x"}))

    def test_emergency_and_eof_win_over_manual_j(self):
        self.ctx.keys.poll.return_value = (None, {"j"}, False, 1)
        for reason in ("battery low", "VIO stale"):
            F.land_flag.set()
            F.land_reason[0] = reason
            with self.assertRaises(mission.GateStop):
                MissionCtx._poll_operator(self.ctx, False)
            self.assertTrue(F.land_flag.is_set())
            self.assertEqual(F.land_reason[0], reason)
        F.land_flag.clear()
        self.ctx.keys.poll.return_value = (None, {"j"}, True, 1)
        with self.assertRaises(mission.GateStop):
            MissionCtx._poll_operator(self.ctx, False)
        self.assertIn("EOF", F.land_reason[0])

    def test_manual_keys_do_not_override_takeover_or_abort(self):
        self.ctx.keys.poll.return_value = (None, {"j", "l"}, False, 2)
        F.takeover[0] = "POSCTL"
        with self.assertRaisesRegex(mission.GateStop, "接管"):
            MissionCtx._poll_operator(self.ctx, False)
        self.assertFalse(F.direct_land.is_set())
        F.takeover[0] = None
        F.land_flag.clear()
        self.ctx.keys.poll.return_value = (None, {"j", "l", "x"}, False, 3)
        with self.assertRaisesRegex(RuntimeError, "X 键"):
            MissionCtx._poll_operator(self.ctx, False)
        self.assertTrue(F.abort_flag.is_set())

    def test_l_outside_manual_or_during_protection_keeps_land_behavior(self):
        for seg, blocked in (("manual", True), ("patrol_review", False), ("commit", False)):
            with self.subTest(seg=seg):
                F.land_flag.clear()
                self.ctx.seg = seg
                self.control.decision.return_value.blocks_mission = blocked
                with self.assertRaises(mission.GateStop):
                    MissionCtx._poll_operator(self.ctx, False)
                self.assertTrue(F.land_flag.is_set())
        F.land_flag.clear()
        self.ctx.seg = "dash"
        MissionCtx._poll_operator(self.ctx, True)
        self.assertEqual(self.ctx.land_deferred, "gate L 键")

    def test_queued_l_survives_terminal_transition_after_j(self):
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        with os.fdopen(slave) as tty, patch.object(sys, "stdin", tty):
            os.write(master, b"l")
            with patch.object(rospy, "Rate") as rate:
                rate.return_value.sleep.side_effect = AssertionError("未立即响应 L")
                phases.laser_descend()
        self.control.hold_for_handoff.assert_called_once_with("laser_descend L 键")
        self.assertTrue(F.land_flag.is_set())

    def test_loss_of_terminal_during_switch_or_descent_requests_handoff(self):
        closed = Mock()
        closed.poll.return_value = (None, set(), True, 0)
        broken = Mock()
        broken.poll.side_effect = OSError("tty")
        for keys in (None, closed, broken):
            F.land_flag.clear()
            self.control.reset_mock()
            with patch.object(phases, "_safety_keys", return_value=nullcontext(keys)), \
                    patch.object(rospy, "Rate") as rate:
                rate.return_value.sleep.side_effect = AssertionError("终端断开后仍在下降")
                phases.laser_descend()
            self.assertTrue(F.land_flag.is_set())
            self.control.hold_for_handoff.assert_called_once_with(F.land_reason[0])


class LandingSafetyTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.tele = Telemetry()
        for module in (phases, devices):
            change = patch.object(module, "time", SimpleNamespace(monotonic=lambda: self.now, sleep=self.advance))
            change.start()
            self.addCleanup(change.stop)
        change = patch.multiple(F, tele=self.tele, height=None, takeover=[None], in_air=[False],
                                voluntary_land=[False], landing_handoff=[None])
        change.start()
        self.addCleanup(change.stop)

    def advance(self, dt):
        self.now += dt

    def publish_state(self, mode="OFFBOARD", armed=True, landed=ExtendedState.LANDED_STATE_IN_AIR):
        state = State()
        state.mode, state.armed = mode, armed
        self.tele.set_state(state)
        ext = ExtendedState()
        ext.landed_state = landed
        self.tele.set_extended_state(ext)

    def test_early_liftoff_and_stale_ground_cannot_trigger_force_disarm(self):
        self.publish_state()
        self.assertFalse(phases.on_ground())
        self.assertEqual(phases.cleanup_decision(False, None, True, False, "OFFBOARD"), "auto_land")
        self.publish_state(landed=ExtendedState.LANDED_STATE_ON_GROUND)
        self.assertTrue(phases.on_ground())
        self.assertEqual(phases.cleanup_decision(False, None, True, True, "OFFBOARD"), "ground_disarm")
        self.advance(3.1)
        self.assertFalse(phases.on_ground())
        self.assertEqual(phases.cleanup_decision(False, None, True, True, "AUTO.LAND"), "leave")
        self.assertEqual(phases.cleanup_decision(False, "POSCTL", True, True, "POSCTL"), "leave")

    def test_mode_sent_without_current_mode_confirmation_is_unconfirmed(self):
        self.publish_state()
        service = Mock(return_value=SimpleNamespace(mode_sent=True))
        with patch.object(phases.threading, "Thread", side_effect=lambda target, **_: SimpleNamespace(start=target)):
            self.assertFalse(phases.confirm_auto_land(service))
            self.assertFalse(phases.confirm_auto_land(service))
        service.assert_called_once_with(custom_mode="AUTO.LAND")
        self.assertEqual(F.landing_handoff[0], "unconfirmed")

    def test_land_request_interrupts_managed_local_descent(self):
        C.derive()
        control = Mock(config=HeightConfig(agl_mode="启用", agl_max_enable="启用"))
        setpoint, land = Mock(), Event()

        def sleep():
            self.advance(.05)
            land.set()

        with patch.multiple(F, height=control, setpoint=setpoint, land_flag=land,
                            land_reason=["VIO stale"], phase_ref=["gate"], envelope_dyn=[None]), \
                patch.object(self.tele, "z_filtered", return_value=1.), \
                patch.object(C, "DESCEND_TIMEOUT", .5), \
                patch.object(rospy.Time, "now", side_effect=lambda: rospy.Time(self.now)), \
                patch.object(rospy, "Rate", return_value=SimpleNamespace(sleep=sleep)), \
                patch.object(phases, "_safety_keys", return_value=nullcontext()):
            phases.phase_descend(1., 0., 0., 0.)

        setpoint.set_zhold_mode.assert_called_once()
        control.hold_for_handoff.assert_called_once_with("VIO stale")

    def test_l_interrupts_passive_local_descent_even_with_preexisting_fault(self):
        C.derive()
        for pending in (False, True):
            keys, sp, flag = Mock(), Mock(), Event()
            keys.poll.side_effect = [(None, {"j"}, False, 1), (None, {"j", "l"}, False, 2)]
            if pending:
                flag.set()
            with patch.multiple(F, setpoint=sp, land_flag=flag, direct_land=Event(), abort_flag=Event(),
                                land_reason=["battery" if pending else None], phase_ref=["gate"], envelope_dyn=[None]), \
                    patch.object(self.tele, "z_filtered", return_value=1.), \
                    patch.object(rospy, "Rate") as rate, \
                    patch.object(phases, "_safety_keys", return_value=nullcontext(keys)):
                phases.phase_descend(1., 0., 0., 0.)
                self.assertTrue(F.direct_land.is_set())
                self.assertEqual(F.land_reason[0], "battery" if pending else "descend L 键")
                rate.return_value.sleep.assert_called_once()
                sp.set_zhold_mode.assert_called_once()
                sp.set_velocity_mode.assert_called_once_with(0., 0., 0., 0.)

    def test_emergency_key_remains_available_during_mode_confirmation(self):
        self.publish_state()
        C.derive()
        keys = Mock()
        keys.poll.side_effect = [(None, set(), False, None), (None, {"x"}, False, None)]
        service = Mock(return_value=SimpleNamespace(mode_sent=True))
        with patch.multiple(F, abort_flag=Event(), abort_reason=[None]), \
                patch.object(phases, "_safety_keys", return_value=nullcontext(keys)), \
                patch.object(phases.threading, "Thread", side_effect=lambda target, **_: SimpleNamespace(start=target)):
            self.assertFalse(phases.phase_auto_land(service))
            self.assertEqual(F.abort_reason[0], "auto_land X 键")
        self.assertLess(self.now - 10., .3)
        service.assert_called_once_with(custom_mode="AUTO.LAND")

    def test_landing_mode_confirmation_alone_does_not_complete_flight(self):
        self.publish_state()
        C.derive()
        def set_mode(custom_mode):
            self.advance(.1)
            self.publish_state(mode=custom_mode)
            return SimpleNamespace(mode_sent=True)
        with patch.object(phases.threading, "Thread", side_effect=lambda target, **_: SimpleNamespace(start=target)):
            self.assertFalse(phases.phase_auto_land(set_mode))
        self.assertEqual(F.landing_handoff[0], "confirmed")


class WebProfileTest(unittest.TestCase):
    def test_preview_validates_explicit_takeoff_speed_and_total(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = str(ROOT / "stage14_mission.py")
            args = SimpleNamespace(sites_dir=tmp, script=script, scripts={"gate": script}, task="gate")
            knobs = {"mode": "影子", "d_back": 4.0, "agl_takeoff": "激光辅助",
                     "agl_takeoff_vz_max": 1.0, "takeoff_max_s": 25.0}
            result = launcher.dry_run(args, knobs, [])
            self.assertTrue(result["ok"], result["errors"])
            self.assertEqual(result["derived"]["speeds"]["TAKEOFF_VZ_MAX"], 1.0)
            self.assertEqual(result["derived"]["height_protection"]["agl_vz_max"], 0.45)
            self.assertEqual(result["derived"]["timeouts"]["TAKEOFF_TOTAL_TIMEOUT"], 25.0)
            self.assertNotIn("TAKEOFF_CLIMB_TIMEOUT", result["derived"]["timeouts"])
            self.assertIn("0.60 m/s", " ".join(result["warnings"]))

            # 超出建议速度上限或紧张的起飞总时限仅给软警告，不拦截预览/生成脚本
            for soft in (dict(knobs, agl_takeoff_vz_max=1.5), dict(knobs, takeoff_max_s=3.0)):
                with self.subTest(soft_knobs=soft):
                    res = launcher.dry_run(args, soft, [])
                    self.assertTrue(res["ok"], res["errors"])
                    self.assertTrue(res["warnings"], res)
            for bad in (dict(knobs, agl_takeoff_vz_max=0.0), dict(knobs, agl_takeoff_vz_max=3.5)):
                with self.subTest(bad_knobs=bad):
                    self.assertFalse(launcher.dry_run(args, bad, [])["ok"])

    def test_preview_returns_effective_wait_and_climb_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = str(ROOT / "stage14_mission.py")
            args = SimpleNamespace(sites_dir=tmp, script=script, scripts={"gate": script}, task="gate")
            base = {"mode": "影子", "d_back": 4.0, "agl_takeoff": "激光辅助", "agl_takeoff_max_m": 3.5}
            cases = (
                (base, [], 10, 11),
                (dict(base, takeoff_h=1.5), [], 10, 11),
                (dict(base, agl_takeoff_vz_max=.10), [], 10, 18),
                (dict(base, agl_vz_max=.10), [], 10, 18),
                (dict(base, takeoff_h=3.0), [], 10, 18),
                (base, ["TAKEOFF_HEIGHT=3.0"], 10, 18),
                (dict(base, takeoff_h=1.5), ["TAKEOFF_TIMEOUT=10.5", "TAKEOFF_CLIMB_PAD_S=4"], 10.5, 12),
            )
            for knobs, sets, wait_s, climb_s in cases:
                with self.subTest(knobs=knobs, sets=sets):
                    preview = launcher.dry_run(args, knobs, sets)
                    self.assertTrue(preview["ok"], preview["errors"])
                    effective = preview["derived"]["timeouts"]
                    self.assertEqual(effective["TAKEOFF_TIMEOUT"], wait_s)
                    self.assertEqual(effective["TAKEOFF_CLIMB_TIMEOUT"], climb_s)
                    self.assertFalse(any("起飞时限" in w for w in preview["warnings"]))

            legacy = launcher.dry_run(args, dict(base, takeoff_h=3.0, agl_takeoff="局部 Z"), [])
            self.assertTrue(legacy["ok"], legacy["errors"])
            self.assertEqual(legacy["derived"]["timeouts"]["TAKEOFF_TIMEOUT"], 11)
            self.assertNotIn("TAKEOFF_CLIMB_TIMEOUT", legacy["derived"]["timeouts"])

    def test_preview_reports_invalid_climb_settings_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = str(ROOT / "stage14_mission.py")
            args = SimpleNamespace(sites_dir=tmp, script=script, scripts={"gate": script}, task="gate")
            for key, value in (("TAKEOFF_CLIMB_MPS", "0"), ("TAKEOFF_CLIMB_MPS", "-0.2"),
                               ("TAKEOFF_CLIMB_MPS", "nan"), ("TAKEOFF_CLIMB_MPS", "1e-309"),
                               ("TAKEOFF_CLIMB_PAD_S", "-1"), ("TAKEOFF_CLIMB_PAD_S", "inf")):
                with self.subTest(key=key, value=value):
                    preview = launcher.dry_run(args, {}, [f"{key}={value}"])
                    self.assertFalse(preview["ok"], preview)
                    self.assertEqual(preview["exit_code"], 1)
                    self.assertIn(key, " ".join(preview["errors"]))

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
            self.assertTrue(preview_slow["ok"], preview_slow)
            self.assertEqual(preview_slow["derived"]["timeouts"]["TAKEOFF_CLIMB_TIMEOUT"], 13)
            self.assertFalse(any("起飞时限" in w for w in preview_slow["warnings"]))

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

    def test_preview_reports_both_external_range_conflicts_without_rewriting(self):
        script = str(ROOT / "stage14_mission.py")
        with tempfile.TemporaryDirectory() as tmp:
            tf, gc = Path(tmp) / "sensor custom.json", Path(tmp) / "floor custom.yaml"
            data = json.loads((ROOT / "config/tfmini_plus.json").read_text())
            data["min_distance_cm"] = 1
            tf.write_text(json.dumps(data))
            gc.write_text("enabled: true\ncontrol_limits_m: [0.005, 12]\nreliable_slant_min_m: 0.005\n")
            args = SimpleNamespace(task="gate", script=script, scripts={"gate": script}, fake=True,
                                   tfmini_config=str(tf), ground_clearance_config=str(gc))
            knobs = {"mode": "停靠", "agl_takeoff": "激光辅助"}
            r = launcher.preview_config(args, knobs, [])
            self.assertFalse(r["ok"])
            for part in (str(tf), str(gc), "min_distance_cm=1", "0.005", "0.05"):
                self.assertIn(part, " ".join(r["errors"]))
            self.assertEqual(json.loads(tf.read_text()), data)
            self.assertTrue(launcher.preview_config(args, {"mode": "停靠"}, [])["ok"])
            data["min_distance_cm"] = 5
            tf.write_text(json.dumps(data))
            gc.write_text((ROOT / "config/ground_clearance.yaml").read_text())
            r = launcher.preview_config(args, knobs, [])
            self.assertTrue(r["ok"], r.get("errors"))
            self.assertEqual(r["height_sources"]["tfmini_config"], str(tf))
            self.assertEqual(r["height_sources"]["clearance_config"], str(gc))

    def test_web_detects_unusable_static_windows_and_keeps_ros_priority(self):
        script = str(ROOT / "stage14_mission.py")
        knobs = {"mode": "停靠", "agl_takeoff": "激光辅助"}
        with tempfile.TemporaryDirectory() as tmp:
            tf, gc = Path(tmp) / "sensor.json", Path(tmp) / "custom.yaml"
            data = json.loads((ROOT / "config/tfmini_plus.json").read_text())
            data["min_distance_cm"] = 25
            tf.write_text(json.dumps(data))
            args = SimpleNamespace(task="gate", script=script, scripts={"gate": script}, fake=True,
                                   tfmini_config=str(tf), ground_clearance_config=str(gc))
            base = "enabled: true\ncontrol_limits_m: [0.05, 12]\n"
            for limits, expected in (("", "ground_slant_limits_m"), ("[0.005, 0.20]", "独立近距参考"),
                                     ("[0.05, 0.20]", "无交集")):
                gc.write_text(base + ("ground_slant_limits_m: " + limits if limits else ""))
                r = launcher.preview_config(args, knobs, [])
                self.assertFalse(r["ok"])
                self.assertIn(expected, " ".join(r["errors"]))
            args.fake = False
            gc.write_text(base + "reliable_slant_min_m: 0.005\n")
            run = subprocess.run

            def ros(command, **kw):
                if command[:2] == ["rosparam", "get"]:
                    return SimpleNamespace(returncode=0, stdout=base + "ground_slant_limits_m: [0.25, 0.30]")
                return run(command, **kw)

            with patch.object(launcher.shutil, "which", return_value="rosparam"), \
                    patch.object(launcher.subprocess, "run", side_effect=ros):
                r = launcher.preview_config(args, knobs, [])
            self.assertTrue(r["ok"], r.get("errors"))
            self.assertEqual(r["clearance_source"], "ros")
            for part in (str(gc), "0.005", "0.05"):
                self.assertIn(part, " ".join(r["warnings"]))

    def test_web_takeoff_checks_installed_range_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = str(ROOT / "stage14_mission.py")
            args = SimpleNamespace(sites_dir=tmp, task="gate", script=script, scripts={"gate": script},
                                   launcher=str(Path(tmp) / "fly.sh"), fake=True)
            knobs = {"mode": "影子", "d_back": 4.0, "agl_takeoff": "激光辅助",
                     "takeoff_h": 13, "agl_takeoff_max_m": 15}
            body = {"name": "over_range", "knobs": knobs, "launcher": True}
            preview = launcher.preview_config(args, knobs, [])
            self.assertFalse(preview["ok"])
            self.assertIn("装机净空上限 12 m", preview["errors"][0])
            self.assertEqual(launcher.save_site(args, body)[0], 422)
            self.assertFalse((Path(tmp) / "over_range.conf").exists())
            self.assertEqual(launcher.temp_launcher(args, body)[0], 422)
            path = Path(tmp) / "over_range.conf"
            path.write_text(launcher.fp.format_conf(knobs), encoding="utf-8")
            self.assertEqual(launcher.regen_launcher(args, body)[0], 422)
            self.assertFalse(Path(args.launcher).exists())

    def test_web_local_takeoff_checks_manual_laser_handoff_before_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = str(ROOT / "stage14_mission.py")
            gc = Path(tmp) / "airframe.yaml"
            args = SimpleNamespace(sites_dir=tmp, task="gate", script=script, scripts={"gate": script},
                                   launcher=str(Path(tmp) / "fly.sh"), fake=True, ground_clearance_config=str(gc))
            knobs = dict(mode="停靠", target="红点", agl_manual="激光定高", takeoff_h=1.5)
            body = {"name": "manual_range", "knobs": knobs, "launcher": True}
            gc.write_text("enabled: true\ncontrol_limits_m: [0.05, 1.55]\nground_slant_limits_m: [0.05, 0.20]\n")
            result = launcher.preview_config(args, knobs, [])
            self.assertFalse(result["ok"])
            self.assertIn("手动激光", result["errors"][0])
            self.assertEqual(launcher.save_site(args, body)[0], 422)
            self.assertFalse(Path(args.launcher).exists())
            self.assertFalse((Path(tmp) / "manual_range.conf").exists())
            # 使用最终生效高度，局部 Z 起飞不套用激光起飞限速和上限。
            ok = launcher.dry_run(args, dict(knobs, agl_takeoff_max_m=1.), ["TAKEOFF_HEIGHT=1.0"])
            self.assertTrue(ok["ok"], ok.get("errors"))
            self.assertNotIn("TAKEOFF_VZ_MAX", ok["derived"]["speeds"])
            later = dict(knobs, agl_manual="局部 Z", agl_dock="激光定高")
            self.assertTrue(launcher.dry_run(args, later, [])["ok"])
            self.assertTrue(launcher.dry_run(args, knobs, ["GATE_MANUAL_START=False"])["ok"])
            gc.write_text("enabled: true\ncontrol_limits_m: [0.05, 1.8]\nground_slant_limits_m: [0.05, 0.20]\n")
            borderline = launcher.dry_run(args, knobs, [])
            self.assertTrue(borderline["ok"], borderline.get("errors"))
            self.assertIn("手动激光", " ".join(borderline["warnings"]))

    def test_web_uses_ros_range_and_effective_takeoff_height(self):
        script = str(ROOT / "stage14_mission.py")
        args = SimpleNamespace(task="gate", script=script, scripts={"gate": script})
        knobs = {"mode": "影子", "d_back": 4.0, "agl_takeoff": "激光辅助"}
        run = subprocess.run

        def run_with_ros_params(command, **kwargs):
            if command[:2] == ["rosparam", "get"]:
                self.assertEqual(command[2], "/flight_ctrl/ground_clearance")
                return SimpleNamespace(returncode=0, stdout="enabled: true\ncontrol_limits_m: [0.08, 2.0]\n"
                                       "ground_slant_limits_m: [0.05, 0.20]\n")
            return run(command, **kwargs)

        with patch.object(launcher.shutil, "which", return_value="rosparam"), \
                patch.object(launcher.subprocess, "run", side_effect=run_with_ros_params):
            self.assertTrue(launcher.dry_run(args, knobs, ["TAKEOFF_HEIGHT=1.79"])["ok"])
            preview = launcher.dry_run(args, knobs, ["TAKEOFF_HEIGHT=1.85"])
            self.assertFalse(preview["ok"])
            self.assertIn("装机净空上限 2 m（/flight_ctrl/ground_clearance）", preview["errors"][0])


class TakeoffClimbBudgetTest(unittest.TestCase):
    """离地后爬升段的预算按可达爬升率推导，等待离地段仍用固定 TAKEOFF_TIMEOUT。

    2026-12-03 实测（flight_0019，tk=1.5 m，10 cm 装配）：5.6 s 推力爬升 + 离地，
    之后 0.26 m/s 爬 1.35 m，11.2 s 到位；推重比更差的装机离地后只有约 0.20 m/s。
    """

    def test_budget_covers_conservative_climb(self):
        for height in (1.0, 1.5, 2.0):
            with self.subTest(height=height):
                self.assertGreaterEqual(C.takeoff_climb_budget_for(height),
                                        height / C.TAKEOFF_CLIMB_MPS)

    def test_budget_never_shorter_than_liftoff_budget(self):
        for height in (0.0, 0.5, 1.0):
            with self.subTest(height=height):
                self.assertGreaterEqual(C.takeoff_climb_budget_for(height), C.TAKEOFF_TIMEOUT)

    def test_budget_grows_with_height(self):
        values = [C.takeoff_climb_budget_for(h) for h in (0.5, 1.5, 2.5)]
        self.assertEqual(values, sorted(values))

    def test_policy_falls_back_to_single_budget(self):
        # 只给 takeoff_timeout 时，爬升段仍用同一个值（老调用方行为不变）
        policy = HeightPolicy(HeightConfig(agl_mode="启用"), 1.5, 0.2, 0.5, 10.0)
        self.assertIsNone(policy.takeoff_climb_timeout)


class RealFlightAlignmentTest(unittest.TestCase):
    def test_height_fault_format_report_contains_required_diagnostic_sections(self):
        err = HeightFault(
            "estimate_invalid",
            diagnostics={
                "phase": "takeoff",
                "source": "激光 + PX4",
                "clearance_m": 0.42,
                "slant_m": 0.30,
                "local_z_m": 0.25,
                "vz_mps": 0.01,
                "clearance_valid": True,
                "clearance_reason": "ok",
                "estimate_valid": False,
                "estimate_issues": ["位置超时 (0.85s > 0.50s)"],
            },
        )
        text = err.format_report(action="已保持原位安全处理", log_dir="/tmp/fake_log")
        for token in (
            "错误编号",
            "estimate_invalid",
            "发生阶段",
            "takeoff",
            "异常摘要",
            "数据来源",
            "激光 + PX4",
            "观测记录",
            "数据有效性",
            "可能原因",
            "尚未确认",
            "当前处理",
            "已保持原位安全处理",
            "详细日志",
            "/tmp/fake_log/height_control.jsonl",
        ):
            self.assertIn(token, text)

    def test_telemetry_diagnose_estimate_reports_exact_stale_items(self):
        tele = Telemetry()
        issues = tele.diagnose_estimate(rospy.Time(10.0), max_vins_age=0.5)
        self.assertTrue(any("局部位姿接收时间" in item for item in issues))
        self.assertTrue(any("局部速度接收时间" in item for item in issues))
        self.assertTrue(any("estimator_status" in item for item in issues))
        self.assertTrue(any("VINS" in item for item in issues))

    def test_laser_landing_auto_derives_descend_timeout_for_slow_agl_vz(self):
        script = str(ROOT / "stage14_mission.py")
        args = SimpleNamespace(task="gate", script=script, scripts={"gate": script}, fake=True)
        knobs = {
            "mode": "停靠",
            "target": "红点",
            "d_back": 4.0,
            "z_low": 0.8,
            "z_high": 2.4,
            "takeoff_h": 1.5,
            "agl_takeoff": "激光辅助",
            "agl_landing": "激光辅助",
            "agl_vz_max": 0.05,
        }
        preview = launcher.dry_run(args, knobs, [])
        self.assertTrue(preview["ok"], preview.get("errors"))
        self.assertGreaterEqual(preview["params"]["DESCEND_TIMEOUT"], 50.0)

    def test_web_preview_aligns_with_airborne_installed_limits_and_ros_yaml_diff(self):
        script = str(ROOT / "stage14_mission.py")
        args = SimpleNamespace(task="gate", script=script, scripts={"gate": script}, fake=False)
        base_knobs = {
            "mode": "影子",
            "d_back": 4.0,
            "z_low": 0.8,
            "z_high": 2.5,
            "takeoff_h": 1.5,
            "agl_mode": "启用",
            "agl_min_enable": "启用",
            "agl_max_enable": "启用",
            "agl_takeoff": "激光辅助",
            "agl_landing": "激光辅助",
        }
        run = subprocess.run
        ros_yaml = (
            "enabled: true\n"
            "control_limits_m: [0.14, 3.0]\n"
            "ground_slant_limits_m: [0.10, 0.25]\n"
            "reliable_slant_min_m: 0.10\n"
        )

        def run_with_ros_params(command, **kwargs):
            if command[:2] == ["rosparam", "get"]:
                return SimpleNamespace(returncode=0, stdout=ros_yaml)
            return run(command, **kwargs)

        with patch.object(launcher.shutil, "which", return_value="rosparam"), \
                patch.object(launcher.subprocess, "run", side_effect=run_with_ros_params):
            # 1) ROS vs YAML diff triggers warning while passing
            ok_pv = launcher.dry_run(args, base_knobs, [])
            self.assertTrue(ok_pv["ok"], ok_pv.get("errors"))
            self.assertEqual(ok_pv.get("clearance_source"), "ros")
            self.assertTrue(ok_pv.get("clearance_diff"))
            self.assertTrue(any("不一致" in w for w in ok_pv.get("warnings", [])))

            # 2) handoff height below lo + 0.15 rejected in web preview
            bad_handoff = launcher.dry_run(args, dict(base_knobs, agl_land_handoff_m=0.20), [])
            self.assertFalse(bad_handoff["ok"])
            self.assertTrue(any("降落交接净空" in e for e in bad_handoff["errors"]))

            # 3) agl_min_m + margin below control_limits lo rejected in web preview
            bad_min = launcher.dry_run(args, dict(base_knobs, agl_min_m=0.25, agl_margin_m=0.15), [])
            self.assertFalse(bad_min["ok"])
            self.assertTrue(any("飞行净空下限" in e for e in bad_min["errors"]))

            # 4) ground_slant_limits: hard error when even gs_lo fails; warning when only gs_hi fails
            hard_gs = launcher.dry_run(
                args, dict(base_knobs, takeoff_h=2.25, agl_takeoff_max_m=2.50, agl_margin_m=0.15), []
            )
            self.assertFalse(hard_gs["ok"])
            self.assertTrue(any("静置净空" in e for e in hard_gs["errors"]), hard_gs["errors"])

            warn_gs = launcher.dry_run(
                args, dict(base_knobs, takeoff_h=2.15, agl_takeoff_max_m=2.50, agl_margin_m=0.15), []
            )
            self.assertTrue(warn_gs["ok"], warn_gs.get("errors"))
            self.assertTrue(any("静置净空" in w for w in warn_gs.get("warnings", [])))

    def test_preflight_dock_mode_ignores_leftover_dash_v_for_mpc_xy_vel_max(self):
        from vb09.flight import preflight as pf
        from sensor_msgs.msg import BatteryState

        orig_mode, orig_dash_v, orig_repo_v = C.MISSION_MODE, C.DASH_V, C.GATE_REPO_V
        orig_static, orig_height, orig_report = C.STATIC_CHECK_S, F.height, F.site_report
        orig_tele, orig_gate = F.tele, F.gate_in
        try:
            C.MISSION_MODE = "dock"
            C.DASH_V = 3.5          # 隐藏遗留 dash_v，dock 不应被它误拒
            C.GATE_REPO_V = 0.6
            C.STATIC_CHECK_S = 0.6
            F.height = None
            F.site_report = None
            tele = Telemetry()
            now = rospy.Time.now()
            st = State()
            st.connected = True
            st.armed = False
            st.mode = "POSCTL"
            tele.set_state(st)
            pose = PoseStamped()
            pose.header.stamp = now
            pose.pose.orientation.w = 1.0
            tele.set_pose(pose)
            vel = TwistStamped()
            vel.header.stamp = now
            tele.set_velocity(vel)
            ext = ExtendedState()
            ext.landed_state = 1
            tele.set_extended_state(ext)
            tele.set_vins_odom(SimpleNamespace(header=SimpleNamespace(stamp=now)))
            batt = BatteryState()
            batt.voltage = 16.0
            tele.set_battery(batt)
            F.tele = tele
            F.gate_in = SimpleNamespace(
                latest=lambda: ({"t": now.to_sec(), "pose": "ok", "n": [-1.0, 0.0, 0.0]}, 0.05),
                cam_mode=lambda: "gate_gcs",
                n_msgs=1,
            )

            params = {"COM_OBL_ACT": 2, "MPC_TILTMAX_AIR": 25.0, "MPC_XY_VEL_MAX": 3.5}

            def fake_param_get(param_id=""):
                val = SimpleNamespace(integer=0, real=0.0)
                if param_id not in params:
                    return SimpleNamespace(success=False, value=val)
                v = params[param_id]
                if isinstance(v, float):
                    val.real = v
                else:
                    val.integer = v
                return SimpleNamespace(success=True, value=val)

            with patch.object(pf.rospy, "sleep", side_effect=lambda _: None), \
                    patch.object(pf, "preflight_plan", return_value=True):
                ticks = iter([now + rospy.Duration(i * 0.05) for i in range(40)])
                with patch.object(pf.rospy.Time, "now", side_effect=lambda: next(ticks, now + rospy.Duration(2.0))):
                    ok = pf.preflight(fake_param_get, lambda custom_mode="": SimpleNamespace(mode_sent=True))
            self.assertTrue(ok)
        finally:
            C.MISSION_MODE, C.DASH_V, C.GATE_REPO_V = orig_mode, orig_dash_v, orig_repo_v
            C.STATIC_CHECK_S, F.height, F.site_report = orig_static, orig_height, orig_report
            F.tele, F.gate_in = orig_tele, orig_gate

    def test_agl_takeoff_max_auto_derives_and_liftoff_timeout_scales(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = str(ROOT / "stage14_mission.py")
            args = SimpleNamespace(sites_dir=tmp, script=script, scripts={"gate": script}, task="gate", fake=True)
            knobs = {"mode": "影子", "d_back": 4.0, "agl_takeoff": "激光辅助", "takeoff_h": 3.0}
            preview = launcher.dry_run(args, knobs, [])
            self.assertTrue(preview["ok"], preview)
            self.assertEqual(preview["derived"]["height_protection"]["agl_takeoff_max_m"], 3.75)

        p_long = HeightPolicy(HeightConfig(agl_takeoff="激光辅助", takeoff_max_s=30.0), 1.5, 0.2, 0.5, 10.0)
        self.assertEqual(p_long.liftoff_timeout_s, 15.0)
        p_long.initialize(estimate(z=0), 0.12)
        self.assertEqual(p_long.update(0.0, "takeoff", "", observation(0.0, 0.12, 0.12), estimate(z=0)).state,
                         "laser_takeoff")
        self.assertEqual(p_long.update(12.0, "takeoff", "", observation(12.0, 0.12, 0.12), estimate(z=0)).reason,
                         "waiting_for_liftoff")
        self.assertEqual(p_long.update(15.0, "takeoff", "", observation(15.0, 0.12, 0.12), estimate(z=0)).reason,
                         "takeoff_no_liftoff")

        p_slow = HeightPolicy(HeightConfig(agl_takeoff="激光辅助", agl_takeoff_vz_max=0.05), 1.5, 0.2, 0.5, 10.0)
        self.assertEqual(p_slow.liftoff_timeout_s, 12.0)

    def test_flexible_web_knobs_static_preflight_dock_and_reddot_close_range(self):
        from vb09.perception.reddot.judge import RedDotJudge

        with tempfile.TemporaryDirectory() as tmp:
            script = str(ROOT / "stage14_mission.py")
            args = SimpleNamespace(sites_dir=tmp, script=script, scripts={"gate": script}, task="gate", fake=True)
            knobs = {
                "target": "红点", "mode": "停靠", "xy_radius": 25.0,
                "dock_dist": 12.0, "dock_hold": 1.5, "repo_v": 1.5,
                "static_tilt_max": 8.0, "static_xy_std": 3.0, "static_z_std": 5.0,
            }
            preview = launcher.dry_run(args, knobs, [])
            self.assertTrue(preview["ok"], preview)
            params = preview["params"]
            self.assertEqual(params["STATIC_TILT_MAX_DEG"], 8.0)
            self.assertAlmostEqual(params["STATIC_XY_STD_MAX"], 0.03)
            self.assertAlmostEqual(params["STATIC_Z_STD_MAX"], 0.05)
            self.assertEqual(params["GATE_REPO_V"], 1.5)
            self.assertGreaterEqual(params["GATE_PRE_VEL_LIM"], 2.25)
            warn_text = " ".join(preview["warnings"])
            self.assertIn("dock_dist", warn_text)
            self.assertIn("dock_hold", warn_text)
            self.assertIn("repo_v", warn_text)
            self.assertIn("static_tilt_max", warn_text)

        judge = RedDotJudge(C)
        for dist, expect_ok in ((0.8, True), (1.0, True), (0.4, False)):
            st = {
                "target": [dist, 0.0, 1.5], "dist": dist, "pose": "ok", "sim": False,
                "src": "dot_stereo", "t": 100.0, "age_ms": 20.0,
                "sd_cm": [2.0, 2.0, 3.0], "sel": {"state": "bound", "trk_id": 1},
            }
            sample, reason = judge.judge(st, 100.05, (0.0, 0.0, 1.5))
            self.assertEqual(sample is not None, expect_ok, (dist, reason))
            if not expect_ok:
                self.assertEqual(reason, "dist")


if __name__ == "__main__":
    unittest.main()
