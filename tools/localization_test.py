"""公共定位接口离线回归。仅使用 sim/stubs 和内存样本，不访问飞控。"""
from copy import deepcopy
import csv
import json
import logging
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim/stubs"), str(ROOT)]

import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import EstimatorStatus
from nav_msgs.msg import Odometry
from vb09.flight import config as C, log, micovio, preflight, runner, safety
from vb09.flight.ctx import F, FlightContext
from vb09.flight.devices import SetpointState, Telemetry
from vb09.flight.localization import check_startup, provider_for


class LocalizationTest(unittest.TestCase):
    def setUp(self):
        C.derive()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.now = rospy.Time(100.)
        self.wall = 10.
        self.tele = Telemetry()
        for mock in (patch.object(Path, "home", return_value=self.home),
                     patch.object(rospy.Time, "now", side_effect=lambda: rospy.Time(self.now.s)),
                     patch("time.monotonic", side_effect=lambda: self.wall),
                     patch("vb09.flight.safety.time.sleep"),
                     patch.multiple(C, VISION_LOST_LAND_S=.6, VISION_LOST_ENABLE=True),
                     patch.dict(vars(F), vars(FlightContext()))):
            mock.start()
            self.addCleanup(mock.stop)
        F.tele = self.tele
        F.setpoint = SetpointState()
        F.site_report = {"localization": "micovio", "patrol_reset_count": 0}
        self.tele.localization = self.provider = provider_for(F.site_report)
        self.stream = Mock(lp=1, fault="", reason="等待视觉流")
        with patch.object(micovio, "subscribe", return_value=self.stream):
            self.provider.subscribe(self.tele)
        self.px4()

    def px4(self, *, x=0., armed=False, skip=""):
        pose, vel, ekf = PoseStamped(), TwistStamped(), EstimatorStatus()
        pose.header.stamp = vel.header.stamp = rospy.Time.now()
        ekf.header = NS(stamp=rospy.Time.now())
        pose.pose.position.x = x
        pose.pose.orientation.w = 1.
        pose.pose.position.z = 1.5
        vel.twist.linear.x = .1
        ekf.attitude_status_flag = ekf.velocity_horiz_status_flag = True
        ekf.velocity_vert_status_flag = ekf.pos_vert_abs_status_flag = ekf.pos_horiz_rel_status_flag = True
        ekf.const_pos_mode_status_flag = False
        if skip != "pose":
            self.tele.set_pose(pose)
        if skip != "velocity":
            self.tele.set_velocity(vel)
        if skip != "ekf":
            self.tele.set_estimator_status(ekf)
        self.tele.set_state(NS(header=NS(stamp=rospy.Time.now()), mode="OFFBOARD" if armed else "MANUAL",
                               connected=True, armed=armed))
        self.tele.set_extended_state(NS(header=NS(stamp=rospy.Time.now()), landed_state=2 if armed else 1))
        self.tele.set_battery(NS(voltage=16.))

    def check_source(self, lp=1):
        self.stream.lp = lp
        with patch.object(micovio, "check_source") as check:
            self.provider.check_source()
            check.assert_called_once_with(self.stream)

    def visual(self, stamp=100., frame="micovio_local", epoch=0):
        odom = Odometry()
        odom.header.stamp = rospy.Time(stamp)
        odom.header.frame_id, odom.child_frame_id = frame, "base_link"
        odom.pose.pose.position.x = 12.
        odom.pose.pose.position.z = 25.
        odom.pose.pose.orientation.w = 1.
        odom.twist.twist.linear.x = 3.
        self.tele.set_visual_odom(odom, epoch=epoch)

    def advance(self, dt=.05):
        self.wall += dt
        self.now.s += dt

    def monitor(self):
        with patch.object(rospy, "is_shutdown", side_effect=[False, True]), patch.object(rospy, "Rate"):
            safety.safety_monitor()

    def test_lp0_preflight_then_arm_and_continued_flight_without_raw(self):
        self.stream.lp = 0
        values = dict(COM_OBL_ACT=0, MPC_TILTMAX_AIR=15., MPC_XY_VEL_MAX=10.)
        def step(dt):
            self.advance(dt)
            self.px4(x=.001 * (self.now.s - 100.))
        with patch.object(micovio, "check_source") as check, patch.object(rospy, "sleep", side_effect=step), \
                patch.object(preflight, "_gate_input", return_value=True), \
                patch.object(preflight, "read_px4_params", return_value=values):
            self.assertTrue(preflight.preflight(Mock(), Mock()))
            self.tele.state.mode = "OFFBOARD"
            runner._verify_arm()
            for phase in ("arm", "takeoff", "gate", "descend"):
                F.phase_ref[0] = phase
                for _ in range(40):
                    self.advance()
                    self.px4(x=.001 * (self.now.s - 100.), armed=True)
                    self.monitor()
                    self.assertIsNotNone(self.tele.navigation_estimate(self.now))
                    self.assertFalse(F.land_flag.is_set() or F.abort_flag.is_set())
            check.assert_called_once_with(self.stream)
        self.visual(stamp=self.now.s)  # 即使误投递也不能用于起飞、复核、心跳或原始日志。
        payload = log.build_telemetry()
        status = payload["localization"]
        self.assertEqual(status["mav_odom_lp"], 0)
        self.assertTrue(status["preflight_checked"] and status["valid"] and status["px4_valid"])
        self.assertFalse(status["visual_valid"])
        for key in ("epoch", "age_s", "stamp_age_s"):
            self.assertIsNone(status[key])
        self.assertEqual(self.tele.snap_visual(), (None, None))
        self.assertIsNone(self.tele.height_estimate(self.now).visual)
        self.assertIsNone(self.tele.takeoff_sample(self.now.s)[1])
        self.assertIsNone(payload["safety"]["vision_lost"])
        self.assertNotIn("odom_age", payload["safety"])

    def test_lp0_needs_successful_preflight_and_live_single_source(self):
        self.stream.lp = 0
        self.assertIsNone(self.tele.navigation_estimate(self.now))
        with self.assertRaises(ValueError):
            self.check_source(lp=None)
        self.check_source(lp=0)
        self.stream.fault = "出现竞争源"
        self.tele.state.mode = "OFFBOARD"
        with self.assertRaisesRegex(RuntimeError, "竞争源"):
            runner._verify_arm()

    def test_lp0_frozen_ros_clock_and_duplicate_messages_cannot_refresh(self):
        self.check_source(lp=0)
        self.tele.state.mode = "OFFBOARD"
        runner._verify_arm()
        self.wall += .1
        self.px4()
        self.wall += .07
        self.tele.state.mode = "OFFBOARD"
        with self.assertRaisesRegex(RuntimeError, "断流"):
            runner._verify_arm()
        self.advance()
        self.px4(armed=True)
        self.assertIsNone(self.tele.navigation_estimate(self.now))

    def test_lp0_repeated_invalid_message_and_transient_failure_latch(self):
        self.check_source(lp=0)
        bad = deepcopy(self.tele.estimator_status)
        bad.const_pos_mode_status_flag = True
        self.tele.set_estimator_status(bad)
        self.advance()
        self.px4(armed=True)
        F.phase_ref[0] = "arm"
        self.monitor()
        self.assertTrue(F.direct_land.is_set())
        self.assertIn("EKF", F.land_reason[0])

    def test_lp0_restamped_frozen_output(self):
        self.check_source(lp=0)
        for _ in range(22):
            self.advance()
            self.px4(armed=True)
        self.assertIn("冻结", self.tele.localization_status(self.now)["reason"])

    def test_lp0_timeout_on_each_fused_stream(self):
        for skip, why in (("pose", "位姿"), ("velocity", "速度"), ("ekf", "EKF")):
            with self.subTest(skip=skip):
                self.tele.localization = self.provider = provider_for(F.site_report)
                self.provider.stream = self.stream
                self.px4()
                self.check_source(lp=0)
                F.phase_ref[0] = "gate"
                F.land_flag.clear()
                F.direct_land.clear()
                for i in range(42):
                    self.advance()
                    self.px4(x=.001*i, armed=True, skip=skip)
                    if skip == "ekf":
                        self.tele.set_estimator_status(self.tele.estimator_status)
                    self.monitor()
                    if F.direct_land.is_set():
                        break
                self.assertTrue(F.land_flag.is_set() and F.direct_land.is_set())
                self.assertIn(why, F.land_reason[0])
                self.assertFalse(F.abort_flag.is_set())

    def test_lp0_invalid_repeated_jump_backward_or_nonfinite_sample(self):
        for kind in ("重复", "跳变", "倒退", "无效", "坐标系"):
            with self.subTest(kind=kind):
                self.tele.localization = self.provider = provider_for(F.site_report)
                self.provider.stream = self.stream
                self.px4()
                self.check_source(lp=0)
                pose = deepcopy(self.tele.pose)
                if kind == "重复":
                    pose.pose.position.z += .01
                elif kind == "倒退":
                    pose.header.stamp.s -= .01
                elif kind == "无效":
                    pose.pose.orientation.w = float("nan")
                elif kind == "坐标系":
                    pose.header.frame_id = "new"
                else:
                    pose.header.stamp.s += .01
                    pose.pose.position.x += 1.
                before = self.tele.pose
                self.tele.set_pose(pose)
                self.assertIs(self.tele.pose, before)
                self.assertIsNone(self.tele.navigation_estimate(self.now))
                self.assertIn(kind, self.tele.localization_status(self.now)["reason"])

    def test_repeated_old_ground_state_does_not_allow_console(self):
        self.wall += 3.1
        self.tele.set_state(self.tele.state)
        self.tele.set_extended_state(self.tele.extended_state)
        self.assertEqual(self.tele.fcu_status(preflight=True), (None, None))
        with patch.object(micovio, "check_source") as check:
            self.assertFalse(preflight.preflight(Mock(), Mock()))
            check.assert_not_called()

    def test_lp0_velocity_inconsistent_reset_before_arm(self):
        self.check_source(lp=0)
        self.advance(.01)
        pose = deepcopy(self.tele.pose)
        pose.header.stamp = rospy.Time.now()
        pose.pose.position.z += .19
        self.tele.set_pose(pose)
        self.tele.state.mode = "OFFBOARD"
        with self.assertRaisesRegex(RuntimeError, "重置"):
            runner._verify_arm()
        self.assertEqual(self.tele.height_reset_count, 1)
        self.assertFalse(self.tele.localization_status(self.now)["valid"])

    def test_lp1_requires_raw_despite_healthy_fusion(self):
        self.check_source(lp=1)
        self.visual()
        F.phase_ref[0] = "gate"
        for i in range(13):
            self.advance()
            self.px4(x=.001*i, armed=True)
        self.monitor()
        self.assertTrue(F.direct_land.is_set())
        status = self.tele.localization_status(self.now)
        self.assertTrue(status["px4_valid"])
        self.assertEqual(status["mav_odom_lp"], 1)
        self.assertFalse(status["visual_valid"] or status["valid"])

    def run_attitude_sequence(self, lp, samples):
        F.land_flag.clear()
        F.direct_land.clear()
        F.abort_flag.clear()
        F.phase_ref[0] = "gate"
        F.tele = self.tele = Telemetry()
        self.tele.localization = self.provider = provider_for(F.site_report)
        self.provider.stream = self.stream
        self.px4()
        self.check_source(lp=lp)
        items = iter(samples)
        def step():
            sample = next(items, None)
            if sample is None:
                return True
            self.advance()
            self.px4(armed=True, skip="pose")
            if lp:
                self.visual(stamp=self.now.s)
            x, roll, fresh = sample
            pose = deepcopy(self.tele.pose)
            if fresh:
                pose.header.stamp = rospy.Time.now()
            pose.pose.position.x = x
            q = pose.pose.orientation
            q.x, q.w = math.sin(math.radians(roll)/2), math.cos(math.radians(roll)/2)
            self.tele.set_pose(pose)
            return False
        with patch.object(rospy, "is_shutdown", side_effect=step):
            safety.safety_monitor()

    def test_position_jump_keeps_independent_tilt_protection(self):
        for lp in (0, 1):
            for first, later in ((31., 0.), (0., 31.)):
                with self.subTest(lp=lp, first=first):
                    self.run_attitude_sequence(lp, [(0., first, True)] + [(.30, later, True)] * 8)
                    self.assertTrue(F.land_flag.is_set() and F.direct_land.is_set())
                    self.assertIn("跳变", F.land_reason[0])
                    self.assertEqual(F.abort_flag.is_set(), later > 30.)
                    if later > 30.:
                        self.assertIn("tilt", F.abort_reason[0])
                    else:
                        self.assertAlmostEqual(F.telem_data["safety"]["tilt"], 0.)

    def test_frozen_pose_cannot_escalate_tilt_or_fence_to_motor_stop(self):
        for lp in (0, 1):
            with self.subTest(lp=lp), patch.multiple(C, FENCE_VIOLATION_LANDS=False, MAX_HEIGHT=1.), \
                    patch.object(F, "INITIAL_Z", 0.):
                self.run_attitude_sequence(lp, [(0., 31., True)] + [(0., 31., False)] * 8)
                self.assertTrue(F.land_flag.is_set() and F.direct_land.is_set())
                self.assertFalse(F.abort_flag.is_set())
                self.assertIsNone(F.telem_data["safety"]["tilt"])

    def test_source_choice_and_marker(self):
        self.assertEqual(provider_for(None).name, "vins")
        self.assertEqual(provider_for({"micovio": True}).name, "micovio")
        for report in ({"localization": "gps"}, {"localization": "vins", "micovio": True}):
            with self.assertRaises(ValueError):
                provider_for(report)
        check_startup("micovio")
        marker = self.home / ".uav_localization"
        marker.write_text("micovio\n")
        check_startup("micovio")
        with self.assertRaises(ValueError):
            check_startup("vins")
        marker.write_text("vins\n")
        with patch.object(runner, "single_instance_guard"), patch.object(runner.signal, "signal"), \
                patch.object(runner, "_run") as run:
            self.assertEqual(runner.main(), 1)
            run.assert_not_called()

    def test_single_subscription_and_cleanup(self):
        with patch.object(rospy, "Subscriber") as sub, patch.object(micovio, "subscribe") as subscribe:
            provider_for({}).subscribe(self.tele)
            sub.assert_called_once_with("/vins_estimator/odometry", Odometry, self.tele.set_visual_odom)
            subscribe.assert_not_called()
            self.provider.subscribe(self.tele)
            subscribe.assert_called_once_with(self.tele)
            self.assertEqual(sub.call_count, 1)
            with patch.object(runner, "single_instance_guard"), patch.object(runner.signal, "signal"), \
                    patch.object(runner, "provider_for", return_value=self.provider), \
                    patch.object(runner, "_run", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                runner.main()
            subscribe.return_value.close.assert_called_once()

    def test_px4_does_not_refresh_visual_and_visual_does_not_replace_px4(self):
        self.check_source()
        self.assertIsNone(self.tele.navigation_estimate(self.now))
        self.visual()
        est = self.tele.navigation_estimate(self.now)
        self.assertEqual(est.position, (0., 0., 1.5))
        self.assertEqual(est.velocity, (.1, 0., 0.))
        self.assertEqual(est.visual.z, 25.)
        payload = log.build_telemetry()
        self.assertEqual(payload["target"], C.TARGET_KIND)
        self.assertIsNone(payload["window_live"])
        status = payload["localization"]
        self.assertTrue(status["valid"])
        self.assertEqual(status["source"], "micovio")
        self.assertEqual(status["epoch"], 0)
        self.tele.estimator_status.const_pos_mode_status_flag = True
        self.assertIsNone(self.tele.navigation_estimate(self.now))
        self.assertFalse(self.tele.localization_status(self.now)["px4_valid"])
        for _ in range(13):
            self.advance()
            self.px4()
        status = self.tele.localization_status(self.now)
        self.assertTrue(status["px4_valid"])
        self.assertFalse(status["visual_valid"])
        self.assertIsNone(status["epoch"])
        json.dumps(status, allow_nan=False)

    def test_wrong_frame_stale_exposure_failed_preflight_and_fault(self):
        self.visual()
        self.assertIsNone(self.tele.navigation_estimate(self.now))
        self.check_source()
        for kwargs in (dict(stamp=99.), dict(frame="world"), dict(stamp=100.1)):
            self.visual(**kwargs)
            self.assertIsNone(self.tele.navigation_estimate(self.now))
            self.assertIsNone(self.tele.height_estimate(self.now).visual)
        self.visual()
        self.stream.fault = "双源冲突"
        self.assertIsNone(self.tele.navigation_estimate(self.now))
        self.assertIsNone(self.tele.height_estimate(self.now).visual)
        self.assertIsNone(self.tele.takeoff_sample(100.)[1])
        self.assertIn("双源冲突", self.tele.diagnose_estimate(self.now, .6))

    def test_no_cross_epoch_takeoff_or_laser_evidence(self):
        self.check_source()
        self.visual()
        a = self.tele.height_estimate(self.now)
        sample_a = self.tele.takeoff_sample(100.)
        self.now.s += .1
        self.visual(100.1, epoch=1)
        b = self.tele.height_estimate(self.now)
        self.assertNotEqual(a.visual.epoch, b.visual.epoch)
        self.assertNotEqual(sample_a[2], self.tele.takeoff_sample(100.1)[2])
        self.assertIsNone(self.tele.takeoff_sample(100.)[1])
        self.assertEqual(a.reset_count, b.reset_count)
        self.now.s += .26
        self.assertIsNone(self.tele.height_estimate(self.now).visual)

    def test_strict_source_check_never_runs_armed_in_air_or_outside_manual(self):
        for mode, armed, landed in (("MANUAL", True, 1), ("MANUAL", False, 2), ("OFFBOARD", False, 1)):
            self.tele.state.mode, self.tele.state.armed = mode, armed
            self.tele.extended_state.landed_state = landed
            mode_service = Mock()
            with patch.object(micovio, "check_source") as check:
                self.assertFalse(preflight.preflight(Mock(), mode_service))
                check.assert_not_called()
                mode_service.assert_not_called()

    def test_failed_preflight_and_disabled_protection(self):
        with patch.object(micovio, "check_source", side_effect=ValueError("双源冲突")) as check:
            self.assertFalse(preflight.preflight(Mock(), Mock()))
            check.assert_called_once_with(self.stream)
            self.assertFalse(self.provider.checked)
        for values in (dict(VISION_LOST_ENABLE=False), dict(VISION_LOST_LAND_S=.61)):
            with patch.multiple(C, **values), patch.object(micovio, "check_source") as check:
                with self.assertRaises(ValueError):
                    self.provider.check_source()
                check.assert_not_called()

    def test_arm_retry_rechecks_status_epoch_and_marker(self):
        self.check_source()
        self.visual()
        self.tele.state.mode = "OFFBOARD"
        runner._verify_arm()
        F.land_flag.set()
        with self.assertRaises(RuntimeError):
            runner._verify_arm()
        F.land_flag.clear()
        self.tele.height_reset_count += 1
        with self.assertRaisesRegex(RuntimeError, "重置"):
            runner._verify_arm()
        self.tele.height_reset_count = 0
        self.stream.fault = "源失效"
        with self.assertRaisesRegex(RuntimeError, "源失效"):
            runner._verify_arm()
        (self.home / ".uav_localization").write_text("vins\n")
        with self.assertRaises(ValueError):
            runner._verify_arm()

    def test_strict_guard_including_non_patrol_and_takeover(self):
        self.check_source()
        self.visual()
        self.tele.state.armed = True
        self.tele.state.mode = "OFFBOARD"
        self.stream.fault = "融合被拒绝"
        for phase in ("arm", "takeoff", "gate", "descend"):
            F.phase_ref[0] = phase
            F.land_flag.clear()
            F.direct_land.clear()
            with patch.object(rospy, "is_shutdown", side_effect=[False, True]), patch.object(rospy, "Rate"):
                safety.safety_monitor()
            self.assertTrue(F.land_flag.is_set() and F.direct_land.is_set())
            self.assertIn("融合被拒绝", F.land_reason[0])
            self.assertFalse(F.abort_flag.is_set())
        self.tele.state.mode = "POSCTL"
        with patch.object(rospy, "is_shutdown", side_effect=[False, True]), patch.object(rospy, "Rate"):
            safety.safety_monitor()
        self.assertEqual(F.takeover[0], "POSCTL")
        self.assertFalse(F.abort_flag.is_set())

    def test_visual_log_names_and_deduplication(self):
        for source in ("vins", "micovio"):
            self.tele.localization = provider_for({"localization": source})
            self.visual(frame=self.tele.localization.frame)
            with patch.object(C, "LOG_ROOT", str(self.home)), patch.object(F, "site_report", None):
                log.init_log_dir()
            try:
                log.log_visual_row()
                log.log_visual_row()
                folder = Path(F.log_dir)
                self.assertEqual([p.name for p in folder.glob("*_raw.csv")], [source + "_raw.csv"])
                with (folder / (source + "_raw.csv")).open() as f:
                    header, values = list(csv.reader(f))
                self.assertIn(source + "_z", header)
                self.assertEqual(float(values[header.index("mavros_z")]), 1.5)
            finally:
                logging.getLogger("rosout").removeHandler(F.events_fh)
                for out in (F.events_fh, F.csv_main, F.csv_visual, F.csv_ekf, F.csv_gate, F.csv_timing):
                    out.close()


if __name__ == "__main__":
    unittest.main()
