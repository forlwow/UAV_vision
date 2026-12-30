"""公共定位接口离线回归。仅使用 sim/stubs 和内存样本，不访问飞控。"""
import csv
import json
import logging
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
        self.tele = Telemetry()
        for mock in (patch.object(Path, "home", return_value=self.home),
                     patch.object(rospy.Time, "now", return_value=self.now),
                     patch.multiple(C, VISION_LOST_LAND_S=.6, VISION_LOST_ENABLE=True),
                     patch.dict(vars(F), vars(FlightContext()))):
            mock.start()
            self.addCleanup(mock.stop)
        F.tele = self.tele
        F.setpoint = SetpointState()
        F.site_report = {"localization": "micovio", "patrol_reset_count": 0}
        self.tele.localization = self.provider = provider_for(F.site_report)
        self.stream = Mock(fault="", reason="等待视觉流")
        with patch.object(micovio, "subscribe", return_value=self.stream):
            self.provider.subscribe(self.tele)
        self.px4()

    def px4(self):
        pose, vel, ekf = PoseStamped(), TwistStamped(), EstimatorStatus()
        pose.header.stamp = vel.header.stamp = self.now
        pose.pose.orientation.w = 1.
        pose.pose.position.z = 1.5
        vel.twist.linear.x = .1
        ekf.attitude_status_flag = ekf.velocity_horiz_status_flag = True
        ekf.velocity_vert_status_flag = ekf.pos_vert_abs_status_flag = ekf.pos_horiz_rel_status_flag = True
        ekf.const_pos_mode_status_flag = False
        self.tele.set_pose(pose)
        self.tele.set_velocity(vel)
        self.tele.set_estimator_status(ekf)
        self.tele.set_state(NS(mode="MANUAL", connected=True, armed=False))
        self.tele.set_extended_state(NS(landed_state=1))
        self.tele.set_battery(NS(voltage=16.))

    def check_source(self):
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
        self.now.s += .61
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
