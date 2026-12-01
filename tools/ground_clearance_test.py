# -*- coding: utf-8 -*-
"""离地观测的几何、时效和任务遥测检查。"""

import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'sim' / 'stubs'))

from vb09.common.geom import quat_from_euler
from vb09.flight import config
from vb09.flight.ctx import bind_defaults
from vb09.flight.ground_clearance_input import start_ground_clearance
from vb09.flight.log import build_telemetry
from vb09.perception.ground_clearance import GroundClearance, GroundClearanceConfig


def pitch(degrees):
    return quat_from_euler(0.0, math.radians(degrees), 0.0)


class GroundClearanceTest(unittest.TestCase):
    def setUp(self):
        self.clock = Mock(return_value=100.0)
        self.observer = GroundClearance(
            GroundClearanceConfig((0.1, 0.0, -0.2), pitch(90)), clock=self.clock,
        )

    def test_uses_matched_attitude_and_installed_offset(self):
        self.observer.add_attitude(10.0, pitch(20))
        self.observer.add_range(10.0, 2.0)
        self.observer.add_attitude(10.04, pitch(50))

        observation = self.observer.snapshot(10.05)
        angle = math.radians(20)
        self.assertTrue(observation.valid)
        self.assertEqual(observation.attitude_skew_s, 0.0)
        self.assertAlmostEqual(observation.clearance_m, 2.2 * math.cos(angle) + 0.1 * math.sin(angle))

    def test_stale_range_with_frozen_ros_clock(self):
        self.observer.add_range(10.0, 2.0)
        self.clock.return_value = 100.21
        self.observer.add_attitude(10.0, pitch(0))

        observation = self.observer.snapshot(10.0)
        self.assertEqual(observation.reason, 'stale_range')
        self.assertIsNone(observation.clearance_m)

    def test_old_message_stamp_means_stale_on_receipt(self):
        self.observer.add_range(9.0, 2.0)
        self.assertEqual(self.observer.snapshot(10.0).reason, 'stale_range')

    def test_fresh_range_does_not_refresh_cached_attitude(self):
        self.observer.add_attitude(10.0, pitch(0))
        self.clock.return_value = 100.21
        self.observer.add_range(10.0, 2.0)
        self.assertEqual(self.observer.snapshot(10.0).reason, 'stale_attitude')

    def test_attitude_skew_and_tilt_are_invalid(self):
        self.observer.add_range(10.0, 2.0)
        self.observer.add_attitude(9.9, pitch(0))
        self.assertEqual(self.observer.snapshot(10.0).reason, 'attitude_skew')
        self.observer.add_attitude(10.0, pitch(40))
        self.assertEqual(self.observer.snapshot(10.0).reason, 'beam_tilt')

    def test_zero_installation_quaternion_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'sensor_to_body_quat_xyzw'):
            GroundClearanceConfig((0, 0, 0), (0, 0, 0, 0))


class GroundClearanceTelemetryTest(unittest.TestCase):
    def setUp(self):
        config.derive()
        bind_defaults()
        self.ros = SimpleNamespace(
            get_param=Mock(return_value={}), Subscriber=Mock(), loginfo=Mock(),
            Time=SimpleNamespace(now=lambda: self.stamp(10.02)),
        )

    @staticmethod
    def stamp(seconds):
        return SimpleNamespace(to_sec=lambda: seconds)

    def test_legacy_start_keeps_telemetry_shape(self):
        reader = start_ground_clearance(self.ros)
        self.assertIsNone(reader)
        self.ros.Subscriber.assert_not_called()
        self.assertNotIn('ground_clearance', build_telemetry(reader))

    def test_ros_callbacks_feed_task_telemetry_and_reject_wrong_frame(self):
        self.ros.get_param.return_value = {
            'enabled': True,
            'range_topic': '/test/range',
            'attitude_topic': '/test/attitude',
            'range_frame_id': 'down',
            'sensor_offset_flu_m': [0, 0, -0.2],
            'sensor_to_body_quat_xyzw': list(pitch(90)),
            'max_sample_age_s': 1.0,
        }
        with patch.multiple('sensor_msgs.msg', Imu=object, Range=object, create=True):
            reader = start_ground_clearance(self.ros)
        subscribers = {call.args[0]: call.args[2] for call in self.ros.Subscriber.call_args_list}
        imu = SimpleNamespace(
            header=SimpleNamespace(stamp=self.stamp(10.0)),
            orientation=SimpleNamespace(x=0, y=0, z=0, w=1), orientation_covariance=[0],
        )
        reading = SimpleNamespace(
            header=SimpleNamespace(stamp=self.stamp(10.0), frame_id='down'),
            range=2.0, min_range=0.1, max_range=12.0,
        )
        subscribers['/test/attitude'](imu)
        subscribers['/test/range'](reading)
        telemetry = json.loads(json.dumps(build_telemetry(reader), allow_nan=False))
        self.assertIn('setpoint', telemetry)
        self.assertTrue(telemetry['ground_clearance']['valid'])
        self.assertAlmostEqual(telemetry['ground_clearance']['clearance_m'], 2.2)

        reading.header.frame_id = 'other'
        subscribers['/test/range'](reading)
        observation = build_telemetry(reader)['ground_clearance']
        self.assertFalse(observation['valid'])
        self.assertIsNone(observation['clearance_m'])
        self.assertEqual(observation['reason'], 'range_frame_mismatch')


if __name__ == '__main__':
    unittest.main()
