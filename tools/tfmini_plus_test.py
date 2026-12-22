# -*- coding: utf-8 -*-
"""离线回归测试，无需 ROS、pyserial 或设备。"""

import csv
import io
import struct
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from tfmini_plus_check import read_measurements
from tfmini_plus_node import NodeConfig, RangeNode
from vb09.perception.tfmini_plus import TFminiPlusLimits, TFminiPlusParser
from vb09.perception.tfmini_plus_reader import TFminiPlusReader


def make_frame(distance_cm, strength):
    body = b"\x59\x59" + struct.pack("<HHH", distance_cm, strength, 2496)
    return body + bytes((sum(body) % 256,))


class TFminiPlusTest(unittest.TestCase):
    def test_known_frame_and_all_two_chunk_splits(self):
        frame = bytes.fromhex("59 59 1a 01 f2 0b c0 09 93")
        for split in range(1, len(frame)):
            with self.subTest(split=split):
                parser = TFminiPlusParser()
                self.assertEqual(parser.feed(frame[:split]), [])
                sample, = parser.feed(frame[split:])
                self.assertEqual((sample.distance_cm, sample.distance_m), (282, 2.82))
                self.assertEqual((sample.strength, sample.temperature_c), (3058, 56.0))
                self.assertEqual(parser.checksum_errors, 0)

    def test_checksum_and_resync(self):
        bad = bytearray(make_frame(100, 300))
        bad[-1] ^= 1
        parser = TFminiPlusParser()
        stream = b"\x01\x59\x00" + bad + make_frame(50, 300) + make_frame(200, 300)
        samples = []
        for byte in stream:
            samples.extend(parser.feed(bytes((byte,))))
        self.assertEqual([s.distance_m for s in samples], [0.5, 2.0])
        self.assertEqual(parser.checksum_errors, 1)

    def test_validity_boundaries(self):
        cases = (
            (5, 100, "ok", 0.05), (1200, 65534, "ok", 12.0),
            (0, 99, "weak_signal", None), (0, 65535, "saturated", None),
            (4, 100, "out_of_range", None), (1201, 100, "out_of_range", None),
        )
        for cm, strength, status, metres in cases:
            with self.subTest(cm=cm, strength=strength):
                sample, = TFminiPlusParser().feed(make_frame(cm, strength))
                self.assertEqual((sample.status, sample.distance_m), (status, metres))

    def test_invalid_limits(self):
        for limits in ((4, 400, 100), (0, 400, 100), (400, 400, 100), (5, 1201, 100),
                       (5, 400, 99), (5, 400, 65535)):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                TFminiPlusLimits(*limits)

    def test_bench_tool_reports_custom_limits_in_csv(self):
        class Port:
            def __init__(self, data):
                self.in_waiting = len(data)
                self.data = data

            def read(self, size):
                if not self.data:
                    raise KeyboardInterrupt
                data, self.data = self.data[:size], self.data[size:]
                self.in_waiting = len(self.data)
                return data

        port = Port(make_frame(29, 300) + make_frame(30, 299) + make_frame(30, 300))
        output = io.StringIO()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(read_measurements(port, None, output, TFminiPlusLimits(30, 400, 300)), 0)
        output.seek(0)
        rows = [(r["raw_distance_cm"], r["distance_m"], r["status"]) for r in csv.DictReader(output)]
        self.assertEqual(rows, [("29", "", "out_of_range"), ("30", "", "weak_signal"), ("30", "0.3", "ok")])


class FakeSerial:
    def __init__(self):
        self.data = b''
        self.disconnected = False
        self.closed = False

    @property
    def in_waiting(self):
        if self.disconnected:
            raise OSError('USB removed')
        return len(self.data)

    def read(self, count):
        data, self.data = self.data[:count], self.data[count:]
        return data

    def reset_input_buffer(self):
        self.data = b''

    def close(self):
        self.closed = True


class ReaderTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.port = FakeSerial()
        self.reader = TFminiPlusReader(lambda: self.port, max_sample_age_s=0.15,
                                      reconnect_interval_s=1.0, clock=lambda: self.now)
        self.addCleanup(self.reader.close)
        self.reader.poll()

    def test_latest_only_and_invalid_frame_revokes_pending(self):
        self.port.data = make_frame(100, 300) + make_frame(150, 300)
        self.reader.poll()
        self.assertEqual(self.reader.take_latest().sample.distance_m, 1.5)
        self.assertIsNone(self.reader.take_latest())
        self.port.data = make_frame(100, 300) + make_frame(0, 80)
        self.reader.poll()
        self.assertIsNone(self.reader.take_latest())
        health = self.reader.health()
        self.assertEqual((health.state, health.frames, health.valid_frames), ('weak_signal', 4, 3))

    def test_frame_status_counters_count_every_frame_in_a_batch(self):
        # 同一批读进来：ok → 弱信号 → 饱和 → 越界 → ok（末帧已恢复正常）
        self.port.data = (make_frame(150, 300) + make_frame(0, 80) + make_frame(150, 65535)
                          + make_frame(0, 300) + make_frame(150, 300))
        self.reader.poll()
        health = self.reader.health()
        self.assertEqual(health.state, 'ok')            # 末帧正常 → 状态 ok（不能掩盖中间的坏帧）
        self.assertEqual((health.frames, health.valid_frames), (5, 2))
        self.assertEqual(health.weak_signal_frames, 1)
        self.assertEqual(health.saturated_frames, 1)
        self.assertEqual(health.out_of_range_frames, 1)
        self.assertEqual(self.reader.take_latest().sample.distance_m, 1.5)
        # 再读一批（只有弱信号）→ 累计继续加，不重置
        self.port.data = make_frame(0, 80) + make_frame(0, 80)
        self.reader.poll()
        health = self.reader.health()
        self.assertEqual((health.frames, health.valid_frames), (7, 2))
        self.assertEqual((health.weak_signal_frames, health.saturated_frames,
                          health.out_of_range_frames), (3, 1, 1))
        self.assertEqual(health.state, 'weak_signal')

    def test_stale_sample_and_buffered_frames_after_pause(self):
        self.port.data = make_frame(200, 300)
        self.reader.poll()
        self.now = 0.16
        self.assertIsNone(self.reader.take_latest())
        self.assertEqual(self.reader.health().state, 'stale')
        self.port.data = make_frame(200, 300)
        self.assertIsNone(self.reader.poll())
        self.assertIsNone(self.reader.take_latest())
        self.assertEqual(self.reader.health().discarded_backlogs, 1)
        self.port.data = make_frame(250, 300)
        self.reader.poll()
        self.assertEqual(self.reader.take_latest().sample.distance_m, 2.5)

    def test_reconnect_discards_partial_frame_and_respects_retry(self):
        frame = make_frame(100, 300)
        self.port.data = make_frame(200, 300) + frame[:4]
        self.reader.poll()
        disconnected_port = self.port
        disconnected_port.disconnected = True
        self.reader.poll()
        self.assertTrue(disconnected_port.closed)
        self.assertIsNone(self.reader.take_latest())
        self.assertEqual(self.reader.health().state, 'disconnected')

        self.port = FakeSerial()
        self.now = 0.9
        self.reader.poll()
        self.assertEqual(self.reader.health().state, 'disconnected')
        self.now = 1.0
        self.reader.poll()
        self.assertEqual(self.reader.health().state, 'waiting')
        self.port.data = frame[4:] + frame
        self.reader.poll()
        self.assertEqual(self.reader.take_latest().sample.distance_m, 1.0)
        self.assertEqual(self.reader.health().frames, 2)

    def test_open_error_retries(self):
        def open_port():
            if self.now < 1.0:
                raise OSError('device unavailable')
            return self.port

        reader = TFminiPlusReader(open_port, max_sample_age_s=0.15, reconnect_interval_s=1.0,
                                  clock=lambda: self.now)
        self.addCleanup(reader.close)
        reader.poll()
        self.assertIn('unavailable', reader.health().last_error)
        self.now = 1.0
        reader.poll()
        self.assertEqual(reader.health().state, 'waiting')


class ROSMessage:
    INFRARED = 1
    OK, WARN, ERROR, STALE = range(4)

    def __init__(self):
        self.header = SimpleNamespace()


class RangeNodeTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.published = {}
        self.port = FakeSerial()
        self.reader = TFminiPlusReader(lambda: self.port, max_sample_age_s=0.15,
                                      reconnect_interval_s=1.0, clock=lambda: self.now)
        self.addCleanup(self.reader.close)
        self.ros = SimpleNamespace(Publisher=self.publisher, resolve_name=lambda name: name,
                                   get_name=lambda: '/tfmini_plus',
                                   Time=SimpleNamespace(now=lambda: self.now + 100))
        messages = patch.dict(sys.modules, {
            'sensor_msgs.msg': SimpleNamespace(Range=ROSMessage),
            'diagnostic_msgs.msg': SimpleNamespace(DiagnosticArray=ROSMessage,
                                                   DiagnosticStatus=ROSMessage, KeyValue=SimpleNamespace),
        })
        messages.start()
        self.addCleanup(messages.stop)

    def publisher(self, topic, msg_type, **kwargs):
        messages = self.published.setdefault(topic, [])
        return SimpleNamespace(publish=messages.append)

    def test_observe_publishes_once_with_sample_timestamp(self):
        config = NodeConfig(serial_device='fake', min_distance_cm=30, max_distance_cm=400)
        node = RangeNode(self.ros, config, self.reader, clock=lambda: self.now)
        node.step()
        self.now = 0.01
        self.port.data = make_frame(150, 300)
        node.step()
        self.now = 0.04
        node.step()
        self.now = 0.08
        node.step()
        msg, = self.published[config.range_topic]
        self.assertEqual((msg.range, msg.min_range, msg.max_range), (1.5, 0.3, 4.0))
        self.assertEqual((msg.header.stamp, msg.header.frame_id), (100.01, config.frame_id))
        self.assertEqual(msg.radiation_type, ROSMessage.INFRARED)
        self.assertNotIn(config.mavros_topic, self.published)

    def test_forward_only_valid_samples_and_report_disconnect(self):
        config = NodeConfig(serial_device='fake', mode='forward', diagnostics_hz=10.0)
        node = RangeNode(self.ros, config, self.reader, clock=lambda: self.now)
        node.step()
        self.now = 0.04
        self.port.data = make_frame(150, 300)
        node.step()
        self.now = 0.08
        self.port.data = make_frame(0, 65535)
        node.step()
        self.now = 0.12
        self.port.disconnected = True
        node.step()
        self.assertEqual([msg.range for msg in self.published[config.mavros_topic]], [1.5])
        diagnostic = self.published[config.diagnostics_topic][-1].status[0]
        self.assertEqual((diagnostic.message, diagnostic.level), ('disconnected', ROSMessage.ERROR))
        self.assertIn('USB removed', [v.value for v in diagnostic.values])

    def test_diagnostics_expose_optional_frame_counters(self):
        config = NodeConfig(serial_device='fake', diagnostics_hz=10.0)
        node = RangeNode(self.ros, config, self.reader, clock=lambda: self.now)
        node.step()
        self.now = 0.12
        # 一批：弱信号 + 越界 + 饱和 + ok（末帧正常）
        self.port.data = (make_frame(0, 80) + make_frame(0, 300) + make_frame(150, 65535)
                          + make_frame(150, 300))
        node.step()
        diag = self.published[config.diagnostics_topic][-1].status[0]
        values = {v.key: v.value for v in diag.values}
        self.assertEqual(diag.message, 'ok')
        self.assertEqual(values['weak_signal_frames'], '1')
        self.assertEqual(values['saturated_frames'], '1')
        self.assertEqual(values['out_of_range_frames'], '1')
        self.assertEqual(values['frames'], '4')
        self.assertEqual(values['valid_frames'], '1')

    def test_diagnostics_omit_optional_counters_when_health_has_none(self):
        # 旧 health（没有这三个字段）→ 不写这三个 key（不能让消费者以为是 0）
        config = NodeConfig(serial_device='fake')
        node = RangeNode(self.ros, config, self.reader, clock=lambda: self.now)
        old = SimpleNamespace(state='ok', latest=None, age_s=None, frames=10, valid_frames=9,
                              checksum_errors=1, discarded_backlogs=0, last_error='')
        node._publish_diagnostics(old)
        diag = self.published[config.diagnostics_topic][-1].status[0]
        values = {v.key: v.value for v in diag.values}
        self.assertEqual(values['frames'], '10')
        for key in ('weak_signal_frames', 'saturated_frames', 'out_of_range_frames'):
            self.assertNotIn(key, values)

    def test_reject_topic_collision_after_remapping(self):
        config = NodeConfig(serial_device='fake')
        self.ros.resolve_name = lambda name: '/same' if name != config.diagnostics_topic else name
        with self.assertRaises(ValueError):
            RangeNode(self.ros, config, self.reader)
        self.assertEqual(self.published, {})

    def test_reject_bad_node_config(self):
        cases = ({'mode': 'bad'}, {'baud': True}, {'publish_hz': 120}, {'max_sample_age_s': 0.001},
                 {'min_distance_cm': 4}, {'min_strength': 100.1}, {'frame_id': ''},
                 {'diagnostics_hz': float('nan')}, {'field_of_view_rad': 5.0})
        for values in cases:
            with self.subTest(values=values), self.assertRaises(ValueError):
                NodeConfig(serial_device='fake', **values)

    def test_project_tfmini_configs(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        for rel in ('config/tfmini_plus.json', 'config/tfmini_plus.example.json'):
            cfg = NodeConfig.load(root / rel)
            self.assertEqual((cfg.min_distance_cm, cfg.max_distance_cm), (5, 1200))


if __name__ == "__main__":
    unittest.main()
