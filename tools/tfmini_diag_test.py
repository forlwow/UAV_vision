# -*- coding: utf-8 -*-
"""TFmini 诊断记录（tfmini_diag.jsonl）与 /diagnostics 订阅的离线检查。

2026-12-22 按 #40 评审补：重复帧、短缺帧、未恢复就关闭、慢写、队列满、多线程重复读取。
"""

import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'sim' / 'stubs'))

from vb09.common.geom import quat_from_euler
from vb09.flight import tfmini_diag
from vb09.flight.ground_clearance_input import start_ground_clearance


def pitch(degrees):
    return quat_from_euler(0.0, math.radians(degrees), 0.0)


def read_jsonl(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def wait_for(predicate, timeout=5.0, step=0.01):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def obs(valid, reason, stamp, clearance=1.6, age=0.02, slant=None):
    return SimpleNamespace(valid=valid, reason=reason, age_s=age, stamp_s=stamp,
                           slant_m=clearance if slant is None else slant,
                           clearance_m=clearance if valid else None)


class TfminiDiagWriterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / 'tfmini_diag.jsonl')
        self.assertTrue(tfmini_diag.init(self.path))

    def tearDown(self):
        try:
            tfmini_diag.close()
        finally:
            self.tmp.cleanup()

    def rows(self):
        return read_jsonl(self.path)

    def summary(self):
        return [r for r in self.rows() if r['kind'] == 'summary'][-1]

    # ---- 1. /diagnostics 1 Hz 快照 ----
    def test_diag_rows_and_status_counts(self):
        tfmini_diag.diag({'t': 10.1, 'stamp': 10.0, 'status': 'ok', 'raw_distance_cm': 160,
                          'strength': 220, 'age_s': 0.02, 'frames': 5000, 'valid_frames': 4000,
                          'checksum_errors': 1, 'discarded_backlogs': 2, 'mode': 'observe'})
        tfmini_diag.diag({'t': 11.1, 'stamp': 11.0, 'status': 'weak_signal', 'raw_distance_cm': 160,
                          'strength': 40, 'age_s': 0.02, 'frames': 5100, 'valid_frames': 4000,
                          'checksum_errors': 1, 'discarded_backlogs': 2, 'mode': 'observe'})
        tfmini_diag.close()
        rows = self.rows()
        self.assertEqual(rows[0]['kind'], 'header')
        diag = [r for r in rows if r['kind'] == 'diag']
        self.assertEqual(len(diag), 2)
        self.assertEqual(diag[0]['status'], 'ok')
        self.assertEqual(diag[0]['raw_distance_cm'], 160)
        self.assertEqual(diag[0]['strength'], 220)
        self.assertEqual((diag[0]['frames'], diag[0]['valid_frames']), (5000, 4000))
        self.assertEqual((diag[0]['checksum_errors'], diag[0]['discarded_backlogs']), (1, 2))
        self.assertAlmostEqual(diag[0]['age_s'], 0.02)
        s = self.summary()
        self.assertEqual(s['diag_records'], 2)
        self.assertEqual(s['status_counts'], {'ok': 1, 'weak_signal': 1})

    # ---- 2. 状态转移 + 无效时长 = 首次无效 → 恢复 ----
    def test_obs_state_machine_and_invalid_duration(self):
        tfmini_diag.observe(12.00, obs(True, 'ok', 12.00))
        tfmini_diag.observe(12.10, obs(False, 'stale_range', 12.00))   # 首次无效
        tfmini_diag.observe(12.20, obs(False, 'stale_range', 12.00))   # 同状态，忽略
        tfmini_diag.observe(12.30, obs(False, 'stale_attitude', 12.00))
        tfmini_diag.observe(12.33, obs(True, 'ok', 12.33))             # 恢复
        tfmini_diag.close()
        kinds = [r['kind'] for r in self.rows()]
        self.assertEqual(kinds, ['header', 'obs_begin', 'obs_reason', 'sample_gap', 'obs_end', 'summary'])
        end = [r for r in self.rows() if r['kind'] == 'obs_end'][0]
        self.assertAlmostEqual(end['invalid_duration_s'], 0.23, places=3)
        s = self.summary()
        self.assertEqual(s['invalid_episodes'], 1)
        self.assertAlmostEqual(s['invalid_total_s'], 0.23, places=3)
        self.assertAlmostEqual(s['longest_invalid_s'], 0.23, places=3)
        self.assertFalse(s['open_invalid'])
        self.assertEqual(s['obs_state_counts'], {'ok': 2, 'stale_range': 1, 'stale_attitude': 1})

    # ---- 3. 重复读同一帧不算新样本；样本间隔只按不同时间戳算 ----
    def test_duplicate_reads_of_same_frame_are_not_new_samples(self):
        # 10.000 这一帧被连读 5 次（遥测/控制线程），之后 30 Hz 新帧，然后缺一帧 0.233 s
        for _ in range(5):
            tfmini_diag.observe(10.00, obs(True, 'ok', 10.000))
        tfmini_diag.observe(10.02, obs(True, 'ok', 10.033))
        tfmini_diag.observe(10.05, obs(True, 'ok', 10.066))
        tfmini_diag.observe(10.30, obs(True, 'ok', 10.299))   # gap 0.233
        tfmini_diag.observe(10.32, obs(True, 'ok', 10.333))
        tfmini_diag.close()
        s = self.summary()
        self.assertEqual(s['sample_stamps'], 5)               # 5 个不同时间戳（不是 8 次调用）
        self.assertAlmostEqual(s['sample_gap_max_s'], 0.233, places=3)
        self.assertEqual(s['deduped'], 4)                     # 重复读 5 次里 4 次一样 → 4 次被去重
        gaps = [r for r in self.rows() if r['kind'] == 'sample_gap']
        self.assertEqual(len(gaps), 1)
        self.assertAlmostEqual(gaps[0]['gap_s'], 0.233, places=3)
        self.assertEqual(s['obs_state_counts'].get('ok'), 5)  # 去重后只算 5 个不同状态
        # 重复读同一帧不会制造额外的 obs 起止事件
        self.assertEqual([r['kind'] for r in self.rows() if r['kind'].startswith('obs_')], [])

    # ---- 4. 短缺帧：无效 0.25 s 后恢复 → 时长 = 首次无效到恢复（不是样本间隔） ----
    def test_short_missing_frames_duration_from_first_invalid(self):
        tfmini_diag.observe(20.000, obs(True, 'ok', 20.000))
        tfmini_diag.observe(20.200, obs(True, 'ok', 20.200))
        # 下一帧晚了 0.25 s：从 20.25 起 stale，20.45 恢复（新时间戳 20.45）
        t = 20.250
        while t < 20.4499:
            tfmini_diag.observe(round(t, 4), obs(False, 'stale_range', 20.200, age=round(t - 20.2, 3)))
            t += 0.05
        tfmini_diag.observe(20.450, obs(True, 'ok', 20.450))
        tfmini_diag.close()
        s = self.summary()
        self.assertAlmostEqual(s['sample_gap_max_s'], 0.25, places=3)   # 时间戳间隔
        end = [r for r in self.rows() if r['kind'] == 'obs_end'][0]
        self.assertAlmostEqual(end['invalid_duration_s'], 0.20, places=3)  # 首次无效 20.25 → 恢复 20.45
        differ = abs(s['sample_gap_max_s'] - end['invalid_duration_s'])
        self.assertGreater(differ, 0.02)                                # 两个量确实不同

    # ---- 5. 未恢复就关闭：下界 + open_invalid，不伪造 obs_end ----
    def test_closed_while_still_invalid_gives_lower_bound_not_recovery(self):
        tfmini_diag.observe(30.000, obs(True, 'ok', 30.000))
        tfmini_diag.observe(30.100, obs(True, 'ok', 30.100))
        tfmini_diag.observe(30.300, obs(False, 'stale_range', 30.100))   # 首次无效
        for dt in (0.05, 0.15, 0.25, 0.35, 0.45, 0.521):
            tfmini_diag.observe(30.300 + dt, obs(False, 'stale_range', 30.100))
        tfmini_diag.close()
        s = self.summary()
        self.assertTrue(s['open_invalid'])
        self.assertAlmostEqual(s['open_invalid_lower_bound_s'], 0.521, places=3)
        self.assertEqual(s['invalid_total_s'], 0.0)       # 只统计已结束的段
        self.assertEqual(s['longest_invalid_s'], 0.0)
        self.assertEqual([r['kind'] for r in self.rows() if r['kind'] == 'obs_end'], [])
        # 重复 close 不能重复结算 / 不能多写一条 summary
        tfmini_diag.close()
        tfmini_diag.close()
        self.assertEqual(len([r for r in self.rows() if r['kind'] == 'summary']), 1)

    # ---- 6. 慢写不卡调用方 ----
    def test_slow_write_does_not_block_callers(self):
        w = tfmini_diag._W
        orig = w._write

        def slow(obj):
            time.sleep(0.03)          # 模拟一次慢 flush（评审注入的是 40 ms）
            orig(obj)

        w._write = slow
        t0 = time.time()
        for i in range(60):
            tfmini_diag.observe(40 + i * 0.01, obs(True, 'ok', 40 + i * 0.01))
        elapsed = time.time() - t0
        self.assertLess(elapsed, 0.2)          # 60 次调用 ≈ 立刻返回（若同步写要 60×30 ms = 1.8 s）
        t1 = time.time()
        tfmini_diag.close(timeout=3.0)         # 有上限；写线程慢慢写完 summary
        self.assertLess(time.time() - t1, 3.2)
        self.assertTrue(wait_for(lambda: w.done, 5.0))
        s = self.summary()
        self.assertEqual(s['sample_stamps'], 60)

    # ---- 7. 队列满：不阻塞 + 记丢弃数 ----
    def test_queue_full_counts_drops_and_never_blocks(self):
        tfmini_diag.close()
        small = str(Path(self.tmp.name) / 'small.jsonl')
        self.assertTrue(tfmini_diag.init(small, maxsize=4))
        w = tfmini_diag._W
        orig = w._write

        def slow(obj):
            time.sleep(0.05)
            orig(obj)

        w._write = slow
        time.sleep(0.01)                     # 让写线程先拿到表头那条（开始慢慢写）
        t0 = time.time()
        for i in range(200):
            tfmini_diag.observe(50 + i * 0.01, obs(True, 'ok', 50 + i * 0.01))
        elapsed = time.time() - t0
        self.assertLess(elapsed, 0.3)         # 队列满时 put_nowait 直接丢，不等待
        self.assertGreater(w.dropped, 0)
        tfmini_diag.close(timeout=3.0)
        self.assertTrue(wait_for(lambda: w.done, 6.0))
        rows = read_jsonl(small)
        s = [r for r in rows if r['kind'] == 'summary'][-1]
        self.assertGreater(s['dropped'], 0)
        self.assertEqual(s['sample_stamps'] + s['dropped'], 200)   # 其余都进了日志

    # ---- 8. 多线程重复读（遥测 + 控制）不重计；倒序丢弃 ----
    def test_concurrent_same_reads_are_deduped_and_out_of_order_dropped(self):
        import threading as _th
        n = 20
        barrier = _th.Barrier(2)
        errors = []

        def feeder():
            try:
                for k in range(n):
                    st = round(60 + k * 0.033, 3)
                    barrier.wait(5.0)
                    # 两个线程在同一拍读同一帧（遥测 + 控制）→ 同样的 (t, stamp, valid, reason)
                    tfmini_diag.observe(st, obs(True, 'ok', st))
            except Exception as e:           # pragma: no cover
                errors.append(e)

        threads = [_th.Thread(target=feeder) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        # 同一帧再被重复读 1 次（同一时刻同一 stamp）→ 去重
        last = round(60 + (n - 1) * 0.033, 3)
        tfmini_diag.observe(last, obs(True, 'ok', last))
        tfmini_diag.close()
        s = self.summary()
        self.assertEqual(s['sample_stamps'], n)               # 20 个不同时间戳
        self.assertEqual(s['obs_state_counts'].get('ok'), n)
        self.assertEqual(s['deduped'], n + 1)                 # 每拍重复 1 次 + 额外 1 次
        self.assertEqual(s['out_of_order'], 0)

    # ---- 8b. 倒序样本（并发读取拿到旧时刻）丢弃，不重计、不乱序 ----
    def test_out_of_order_sample_is_dropped(self):
        tfmini_diag.observe(70.10, obs(True, 'ok', 70.10))
        tfmini_diag.observe(65.00, obs(True, 'ok', 65.00))      # 旧时刻 → 丢弃
        tfmini_diag.observe(70.20, obs(True, 'ok', 70.20))
        tfmini_diag.close()
        s = self.summary()
        self.assertEqual(s['out_of_order'], 1)
        self.assertEqual(s['sample_stamps'], 2)
        self.assertEqual(s['obs_state_counts'].get('ok'), 2)

    # ---- 9. 数据异常 / 打不开文件都不抛异常 ----
    def test_failed_open_and_garbage_inputs_never_raise(self):
        missing = str(Path(self.tmp.name) / 'no_such_dir' / 'tfmini_diag.jsonl')
        self.assertFalse(tfmini_diag.init(missing))
        self.assertTrue(tfmini_diag.error())
        tfmini_diag.diag({'t': 1.0, 'status': 'ok'})
        tfmini_diag.observe(1.0, obs(False, 'stale_range', 1.0))
        tfmini_diag.observe(1.1, obs(True, 'ok', 1.1))
        tfmini_diag.fsync()
        tfmini_diag.close()
        tfmini_diag.diag({'t': 2.0, 'status': 'ok'})          # close 之后也只能是 no-op
        tfmini_diag.close()
        self.assertTrue(tfmini_diag.init(self.path))
        tfmini_diag.observe(2.0, SimpleNamespace(valid=True, reason='ok', stamp_s=None))  # 缺字段
        tfmini_diag.diag({'t': 'bad'})                          # 缺 status
        tfmini_diag.close()
        self.assertIn('summary', [r['kind'] for r in self.rows()])


class GroundClearanceDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / 'tfmini_diag.jsonl')
        self.assertTrue(tfmini_diag.init(self.path))
        self.now = 10.0
        self.ros = SimpleNamespace(
            get_param=Mock(return_value={
                'enabled': True,
                'range_topic': '/test/range',
                'attitude_topic': '/test/attitude',
                'range_frame_id': 'down',
                'sensor_offset_flu_m': [0, 0, -0.2],
                'sensor_to_body_quat_xyzw': list(pitch(90)),
            }),
            Subscriber=Mock(return_value=SimpleNamespace(unregister=lambda: None)),
            loginfo=Mock(),
            Time=SimpleNamespace(now=lambda: SimpleNamespace(to_sec=lambda: self.now)),
        )

    def tearDown(self):
        try:
            tfmini_diag.close()
        finally:
            self.tmp.cleanup()

    def stamp(self, seconds):
        return SimpleNamespace(to_sec=lambda: seconds)

    def test_diagnostics_subscription_and_obs_transitions_are_logged(self):
        with patch.multiple('sensor_msgs.msg', Imu=object, Range=object, create=True):
            reader = start_ground_clearance(self.ros)
        callbacks = {call.args[0]: call.args[2] for call in self.ros.Subscriber.call_args_list}
        self.assertIn('/diagnostics', callbacks)

        values = [
            SimpleNamespace(key='mode', value='observe'),
            SimpleNamespace(key='raw_distance_cm', value='160'),
            SimpleNamespace(key='strength', value='40'),
            SimpleNamespace(key='age_s', value='0.02'),
            SimpleNamespace(key='frames', value='5000'),
            SimpleNamespace(key='valid_frames', value='4000'),
            SimpleNamespace(key='checksum_errors', value='0'),
            SimpleNamespace(key='discarded_backlogs', value='1'),
        ]
        message = SimpleNamespace(
            header=SimpleNamespace(stamp=self.stamp(10.0)),
            status=[
                SimpleNamespace(name='/other_node', message='ok', values=[]),
                SimpleNamespace(name='/tfmini_plus', message='weak_signal', values=values),
            ],
        )
        callbacks['/diagnostics'](message)

        imu = SimpleNamespace(header=SimpleNamespace(stamp=self.stamp(10.0)),
                              orientation=SimpleNamespace(x=0, y=0, z=0, w=1),
                              orientation_covariance=[0])
        reading = SimpleNamespace(header=SimpleNamespace(stamp=self.stamp(10.0), frame_id='down'),
                                  range=2.0, min_range=0.1, max_range=12.0)
        callbacks['/test/attitude'](imu)
        callbacks['/test/range'](reading)

        self.assertTrue(reader().valid)
        self.assertTrue(reader().valid)               # 同一帧重复读（遥测）→ 去重
        self.now = 10.30                              # 0.30 s 无新样本 → stale_range
        o = reader()
        self.assertFalse(o.valid)
        self.assertEqual(o.reason, 'stale_attitude')
        self.now = 10.33
        callbacks['/test/range'](SimpleNamespace(
            header=SimpleNamespace(stamp=self.stamp(10.33), frame_id='down'),
            range=2.0, min_range=0.1, max_range=12.0))
        callbacks['/test/attitude'](SimpleNamespace(
            header=SimpleNamespace(stamp=self.stamp(10.33)),
            orientation=SimpleNamespace(x=0, y=0, z=0, w=1), orientation_covariance=[0]))
        self.assertTrue(reader().valid)

        tfmini_diag.close()
        rows = read_jsonl(self.path)
        kinds = [r['kind'] for r in rows]
        self.assertIn('diag', kinds)
        diag = [r for r in rows if r['kind'] == 'diag'][0]
        self.assertEqual(diag['status'], 'weak_signal')
        self.assertEqual(diag['raw_distance_cm'], 160)
        self.assertEqual(diag['strength'], 40)
        self.assertEqual(diag['frames'], 5000)
        self.assertEqual(diag['valid_frames'], 4000)
        self.assertEqual(diag['discarded_backlogs'], 1)
        self.assertEqual(diag['mode'], 'observe')
        self.assertAlmostEqual(diag['stamp'], 10.0)

        begin = [r for r in rows if r['kind'] == 'obs_begin']
        end = [r for r in rows if r['kind'] == 'obs_end']
        self.assertEqual(len(begin), 1)
        self.assertEqual(begin[0]['reason'], 'stale_attitude')
        self.assertEqual(len(end), 1)
        self.assertAlmostEqual(end[0]['invalid_duration_s'], 0.03, places=2)   # 首次无效 10.30 → 恢复 10.33
        summary = [r for r in rows if r['kind'] == 'summary'][0]
        self.assertEqual(summary['invalid_episodes'], 1)
        self.assertGreaterEqual(summary['obs_state_counts'].get('ok', 0), 1)

    def test_optional_node_counters_recorded_or_none_when_missing(self):
        with patch.multiple('sensor_msgs.msg', Imu=object, Range=object, create=True):
            start_ground_clearance(self.ros)
        callbacks = {call.args[0]: call.args[2] for call in self.ros.Subscriber.call_args_list}
        base = [SimpleNamespace(key='frames', value='100'),
                SimpleNamespace(key='valid_frames', value='90'),
                SimpleNamespace(key='checksum_errors', value='0'),
                SimpleNamespace(key='discarded_backlogs', value='0'),
                SimpleNamespace(key='mode', value='observe')]
        # 新节点：带三个可选计数（逐帧 weak_signal / saturated / out_of_range）
        new_vals = base + [SimpleNamespace(key='weak_signal_frames', value='3'),
                           SimpleNamespace(key='saturated_frames', value='1'),
                           SimpleNamespace(key='out_of_range_frames', value='2')]
        callbacks['/diagnostics'](SimpleNamespace(
            header=SimpleNamespace(stamp=self.stamp(10.0)),
            status=[SimpleNamespace(name='/tfmini_plus', message='ok', values=new_vals)]))
        # 旧节点：没有这三个 key
        callbacks['/diagnostics'](SimpleNamespace(
            header=SimpleNamespace(stamp=self.stamp(11.0)),
            status=[SimpleNamespace(name='/tfmini_plus', message='ok', values=base)]))
        tfmini_diag.close()
        diag = [r for r in read_jsonl(self.path) if r['kind'] == 'diag']
        self.assertEqual(diag[0]['weak_signal_frames'], 3)
        self.assertEqual(diag[0]['saturated_frames'], 1)
        self.assertEqual(diag[0]['out_of_range_frames'], 2)
        for key in ('weak_signal_frames', 'saturated_frames', 'out_of_range_frames'):
            self.assertIn(key, diag[1])
            self.assertIsNone(diag[1][key])          # 旧节点缺字段 → None（不是 0）

    def test_bad_diagnostics_message_does_not_break_reading(self):
        with patch.multiple('sensor_msgs.msg', Imu=object, Range=object, create=True):
            start_ground_clearance(self.ros)
        callbacks = {call.args[0]: call.args[2] for call in self.ros.Subscriber.call_args_list}
        callbacks['/diagnostics'](SimpleNamespace(status=[SimpleNamespace(name='/tfmini_plus')]))
        callbacks['/diagnostics'](SimpleNamespace(header=SimpleNamespace(stamp=self.stamp(10.0)),
                                                  status=[SimpleNamespace(name='/tfmini_plus',
                                                                          message='ok',
                                                                          values=[SimpleNamespace(key='strength', value='abc')])]))
        tfmini_diag.close()
        rows = read_jsonl(self.path)
        diag = [r for r in rows if r['kind'] == 'diag'][-1]
        self.assertEqual(diag['status'], 'ok')
        self.assertIsNone(diag['strength'])
        self.assertIsNone(diag['raw_distance_cm'])


if __name__ == '__main__':
    unittest.main()
