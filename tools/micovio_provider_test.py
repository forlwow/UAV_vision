"""离线模拟 PX4 1.12.3 只读控制台、飞控开机时间与任务视觉心跳。不连接设备。"""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import struct
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim/stubs"), str(ROOT)]
import mavros_msgs.msg
import rospy
from vb09.flight import micovio as m

# 取自 2026-12-29 补偿后手持日志。省略协方差等与本检查无关的字段。
EV = """listener vehicle_visual_odometry
TOPIC: vehicle_visual_odometry
 vehicle_odometry_s
 timestamp: 292659448  (0.003425 seconds ago)
 timestamp_sample: 292659448  (0 us before timestamp)
 x: -0.0034
 y: 0.0458
 z: -0.0801
 q: [0.9930, 0.0036, -0.0196, -0.1162]  (Roll: 0.6 deg, Pitch: -2.2 deg, Yaw: -13.4 deg)
 q_offset: [0.0000, 0.0000, 0.0000, 0.0000]
 vx: 0.0001
 vy: 0.0001
 vz: -0.0001
 local_frame: 1
 velocity_frame: 3
nsh> """
FLAGS = """TOPIC: estimator_status_flags
timestamp: 292779487  (0.281295 seconds ago)
cs_ev_pos: True
cs_ev_yaw: True
cs_ev_hgt: True
cs_baro_hgt: False
cs_rng_hgt: False
cs_gps_hgt: False
cs_ev_vel: False
reject_ver_pos: False
reject_hor_pos: False
reject_yaw: False"""
LOCAL = """TOPIC: vehicle_local_position
timestamp: 292768223 (0.007311 seconds ago)
xy_valid: True
v_xy_valid: True
z_valid: True
v_z_valid: True
z: -0.06
vz: 0"""


def packet(msgid, data, now):
    padded = data + bytes(-len(data) % 8)
    return NS(sysid=1, compid=1, msgid=msgid, framing_status=1, FRAMING_OK=1, len=len(data),
              payload64=struct.unpack("<%dQ" % (len(padded)//8), padded), header=NS(stamp=rospy.Time(now)))


def odometry(now, kind=2, x=1.):
    data = bytearray(232)
    struct.pack_into("<Q10f", data, 0, round((now-100.)*1.e6), x, 2., -1., 1., 0., 0., 0., .1, .2, .3)
    data[228:] = bytes([20, 12, 0, kind])
    return packet(331, data, now)


class Console:
    def __init__(self, lp=0):
        self.lp = lp
        self.calls = []
        self.pub, self.sub, self.open, self.close = (Mock() for _ in range(4))
        self.now = 400.
        self.latency = .12
        self.flags = FLAGS
        self.peer = 0

    def read(self, cmd):
        self.calls.append(cmd)
        if cmd == "ver all":
            return "PX4_FMU_V4 " + m.bench.FIRMWARE
        key = cmd.split()[-1]
        if cmd.startswith("param show ") and key in m.bench.VISION_PROFILE:
            return "x + %s [200,1230] : %d" % (key, m.bench.VISION_PROFILE[key])
        if cmd == "param show MAV_ODOM_LP":
            return "x MAV_ODOM_LP [203,1234] : %d" % self.lp
        if cmd == "mavlink status":
            self.peer += 1
            self.now += .11
            return "instance #2 received from sysid: 1 compid: 197: %d, last 8 ms ago\n(/dev/ttyS1 @921600)" % self.peer
        if cmd == "listener estimator_status_flags":
            self.now += .13
            return self.flags
        if cmd == "listener vehicle_local_position":
            return LOCAL
        if cmd == "listener vehicle_visual_odometry":
            stamp = round((self.now - 100.) * 1.e6)
            self.now += self.latency
            self.stream.visual.anchor = self.now, self.now - 100.
            return EV.replace("292659448", str(stamp)).replace("-0.0034", str(.01*(self.now-400.)))
        raise AssertionError("意外命令 " + cmd)


class Provider(unittest.TestCase):
    def setUp(self):
        self.tele = Mock()
        self.tele.fcu_status.return_value = NS(armed=False, mode="MANUAL"), 1
        self.c = Console()
        self.s = self.c.stream = m.subscribe(self.tele)
        self.s.limit = .5
        for cm in (patch.object(rospy.Time, "now", side_effect=lambda: rospy.Time(self.c.now)),
                   patch.object(m, "time", NS(monotonic=lambda: self.c.now))):
            cm.start()
            self.addCleanup(cm.stop)

    def test_real_uorb_time_and_frames(self):
        text = EV.replace("timestamp_sample: 292659448", "timestamp_sample: 292654448")
        self.assertEqual(m.read_visual(text)[0], 292654448)
        for i in range(3):
            self.s.visual.anchor = (400., 292.8)
            raw = m.read_visual(text.replace("292654448", str(292654448 + i*1000)))
            self.s._deliver(self.s.visual.sample(400., *raw))
        self.tele.set_visual_odom.assert_not_called()
        self.assertAlmostEqual(self.s.stamp, 399.856448)
        self.assertEqual((raw[1], raw[3]), ((-.0034, .0458, -.0801), (.0001, .0001, -.0001)))
        self.c.now += .36  # 接收未超时，曝光已超过 0.5s。
        self.assertIn("断供", self.s.fault)

    def test_invalid_uorb(self):
        for old, new in (("vehicle_visual_odometry", "vehicle_odometry"), ("0.003425", "0.7"),
                         ("timestamp_sample:", "missing:"), ("local_frame: 1", "local_frame: 2"),
                         ("velocity_frame: 3", "velocity_frame: 1"), ("0.9930", "nan"),
                         ("vx: 0.0001", "vx: nan"), ("q: [", "q_invalid: [")):
            with self.subTest(old=old), self.assertRaises(RuntimeError):
                m.read_visual(EV.replace(old, new))

    def test_repeat_does_not_renew_or_trip_until_deadline(self):
        stream = self.s.visual
        stamp, p, q, v = m.read_visual(EV)
        stream.anchor = 400., stamp*1.e-6 + .1
        for i in range(3):
            self.s._deliver(stream.sample(400., stamp-20000+i*10000, p, q, v))
        deadline = self.s.deadline
        for dt in (.01, .2, .39):
            self.c.now = 400. + dt
            same = m.read_visual(EV.replace("0.003425", str(dt)), stamp)
            self.s._deliver(stream.sample(self.c.now, *same))
            self.assertEqual(stream.count, 3)
            self.assertEqual(self.s.deadline, deadline)
            self.assertFalse(self.s.fault)
        self.assertEqual(self.s.count, 1)
        self.c.now += .02
        self.assertIn("断供", self.s.fault)

    def test_duplicate_cannot_hide_reset_or_changed_data(self):
        stamp, p, q, v = m.read_visual(EV)
        for bad in (EV + "\n reset_counter: 1", EV.replace("vx: 0.0001", "vx: nan"),
                    EV.replace("local_frame: 1", "local_frame: 2")):
            with self.assertRaises(RuntimeError):
                m.read_visual(bad, stamp)
        for change in ((p, q, v, 20), ((1., 1., 1.), q, v, None), (p, q, (0., 0., 0.), None)):
            stream = m.VisualStream()
            stream.anchor = 400., stamp*1.e-6 + .1
            stream.sample(400., stamp, p, q, v)
            previous = stream.last
            stream.sample(400., stamp, *change)
            self.assertIn("不一致", stream.fault)
            self.assertEqual(stream.last, previous)

    def test_frozen_stale_jump_and_reversal(self):
        for change in ("frozen", "jump", "reverse"):
            stream = m.VisualStream()
            for i in range(12):
                t = 300. + i*.1
                stream.anchor = t, t
                _, p, q, v = m.read_visual(EV)
                stamp = 299999999 if change == "reverse" and i else round(t*1.e6)
                stream.sample(t, stamp, (2., 2., 2.) if change == "jump" and i else p, q, v)
                if stream.fault:
                    break
            self.assertTrue(stream.fault, change)
        stream = m.VisualStream()
        stream.anchor = (400., 300.)
        for us in (300100000, 299600000):
            self.assertIsNone(stream.sample(400., us, p, q, v))
            self.assertIn("时钟", stream.reason)

    def test_lp_0_never_consumes_331_lp_1_requires_vision(self):
        for lp in (0, 1):
            with patch.object(m, "check_graph"):
                self.c.lp = lp
                self.s._prepare(self.c)
            for i in range(3):
                self.c.now += .035
                t = self.c.now
                self.s._callback(packet(32, struct.pack("<I", round((t-100.)*1000)), t))
                self.s._callback(odometry(t))
            self.assertEqual(self.tele.set_visual_odom.call_count, lp)
        row = self.tele.set_visual_odom.call_args.args[0]
        self.assertEqual((row.header.frame_id, row.child_frame_id), ("micovio_local", "base_link"))
        p, v = row.pose.pose.position, row.twist.twist.linear
        self.assertEqual((p.x, p.y, p.z), (2., 1., 1.))
        for actual, expected in zip((v.x, v.y, v.z), (.1, -.2, -.3)):
            self.assertAlmostEqual(actual, expected)
        self.s._callback(odometry(self.c.now, kind=8))
        self.assertIn("非视觉", self.s.fault)

    def test_height_not_fused(self):
        self.c.flags = FLAGS.replace("cs_ev_hgt: True", "cs_ev_hgt: False")
        with self.assertRaisesRegex(RuntimeError, "视觉主高"):
            self.s._prepare(self.c)

    def test_graph_conflict(self):
        master = Mock()
        for topic in ("/mavros/vision_pose/pose", "/mavlink/to", "/mavlink/from"):
            master.getSystemState.return_value = ([("/mavros/state", ["/mavros"]),
                                                   (topic, ["/flight_ctrl", "/unexpected"])], [], [])
            with patch.dict(sys.modules, rosgraph=NS(Master=lambda own: master)), self.assertRaises(RuntimeError):
                m.check_graph()

    def test_health_stall_or_rejection(self):
        self.s._uart(self.c)
        self.c.peer -= 1
        with self.assertRaisesRegex(RuntimeError, "停更"):
            self.s._uart(self.c)
        self.c.flags = FLAGS.replace("reject_yaw: False", "reject_yaw: True")
        with self.assertRaisesRegex(RuntimeError, "拒绝"):
            self.s._fusion(self.c)
        self.s.checked = self.c.now - 2.
        self.assertIn("超时", self.s.fault)

    def test_mixed_reply_and_cancelled_preflight(self):
        self.c.flags = LOCAL + "\n" + FLAGS
        with self.assertRaisesRegex(RuntimeError, "唯一"):
            self.s._fusion(self.c)
        self.c.open.side_effect = self.s.close
        with self.assertRaisesRegex(RuntimeError, "取消"):
            self.s._prepare(self.c)
        self.assertNotIn("ver all", self.c.calls)

    def feed_vision(self):
        t = self.c.now
        self.s._callback(packet(32, struct.pack("<I", round((t-100.)*1000)), t))
        self.s._callback(odometry(t, x=(t-400.)*.01))

    @contextmanager
    def preflight(self):
        # 用事件触发下一轮 ROS 图查询，避免把真实 0.5 秒轮询与虚拟采样时间混用。
        original_wait = self.s.stop.wait
        self.poll_graph = threading.Event()

        def wait(delay=None):
            if delay == .5:
                while not original_wait(.01):
                    if self.poll_graph.is_set():
                        self.poll_graph.clear()
                        break
                return self.s.stop.is_set()
            if delay not in (.015, .05):
                return original_wait(delay)
            self.c.now += delay
            self.s.checked = self.c.now
            if self.c.lp == 1:
                self.feed_vision()

        with tempfile.TemporaryDirectory() as d, patch.object(Path, "home", return_value=Path(d)), \
                patch.object(m, "PreflightConsole", return_value=self.c), patch.object(m, "check_graph") as graph, \
                patch.object(mavros_msgs.msg, "Mavlink", object, create=True), \
                patch.object(rospy, "Subscriber") as sub, patch.object(self.s.stop, "wait", side_effect=wait):
            try:
                yield sub.return_value, graph
            finally:
                self.s.close()
            self.assertFalse(self.s.worker.is_alive())
            with (Path(d) / ".cache/uav-localization.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, "控制台"):
                    m.check_source(m.subscribe(self.tele))

    def test_lp0_releases_before_return_and_never_polls_in_flight(self):
        with self.preflight() as (sub, graph):
            m.check_source(self.s)
            self.c.open.assert_called_once()
            self.c.close.assert_called_once()
            for handle in (self.c.pub, self.c.sub, sub):
                handle.unregister.assert_called_once()
            self.assertEqual(self.s.lp, 0)
            self.assertGreaterEqual(self.c.peer, 3)
            self.assertGreaterEqual(self.s.count, 17)
            self.assertLess(self.s.peak, .5)
            self.assertIsNone(self.s.deadline)
            before = list(self.c.calls)
            self.tele.fcu_status.return_value = NS(armed=True, mode="OFFBOARD"), 2
            # 超过 0.5 s 不再要求地面 uORB 样本。飞行线程只读缓存，后台仍能发现冲突。
            self.c.now += .8
            self.assertFalse(self.s.fault)
            self.feed_vision()
            self.tele.set_visual_odom.assert_not_called()
            graph.side_effect = RuntimeError("其他视觉输入")
            self.poll_graph.set()
            self.assertTrue(self.s.stop.wait(10.))
            self.assertIn("其他视觉输入", self.s.fault)
            with (Path.home() / ".cache/uav-localization.lock").open("a") as lock:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertEqual(self.c.calls, before)
        self.c.close.assert_called_once()

    def test_lp1_only_passive_vision_after_preflight(self):
        self.c.lp = 1
        with self.preflight() as (sub, _):
            m.check_source(self.s)
            self.c.close.assert_called_once()
            for handle in (self.c.pub, self.c.sub):
                handle.unregister.assert_called_once()
            sub.unregister.assert_not_called()
            self.assertEqual(self.s.lp, 1)
            before = list(self.c.calls)
            self.tele.fcu_status.return_value = NS(armed=True, mode="OFFBOARD"), 2
            count = self.tele.set_visual_odom.call_count
            self.c.now += .1
            self.feed_vision()
            self.assertEqual(self.tele.set_visual_odom.call_count, count + 1)
            self.c.now += .51
            self.assertIn("断供", self.s.fault)
        sub.unregister.assert_called_once()
        self.assertEqual(self.c.calls, before)

    def test_cleanup_failure_never_allows_flight(self):
        for name in ("close", "unregister"):
            with self.subTest(name=name):
                self.c = Console()
                self.s = self.c.stream = m.subscribe(self.tele)
                fail = self.c.close if name == "close" else self.c.sub.unregister
                fail.side_effect = RuntimeError("释放失败")
                with self.preflight() as (sub, _):
                    with self.assertRaisesRegex(RuntimeError, "释放失败"):
                        m.check_source(self.s)
                    self.c.close.assert_called_once()
                    for handle in (self.c.pub, self.c.sub, sub):
                        handle.unregister.assert_called_once()

    def test_timeout_cancels_and_releases_shell(self):
        started = threading.Event()

        def blocked():
            started.set()
            self.s.stop.wait(2.)

        self.c.open.side_effect = blocked
        with self.preflight() as (sub, _), patch.object(self.s.ready, "wait",
                                                       side_effect=lambda timeout: not started.wait(2.)):
            with self.assertRaisesRegex(RuntimeError, "超时"):
                m.check_source(self.s)
            self.assertFalse(self.s.worker.is_alive())
            self.c.close.assert_called_once()
            for handle in (self.c.pub, self.c.sub, sub):
                handle.unregister.assert_called_once()
            self.assertEqual(self.c.calls, [])

    def test_guard_before_handshake_or_any_command(self):
        with patch.object(mavros_msgs.msg, "Mavlink", object, create=True), \
                patch.object(rospy, "Subscriber"), patch.object(rospy, "Publisher"), \
                patch.object(m.bench.Console, "_send") as send:
            console = m.PreflightConsole(self.s._ground)
            self.tele.fcu_status.return_value = NS(armed=True, mode="OFFBOARD"), 2
            for cmd in ("", "ver all", "param show MAV_ODOM_LP", "listener vehicle_visual_odometry"):
                with self.assertRaisesRegex(RuntimeError, "未解锁"):
                    console.read(cmd)
            send.assert_not_called()
            self.tele.fcu_status.assert_called_once_with(preflight=True)

    def test_release_packet_sent_even_if_connection_lost(self):
        with patch.object(mavros_msgs.msg, "Mavlink", object, create=True), \
                patch.object(rospy, "Subscriber"), patch.object(rospy, "Publisher"), \
                patch.object(m.bench.Console, "_send") as send:
            console = m.PreflightConsole(self.s._ground)
            console.opened = True
            console.pub.get_num_connections.return_value = 0
            self.s.stop.set()
            with self.assertRaisesRegex(RuntimeError, "MAVROS 已断开"):
                console.close()
            send.assert_called_once_with(b"", flags=0)
            self.assertFalse(console.opened)

    def test_hung_master_does_not_block_fault_or_revive_old_graph(self):
        started = threading.Event()
        release = threading.Event()

        def blocked():
            started.set()
            release.wait(2.)

        self.s.checked = self.c.now
        with patch.object(m, "check_graph", side_effect=blocked):
            self.s.graph_worker.start()
            try:
                self.assertTrue(started.wait(2.))
                self.c.now += 1.51
                self.assertIn("单源检查超时", self.s.fault)
            finally:
                release.set()
                self.s.graph_worker.join(2.)
            self.assertFalse(self.s.graph_worker.is_alive())
            self.assertEqual(self.s.checked, 400.)
            self.assertIn("单源检查超时", self.s.fault)

    def test_slow_graph_cannot_renew_deadline(self):
        def delayed():
            self.c.now += 1.6
        with patch.object(m, "check_graph", side_effect=delayed):
            self.s._watch_graph()
        self.assertIn("单源检查超时", self.s.fault)
        self.assertIsNone(self.s.checked)

    def test_slow_ground_reads_extend_observation_without_relaxing_freshness(self):
        # 读回应答再慢一些，但取到的每次曝光仍新鲜。
        read = self.c.read
        def slow(cmd):
            if cmd == "listener vehicle_visual_odometry":
                self.c.now += .16
            return read(cmd)
        self.c.read = slow
        with self.preflight():
            m.check_source(self.s)
            self.assertEqual(self.s.count, 17)
            self.assertGreater(self.c.now - self.s.start, 4.5)
            self.assertLess(self.s.peak, self.s.limit)
            self.assertIsNone(self.s.deadline)
            self.tele.set_visual_odom.assert_not_called()

    def test_ground_read_jitter_and_one_slow_final_reply(self):
        read = self.c.read
        jitter = [False]
        def delayed(cmd):
            if cmd == "listener vehicle_visual_odometry":
                if self.s.count == 10:
                    self.c.now += .52
                    jitter[0] = True
                if self.c.peer == 3:
                    self.c.latency = .31 if not hasattr(self, "retried") else .12
                    self.retried = True
            return read(cmd)
        self.c.read = delayed
        with self.preflight():
            m.check_source(self.s)
            self.assertTrue(jitter[0])
            self.assertGreater(self.s.peak, .6)
            self.assertLessEqual(self.s.peak, m.CONSOLE_GAP_S)
            self.assertTrue(self.retried)

    def test_long_gap_restarts_window(self):
        read = self.c.read
        def gap(cmd):
            if cmd == "listener vehicle_visual_odometry" and self.s.count == 12 and not hasattr(self, "gap"):
                self.gap = self.c.now
                self.c.now += .7
            return read(cmd)
        self.c.read = gap
        with self.preflight():
            m.check_source(self.s)
            self.assertGreater(self.s.start, self.gap)
            self.assertGreaterEqual(self.c.now - self.s.start, 4.)

    def test_stale_ground_exposures_time_out(self):
        self.c.latency = .3
        with self.preflight(), self.assertRaisesRegex(RuntimeError, "过期"):
            m.check_source(self.s)
        self.assertEqual(self.s.count, 0)

    def test_late_fresh_response_cannot_extend_ground_budget(self):
        read = self.c.read
        def slow(cmd):
            if cmd == "listener vehicle_visual_odometry" and self.s.lp == 0:
                self.c.now += .52
                self.s.checked = self.c.now  # 模拟查询期间独立的单源线程仍正常
            return read(cmd)
        self.c.read = slow
        with patch.object(m, "CONSOLE_TIMEOUT_S", 12.), self.preflight(), self.assertRaisesRegex(RuntimeError, "连续"):
            m.check_source(self.s)

    def test_late_final_reply_cannot_authorize(self):
        read = self.c.read
        def slow(cmd):
            if cmd == "listener vehicle_visual_odometry" and self.c.peer == 3:
                self.c.now += 1.1
                self.s.checked = self.c.now
            return read(cmd)
        self.c.read = slow
        with self.preflight(), self.assertRaisesRegex(RuntimeError, "复查后视觉采样超时"):
            m.check_source(self.s)
        self.c.close.assert_called_once()

    def test_lp1_low_passive_rate_still_rejected(self):
        self.c.lp = 1
        feed = self.feed_vision
        self.last_sent = 0.
        def slow():
            if self.c.now - self.last_sent >= .28:
                feed()
                self.last_sent = self.c.now
        self.feed_vision = slow
        with self.preflight(), self.assertRaisesRegex(RuntimeError, "Hz"):
            m.check_source(self.s)


if __name__ == "__main__":
    unittest.main()
