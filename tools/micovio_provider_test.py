"""离线模拟 PX4 1.12.3 只读控制台、飞控开机时间与任务视觉心跳。不连接设备。"""
import fcntl
from pathlib import Path
import struct
import sys
import tempfile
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
reject_hor_pos: False
reject_yaw: False"""
LOCAL = """TOPIC: vehicle_local_position
timestamp: 292768223 (0.007311 seconds ago)
xy_valid: True
v_xy_valid: True"""


def packet(msgid, data, now):
    padded = data + bytes(-len(data) % 8)
    return NS(sysid=1, compid=1, msgid=msgid, framing_status=1, FRAMING_OK=1, len=len(data),
              payload64=struct.unpack("<%dQ" % (len(padded)//8), padded), header=NS(stamp=rospy.Time(now)))


def odometry(now, kind=2):
    data = bytearray(232)
    struct.pack_into("<Q10f", data, 0, round((now-100.)*1.e6), 1., 2., -1., 1., 0., 0., 0., .1, .2, .3)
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
        self.tele.set_visual_odom.assert_called_once()
        row = self.tele.set_visual_odom.call_args.args[0]
        self.assertAlmostEqual(row.header.stamp.to_sec(), 399.856448)
        self.assertEqual((row.header.frame_id, row.child_frame_id), ("micovio_local", "base_link"))
        p, v = row.pose.pose.position, row.twist.twist.linear
        self.assertEqual((p.x, p.y, p.z), (.0458, -.0034, .0801))
        self.assertEqual((v.x, v.y, v.z), (.0001, -.0001, .0001))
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
            self.assertIsNone(m.read_visual(EV.replace("0.003425", str(dt)), stamp))
            self.s._deliver(stream.sample(self.c.now, stamp, p, q, v))
            self.assertEqual(stream.count, 3)
            self.assertEqual(self.s.deadline, deadline)
            self.assertFalse(self.s.fault)
        self.assertEqual(self.tele.set_visual_odom.call_count, 1)
        self.c.now += .02
        self.assertIn("断供", self.s.fault)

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
        self.s._callback(odometry(self.c.now, kind=8))
        self.assertIn("非视觉", self.s.fault)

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

    def test_thread_gate_and_cleanup(self):
        # 控制台只推进虚拟时间。预检放行后暂停虚拟采样，直到主线程发出关闭请求。
        def wait(delay):
            if self.s.ready.is_set():
                return original_wait(2.)
            self.c.now += delay
        original_wait = self.s.stop.wait
        with tempfile.TemporaryDirectory() as d, patch.object(Path, "home", return_value=Path(d)), \
                patch.object(m.bench, "Console", return_value=self.c), patch.object(m, "check_graph"), \
                patch.object(mavros_msgs.msg, "Mavlink", object, create=True), \
                patch.object(rospy, "Subscriber") as sub, patch.object(self.s.stop, "wait", side_effect=wait):
            try:
                m.check_source(self.s)
            finally:
                self.s.close()
            self.assertFalse(self.s.fault)
            self.assertGreaterEqual(self.c.peer, 3)
            self.assertGreaterEqual(self.s.count, 17)
            self.assertLess(self.s.peak, .5)
            self.assertFalse(self.s.worker.is_alive())
            self.c.close.assert_called_once()
            for handle in (self.c.pub, self.c.sub, sub.return_value):
                handle.unregister.assert_called_once()
            with (Path(d) / ".cache/uav-localization.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, "控制台"):
                    m.check_source(m.subscribe(self.tele))
            self.c.open.assert_called_once()

    def test_insufficient_rate_rejected(self):
        self.c.latency = .23
        with patch.object(m, "check_graph"), patch.object(self.s.stop, "wait"):
            self.s._prepare(self.c)
            self.s.limit = .6
            with self.assertRaisesRegex(RuntimeError, "Hz"):
                self.s._monitor(self.c)


if __name__ == "__main__":
    unittest.main()
