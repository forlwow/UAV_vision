"""不连接 ROS 或飞控。用 OWL2 控制台输出格式模拟切换及失败路径。"""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import micovio as m

FLAGS = """cs_ev_pos: True
cs_ev_yaw: True
cs_ev_hgt: True
cs_baro_hgt: False
cs_rng_hgt: False
cs_gps_hgt: False
cs_ev_vel: False
reject_ver_pos: False
reject_hor_pos: False
reject_yaw: False"""
VISUAL = "x: 0\ny: 0\nz: -0.08\nvx: 0\nvy: 0\nvz: 0"
LOCAL = "xy_valid: True\nv_xy_valid: True\nz_valid: True\nv_z_valid: True\nz: -0.06\nvz: 0"


def options(**kw):
    return SimpleNamespace(**dict(dict.fromkeys(
        ("vins_guard", "planner_only", "check_only", "bench_switch", "stop_captain", "stop_stereo"), False), **kw))


def graph(nodes=()):
    pubs = [("/mavros/state", ["/mavros"]), ("/mavros/setpoint_trajectory/desired", ["/mavros"])]
    if m.VINS in nodes:
        pubs.append(("/mavros/vision_pose/pose", [m.VINS]))
    if m.CONTROL in nodes:
        pubs.append(("/mavros/setpoint_raw/local", [m.CONTROL]))
    return pubs, [], [("/status", list(nodes))]


class Bench(m.Aircraft):
    def __init__(self):
        self.console = self
        self.ros = SimpleNamespace(get_param=lambda *a: "udp", ROSException=OSError)
        self.nodes = {m.CONTROL, *m.PLANNER, "/stereo_cam", "/captain", "/sys_monitor"}
        self.runtime = 921600
        self.saved = 921600
        self.actions = []
        self.t = 100
        self.freeze = False
        self.lost = False
        self.opened = True

    def graph(self):
        return graph(self.nodes)

    def connect(self):
        if self.lost:
            raise OSError("link lost")
        self.opened = True

    def close(self):
        self.opened = False

    def ground(self):
        pass

    def idle(self):
        pass

    def reboot_once(self):
        self.actions.append("reboot")
        self.runtime = self.saved
        self.opened = False

    def read(self, cmd, **kw):
        self.t += int(not self.freeze)
        if cmd == "mavlink status":
            peer = "received from sysid: 1 compid: 197: %d, lost: 3, last 8 ms ago" % self.t
            return "instance #0 /dev/ttyS2 @921600)\ninstance #2 %s\nserial (/dev/ttyS1 @%d)" % (
                peer if self.runtime == 921600 else "", self.runtime)
        if cmd == "param status":
            return "auto save: on"
        if cmd == "param show -c":
            return "725/1546 parameters used."
        if cmd.startswith("param show "):
            key = cmd.split()[-1]
            v = {**m.VISION_PROFILE, m.BAUD: self.saved, "MAV_1_CONFIG": 101, "MAV_1_FORWARD": 0,
                 "EKF2_EV_POS_X": 0, "EKF2_EV_POS_Y": 0, "EKF2_EV_POS_Z": 0}[key]
            return "x %s %s [691,1236] : %d\n" % ("+" if v == 921600 else " ", key, v)
        if cmd == "param set SER_TEL1_BAUD 921600":
            self.actions.append(cmd)
            self.saved = 921600
            return ""
        if cmd == "param reset SER_TEL1_BAUD":
            self.actions.append(cmd)
            self.saved = 57600
            return ""
        if cmd == "listener vehicle_visual_odometry" and self.runtime == 57600:
            return "timestamp: 77 (8.2 seconds ago)"
        raw = {"listener vehicle_visual_odometry": VISUAL,
               "listener estimator_status_flags": FLAGS if self.runtime == 921600 else FLAGS.replace("True", "False"),
               "listener vehicle_local_position": LOCAL}[cmd]
        return "timestamp: %d (0.02 seconds ago)\n%s" % (self.t, raw)


class Startup(unittest.TestCase):
    def setUp(self):
        self.air = Bench()
        self.ctx = contextlib.ExitStack()
        self.addCleanup(self.ctx.close)
        self.ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.ctx.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.ctx.enter_context(patch.object(m.time, "sleep"))
        self.ctx.enter_context(patch.object(m.time, "monotonic", side_effect=range(1000)))
        self.kill = self.ctx.enter_context(patch.object(m.subprocess, "run", side_effect=self.remove))

    def remove(self, cmd, **kw):
        self.assertEqual(cmd[:2], ["rosnode", "kill"])
        self.air.nodes.difference_update(cmd[2:])

    def test_normal_twice(self):
        self.air.nodes.add(m.VINS)
        for _ in range(2):
            m.run(self.air, options())
        self.assertEqual(self.air.nodes, {"/stereo_cam", "/captain", "/sys_monitor"})
        self.kill.assert_called_once()
        self.assertFalse(self.air.actions)

    def test_planner_preserves_vision(self):
        self.air.nodes.add(m.VINS)
        m.run(self.air, options(planner_only=True))
        self.assertIn(m.VINS, self.air.nodes)
        self.assertNotIn(m.CONTROL, self.air.nodes)
        self.assertFalse(self.air.actions)

    def test_diagnostic_no_actions(self):
        m.run(self.air, options(check_only=True))
        with self.assertRaisesRegex(RuntimeError, "拒绝启动 VINS"):
            m.run(self.air, options(vins_guard=True))
        self.kill.assert_not_called()
        self.assertFalse(self.air.actions)

    def test_only_drag_bit_may_differ(self):
        for mask, marker in [(24, "x +"), (24, "x *"), (25, "x +"), (40, "x +"), (312, "x +")]:
            def read_param(console, key):
                return (mask, marker) if key == "EKF2_AID_MASK" else (m.VISION_PROFILE[key], "x +")
            with self.subTest(mask=mask, marker=marker), patch.object(m, "param", side_effect=read_param):
                if mask == 24 and marker == "x +":
                    m.check_profile(self.air)
                else:
                    with self.assertRaisesRegex(RuntimeError, "EKF2_AID_MASK"):
                        m.check_profile(self.air)

    def test_delayed_first_packet(self):
        self.air.nodes.add(m.VINS)
        with patch.object(m, "uart", side_effect=[(921600, None), (921600, (1, 250)),
                          (921600, (2, 1)), (921600, (3, 1)), (921600, (4, 1))]):
            m.run(self.air, options())
        self.kill.assert_called_once()
        self.assertFalse(self.air.actions)

    def test_cold_timeout_preserves_nodes(self):
        self.air.nodes.add(m.VINS)
        with patch.object(m, "uart", return_value=(921600, None)):
            with self.assertRaisesRegex(RuntimeError, "保留原节点"):
                m.run(self.air, options())
        self.kill.assert_not_called()
        self.assertFalse(self.air.actions)

    def test_cold_wait_stops_on_state_change(self):
        with patch.object(m, "uart", return_value=(921600, None)), \
                patch.object(self.air, "ground", side_effect=RuntimeError("mode changed")):
            with self.assertRaisesRegex(RuntimeError, "mode changed"):
                m.run(self.air, options())
        self.kill.assert_not_called()
        self.assertFalse(self.air.actions)

    def test_profile_mismatch_preserves_nodes(self):
        self.air.saved = 57600
        with self.assertRaisesRegex(RuntimeError, "SER_TEL1_BAUD"):
            m.run(self.air, options())
        self.kill.assert_not_called()
        self.assertFalse(self.air.actions)

    def test_vertical_guard(self):
        for key in ("cs_ev_hgt", "cs_baro_hgt", "cs_rng_hgt", "cs_gps_hgt", "reject_ver_pos", "cs_ev_vel"):
            d = m.fields(FLAGS)
            d[key] = "False" if d[key] == "True" else "True"
            with self.assertRaises(RuntimeError):
                m.check_fusion(d)
        for key in ("z_valid", "v_z_valid", "z", "vz"):
            with self.assertRaises(RuntimeError):
                m.check_local(dict(m.fields(LOCAL), **{key: "nan"}))

    def test_graph_blockers(self):
        for topic in ("/mavros/vision_pose/pose", "/mavros/setpoint_raw/local", "/mavros/odometry/out",
                      "/mavros/rc/override"):
            state = graph()
            state[0].append((topic, ["/other"]))
            with self.assertRaises(RuntimeError):
                m.inspect_graph(state, m.stop_list(options()))
        with self.assertRaises(RuntimeError):
            m.inspect_graph(graph(["/flight_ctrl"]))
        state = graph()
        state[1].append(("/stereo_cam/depth", ["/other"]))
        with self.assertRaises(RuntimeError):
            m.check_camera(state, m.stop_list(options(stop_stereo=True)))

    def test_no_clean_if_not_landed(self):
        with patch.object(self.air, "idle", side_effect=RuntimeError("in flight")):
            with self.assertRaises(RuntimeError):
                m.run(self.air, options())
        self.kill.assert_not_called()

    def test_refuse_stale_nan_rejection(self):
        header = "timestamp: 100 (0.01 seconds ago)\n"
        for v, f, l in [(VISUAL.replace("vx: 0", "vx: nan"), FLAGS, LOCAL),
                        (VISUAL, FLAGS.replace("False", "True"), LOCAL),
                        (VISUAL, FLAGS, LOCAL.replace("True", "False"))]:
            with self.assertRaises(RuntimeError):
                m.check_sample(header + v, header + f, header + l)
        with self.assertRaises(RuntimeError):
            m.fresh("timestamp: 100 (1.02 seconds ago)", .25)
        self.air.freeze = True
        with self.assertRaisesRegex(RuntimeError, "没有前进"):
            m.run(self.air, options(check_only=True))

    def test_stop_failure_blocks_reboot(self):
        self.kill.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "未退出"):
            m.run(self.air, options())
        self.assertFalse(self.air.actions)

    def test_default_and_decline_leave_everything(self):
        self.air.runtime = self.air.saved = 57600
        self.air.nodes.add(m.VINS)
        with self.assertRaisesRegex(RuntimeError, "57600|台架切换"):
            m.run(self.air, options())
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="NO"):
            with self.assertRaisesRegex(RuntimeError, "取消切换"):
                m.run(self.air, options(bench_switch=True))
        self.kill.assert_not_called()
        self.assertFalse(self.air.actions)

    def test_explicit_temporary_switch(self):
        self.air.runtime = self.air.saved = 57600
        self.air.nodes.add(m.VINS)
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="BENCH"):
            m.run(self.air, options(bench_switch=True, stop_stereo=True, stop_captain=True))
        self.assertEqual(self.air.actions, ["param set SER_TEL1_BAUD 921600", "reboot", "param reset SER_TEL1_BAUD"])
        self.assertEqual((self.air.runtime, self.air.saved), (921600, 57600))
        self.assertEqual(self.air.nodes, {"/sys_monitor"})

    def test_rollback_when_reboot_cancelled(self):
        self.air.nodes.clear()
        self.air.runtime = self.air.saved = 57600
        with patch.object(self.air, "idle", side_effect=[None, RuntimeError("moved"), None]):
            with self.assertRaisesRegex(RuntimeError, "moved"):
                m.temporary_switch(self.air)
        self.assertNotIn("reboot", self.air.actions)
        self.assertEqual(self.air.saved, 57600)

    def test_new_vision_input_despite_fusion_off(self):
        self.air.nodes.clear()
        self.air.runtime = self.air.saved = 57600
        read = self.air.read
        with patch.object(self.air, "read", side_effect=lambda cmd, **kw:
                          "timestamp: 100 (0.01 seconds ago)" if cmd == "listener vehicle_visual_odometry"
                          else read(cmd, **kw)):
            with self.assertRaisesRegex(RuntimeError, "视觉数据仍在更新"):
                m.temporary_switch(self.air)
        self.assertFalse(self.air.actions)

    def test_reconnect_failure_never_double_reboots(self):
        self.air.nodes.clear()
        self.air.runtime = self.air.saved = 57600
        self.air.lost = True
        with self.assertRaisesRegex(RuntimeError, "重连失败"):
            m.temporary_switch(self.air)
        self.assertEqual(self.air.actions.count("reboot"), 1)
        self.assertEqual(self.air.saved, 921600)

if __name__ == "__main__":
    unittest.main()
