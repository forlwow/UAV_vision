"""窗户实飞入口的离线回归。仅加载 sim/stubs 和进程内套接字，不启动 ROS。"""
import json
import math
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim/stubs"), str(ROOT)]
import cv2
import numpy as np
import rospy

import window_live as live
from tools.window_seed.fpv_ui import render
from vb09.flight import config as C, preflight, runner
from vb09.flight.ctx import F
from vb09.flight.micovio import VisualStream
from vb09.flight.mission import MissionCtx
from vb09.flight.steps.base import StepBack, StepFail
from vb09.flight.steps.window import WindowStep
from vb09.flight.window_link import Link, WindowJog, WindowJudge, acceptable, target
from vb09.perception.window.guidance_link import LIVE_OBSERVATION, Approach


def row(**values):
    return dict(dict(version="v", seq=1, t=10., live=True, sim=False, bridge="b"*32,
                     epoch="", grant="", stage="READY", reason="", plane_m=8.,
                     v=[.1, .1, .1], yaw_rate=3.), **values)


class Permissions(unittest.TestCase):
    def test_first_landed_message_wait_is_bounded_and_ground_only(self):
        state = NS(armed=False, mode="MANUAL")
        with patch.object(F, "tele", Mock()) as tele, patch.object(preflight.time, "sleep") as sleep:
            tele.fcu_status.side_effect = [(state, None), (state, 1), (state, 1)]
            self.assertTrue(preflight._ready_for_source_check())
            tele.fcu_status.assert_called_with(preflight=True)
            sleep.assert_called_once()
            sleep.reset_mock()
            for bad in ((state, 2), (None, None), (NS(armed=True), None), (NS(armed=False, mode="OFFBOARD"), None)):
                tele.fcu_status.side_effect = [bad]
                self.assertFalse(preflight._ready_for_source_check())
            sleep.assert_not_called()
            tele.fcu_status.side_effect = [(state, None)]
            with patch.object(preflight.time, "monotonic", side_effect=[0., 3.]):
                self.assertFalse(preflight._ready_for_source_check())


    def test_plugin_smoke_requires_explicit_offline_ground(self):
        argv = ["window_live.py", "ground", "--plugin", __file__]
        with patch.object(live, "InspectionWorker") as create, patch.object(live, "ground") as ground, \
                patch.object(live, "air") as air:
            with patch.object(sys, "argv", argv + ["--dry-run"]):
                live.main()
            for args in (argv + ["--live"], ["window_live.py", "air", "--dry-run"]):
                with patch.object(sys, "argv", args + ["--check-plugin"]), self.assertRaises(SystemExit):
                    live.main()
            create.assert_not_called()
            with patch.object(sys, "argv", argv + ["--dry-run", "--check-plugin"]):
                live.main()
            create.return_value.__enter__.return_value.detect.assert_called_once()
            ground.assert_not_called()
            air.assert_not_called()

    def test_profile_requires_pair_and_protections(self):
        base = [sys.executable, "stage14_mission.py", "--sites-dir", "config", "--dry-run", "--json"]
        site = ["--site", "window_4m"]
        for args, ok in [(site, False), (["--window-live", "check"], False),
                         (site + ["--window-live", "check", "--micovio"], True),
                         (site + ["--window-live", "drive"], True),
                         (site + ["--window-live", "drive", "--window-live", "check"], False)] + [
                             (site + ["--window-live", "drive", "--set", k], False)
                             for k in ("GATE_DOCK_D_STOP=3", "GATE_MANUAL_START=False",
                                       "GATE_ABORT_TO_MANUAL=False", "VISION_LOST_ENABLE=False",
                                       "GATE_ALLOW_SIM_DRIVE=True")]:
            proc = subprocess.run(base + args, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(proc.returncode == 0, ok, (args, proc.stderr))
            self.assertEqual(json.loads(proc.stdout)["ok"], ok)

    def test_check_has_no_arm_mode_setpoint_or_threads_for_control(self):
        with patch.object(F, "site_report", {"window_live": "check"}), patch.object(F, "window", None), \
                patch.object(F, "tele", Mock()), patch.object(F, "gate_in", Mock()), \
                patch.object(runner, "single_instance_guard"), patch.object(runner, "init_log_dir"), \
                patch.object(runner, "configure_terminal_output"), patch.object(runner, "publish_config"), \
                patch.object(runner, "start_ground_clearance", return_value=None), \
                patch.object(runner, "print_config_summary"), patch.object(runner, "preflight", return_value=True), \
                patch.object(runner.signal, "signal"), patch.object(runner.threading, "Thread") as thread, \
                patch.object(rospy, "ServiceProxy") as services, patch.object(rospy, "Publisher") as pubs, \
                patch.object(rospy, "Subscriber"), patch("vb09.flight.window_link.bench", return_value=0) as bench:
            self.assertEqual(runner.main(), 0)
            self.assertEqual([c.kwargs["target"] for c in thread.call_args_list], [runner.telemetry_loop])
            bench.assert_called_once()
            services.return_value.assert_not_called()
            pubs.return_value.publish.assert_not_called()

    def test_reject_old_sim_bad_or_fast(self):
        self.assertIsNone(WindowJudge(C).judge({}, 0, ())[0])
        with self.assertRaises(ValueError):
            Approach(dry_run=LIVE_OBSERVATION, blind_target_m=1.)
        for delta in (dict(sim=True), dict(live=False), dict(version="old"), dict(t=9.54), dict(t=10.1),
                      dict(yaw_rate=math.nan), dict(v=[.3, .1, 0]), dict(plane_m=math.inf)):
            self.assertFalse(acceptable(row(**delta), "v", 10.))

    def test_authority_is_bound_to_attempt_and_new_exposure(self):
        link = Link("v", Mock())
        link.reset(True)
        first = row(epoch=link.epoch)
        link.receive(json.dumps(first), 10.)
        link.operator(10., {"k"}, 1)
        self.assertFalse(link.grant)
        link.operator(10.1, {"enter"}, 1)
        self.assertTrue(link.grant)
        self.assertIsNone(link.fresh(10.1))
        for seq, t in [(2, 10.09), (3, 10.12)]:
            link.receive(json.dumps(row(seq=seq, t=t, epoch=link.epoch, grant=link.grant)), 10.2)
            self.assertEqual(bool(link.fresh(10.2)), seq == 3)
        self.assertIsNone(link.fresh(10.58))
        link.receive(json.dumps(first), 10.2)
        self.assertIsNone(link.fresh(10.2))
        link.reset(True)
        self.assertNotEqual(first["epoch"], link.epoch)
        self.assertFalse(link.grant)

    def test_reconnect_cannot_take_over_previous_attempt(self):
        link = Link("v", Mock())
        link.reset(True)
        link.receive(json.dumps(row(epoch=link.epoch)), 10.)
        link.operator(10., {"k", "enter"}, 2)
        self.assertTrue(link.grant)
        replay = row(bridge="a"*32, t=10.1, seq=2, epoch=link.epoch, grant=link.grant)
        link.receive(json.dumps(replay), 10.1)
        self.assertIsNone(link.fresh(10.1))
        self.assertEqual(link.bridge, "b"*32)
        link.reset(True)
        link.receive(json.dumps(dict(replay, epoch=link.epoch, grant="")), 10.1)
        self.assertIsNone(link.fresh(10.1))

    def test_enu_yaw_and_leash(self):
        state = live.sample(np.eye(4), np.eye(3), 1., None)
        self.assertEqual(np.linalg.det(state["R"]), -1.)
        origin = (0., 0., 0.)
        p, yaw = target(origin, 0., row(v=[.1, .2, -.1]), .05, origin, 0.)
        np.testing.assert_allclose(p, [.005, -.005, .01])
        self.assertLess(yaw, 0)
        with self.assertRaises(ValueError):
            target(origin, 0., row(), .1, (1., 0., 0.), 0.)

    def test_keyboard_grant_order(self):
        from vb09.flight.devices import KeyReader
        for keys, expected in (("k\n", True), ("\nk", False), ("kk\n", False)):
            link = Link("v", Mock())
            link.reset(True)
            link.receive(json.dumps(row(epoch=link.epoch)), 10.)
            reader = KeyReader.__new__(KeyReader)
            reader.fd, reader._review_line, reader._pending_controls = 5, None, set()
            reader._select = Mock()
            reader._select.select.side_effect = [([5],)] * len(keys) + [([],)]
            with patch.object(F, "window", link), patch("os.read", side_effect=[k.encode() for k in keys]):
                _, flags, _, count = reader.poll()
            link.operator(10., flags, count)
            self.assertEqual(bool(link.grant), expected)

    def test_keyboard_overrides_authorization(self):
        for move in (" ", "a", "r", "e", None):
            flags = {"k", "enter"}
            if move is None:
                flags.add("m")
            ctx = NS(keys=Mock(poll=lambda: (move, flags, False, 3)), back_ok=True, seg="window")
            with self.assertRaises(StepBack):
                MissionCtx._poll_operator(ctx, False)

    def test_flight_motion_brake_and_revoke(self):
        link = Link("v", Mock())
        ctx = Mock(origin=(0., 0., 0.), flags=set(), nkeys=0)
        current = (0., 0., 1.5)
        ctx.pos.return_value = current
        times = iter(range(8))
        def tick():
            i = next(times)
            if i == 6:
                raise StepBack("M")
            ctx.flags, ctx.nkeys = ({"k", "enter"}, 2) if i == 1 else (set(), 0)
            stamp = 10. + i * .05
            now.return_value = rospy.Time(stamp)
            link.receive(json.dumps(row(seq=i, t=stamp, epoch=link.epoch, grant=link.grant,
                                        stage="READY" if i < 2 else "APPROACH", sim=i >= 4)), stamp)
            return .05
        ctx.tick.side_effect = tick
        with patch.object(F, "window", link), patch.object(F, "tele", Mock(yaw_measured=lambda: 0.)), \
                patch.object(rospy.Time, "now") as now, self.assertRaises(StepBack):
            WindowStep().run(ctx, None)
        poses = [c.args[0] for c in ctx.hold.call_args_list]
        self.assertEqual(poses[:3], [current]*3)
        self.assertGreater(poses[3][0], 0.)
        self.assertEqual(poses[-3:], [current]*3)
        self.assertFalse(link.epoch or link.grant)

    def test_timeout_does_not_repeat_forever(self):
        ctx = Mock(origin=(0., 0., 0.))
        link = Link("v", Mock())
        with patch.object(F, "window", link), patch.object(F, "tele", Mock(yaw_measured=lambda: 0.)), \
                patch("time.monotonic", side_effect=[1., 1.1, 2.4]), self.assertRaisesRegex(StepFail, "超时"):
            WindowStep().run(ctx, None)
        self.assertFalse(link.epoch)


class RemoteKeyboard(unittest.TestCase):
    def read(self, chars, window=True):
        from vb09.flight.devices import KeyReader
        reader = KeyReader.__new__(KeyReader)
        reader.fd, reader._review_line, reader._pending_controls = 5, None, set()
        reader._select = Mock()
        reader._select.select.side_effect = [([5],)] * len(chars) + [([],)]
        with patch.object(F, "window", window), patch("os.read", side_effect=[k.encode() for k in chars]):
            return reader.poll()

    def test_keys_are_isolated_and_cannot_mask_takeover(self):
        self.assertEqual(self.read("P,./", False), (None, set(), False, 4))
        self.assertEqual(self.read("P,./"), (None, set("p/"), False, 4))
        self.assertEqual(self.read("a,/MLXJ"), ("a", set("/mlxj"), False, 7))
        self.assertEqual(self.read("., "), (" ", set(","), False, 3))
        self.assertEqual(self.read("IBOHU[]67890!@#$%^&*()")[1], set())
        self.assertEqual(self.read("WAD")[0], "d")

    def test_forward_diagonals_and_slew(self):
        jog = WindowJog()
        self.assertEqual(jog.update(0., {","}, None, 1, True, .05), (None, None))
        self.assertEqual(jog.update(0., {"p"}, None, 1, False, .05), (None, None))
        self.assertEqual(jog.update(0., {"p"}, None, 1, True, .05), ((0., 0.), "start"))
        last = (0., 0.)
        now = 0.
        for key, side in (("/", 0), (",", 1), (".", -1), ("/", 0)):
            for _ in range(10):
                now += .05
                v, event = jog.update(now, {key}, None, 1, True, .05)
                self.assertIsNone(event)
                self.assertLessEqual(math.hypot(*v), C.TELEOP_XY_SPEED + 1.e-8)
                self.assertLessEqual(math.dist(v, last), C.TELEOP_XY_SPEED * .05 / C.WINDOW_JOG_RAMP_S + 1.e-8)
                last = v
            self.assertGreater(v[0], 0.)
            self.assertAlmostEqual(v[1], side * v[0])
            self.assertAlmostEqual(math.hypot(*v), C.TELEOP_XY_SPEED)

    def test_stop_and_no_resume_from_stale_ssh(self):
        for keys, gap, fresh in (("m/", .05, True), (" /", .05, True), ("w.", .05, True),
                                 ("t", .05, True), ("/", .05, False), ("/", .31, True),
                                 ("", .31, True), ("m,", .05, True)):
            jog = WindowJog()
            jog.update(1., {"p", "/"}, None, 2, True, .05)
            move, flags, _, n = self.read(keys)
            self.assertEqual(jog.update(1. + gap, flags, move, n, fresh, .05), ((0., 0.), "stop"))
            self.assertEqual(jog.update(1.4, {","}, None, 1, True, .05), (None, None))

    def test_deadline_includes_pause_and_repeated_p(self):
        jog = WindowJog()
        self.assertEqual(jog.handoff(5.), 305.)
        jog.update(5., {"p"}, None, 1, True, .05)
        jog.update(5.1, set(), " ", 1, True, .05)
        jog.update(304.9, {"p", "/"}, None, 2, True, .05)
        self.assertEqual(jog.handoff(304.95), 305.)
        self.assertEqual(jog.update(305., {"/"}, None, 1, True, .05)[1], "timeout")

    def test_bench_preview_does_not_publish_flight_commands(self):
        from vb09.flight.window_link import bench
        link = Link("v", Mock())
        tele = Mock()
        tele.fcu_status.return_value = NS(armed=False, mode="MANUAL"), 1
        tele.navigation_estimate.return_value = NS(reset_count=3)
        batches = [self.read(chars) for chars in ("p", ",", " ", "t", "j")]
        with patch.object(F, "tele", tele), patch.object(F, "window", link), \
                patch.object(F, "site_report", {"patrol_reset_count": 3}), \
                patch.object(F, "setpoint", Mock()) as sp, patch.object(link, "fresh", return_value=row()), \
                patch("vb09.flight.devices.KeyReader") as reader, patch.object(rospy, "sleep"), \
                patch.object(rospy, "is_shutdown", return_value=False), \
                patch.object(rospy, "loginfo_throttle", create=True) as log, \
                patch("time.monotonic", side_effect=[1., 1.05, 1.10, 1.15, 1.20]):
            reader.return_value.__enter__.return_value.poll.side_effect = batches
            self.assertEqual(bench(), 0)
        self.assertFalse(sp.mock_calls)
        self.assertTrue(any("前/左速度建议" in c.args[1] for c in log.call_args_list))
        self.assertTrue(any(json.loads(c.args[0])["epoch"] for c in link.publish.call_args_list))
        self.assertFalse(link.epoch)

    def test_direct_t_uses_whole_budget(self):
        link = Link("v", Mock())
        ctx = Mock(origin=(0., 0., 0.), flags=set(), nkeys=0)
        ctx.pos.return_value = (0., 0., 1.5)
        with patch.object(F, "window", link), patch.object(F, "tele", Mock(yaw_measured=lambda: 0.)), \
                patch.object(link, "fresh", return_value=row(stage="SELECT")), \
                patch("time.monotonic", side_effect=[10., 190., 309.9, 310.]), \
                self.assertRaisesRegex(StepFail, "窗户任务超时"):
            WindowStep().run(ctx, None)
        self.assertEqual(ctx.tick.call_count, 3)

    def test_manual_to_window_shared_deadline_and_yaw(self):
        # 机头朝北时，左前方是 ENU 西北。手动打断后，残留自动键不能重新启动。
        link = Link("v", Mock())
        ctx = Mock(patrol=False, _manual_paused=False, _patrol_step=None, laser_ref=None,
                   yaw_sp=math.pi/2, t_log=100., origin=(0., 0., 0.), flags=set(), move=None,
                   nkeys=0, laser_pause_s=0.)
        ctx.pos.return_value = (0., 0., 1.5)
        clock = [10.]
        inputs = iter(["p", ",", ",", " /", ".", "t"])
        def tick():
            clock[0] += .05
            ctx.move, ctx.flags, _, ctx.nkeys = self.read(next(inputs))
            return .05
        ctx.tick.side_effect = tick
        with patch.object(F, "window", link), patch.object(F, "height", None), \
                patch.object(F, "setpoint", Mock()), patch.object(F, "INITIAL_X", 0.), \
                patch.object(F, "INITIAL_Y", 0.), patch.object(link, "fresh", return_value=row()), \
                patch.object(C, "TELEOP_XY_MAX", 8., create=True), patch.object(C, "GATE_PRE_VEL_LIM", 1.2, create=True), \
                patch.object(C, "TELEOP_DZ_MIN", .8, create=True), patch.object(C, "TELEOP_DZ_MAX", 2.2, create=True), \
                patch("vb09.flight.mission.set_phase"), patch("time.monotonic", side_effect=lambda: clock[0]), \
                patch.object(rospy.Time, "now", side_effect=lambda: rospy.Time(clock[0])):
            self.assertEqual(MissionCtx.manual(ctx), "start")
            self.assertAlmostEqual(link.task_deadline, 310.05)
            targets = [c.args for c in ctx.move_sp.call_args_list]
            self.assertLess(targets[2][1], 0)
            self.assertGreater(targets[2][2], 0)
            self.assertTrue(all(t[0][2] == 1.5 for t in targets))
            self.assertEqual(targets[-2:], [((0., 0., 1.5), 0., 0.)] * 2)
            clock[0] = 310.05
            ctx.tick.side_effect = None
            ctx.tick.return_value = .05
            with patch.object(F, "tele", Mock(yaw_measured=lambda: 0.)), \
                    self.assertRaisesRegex(StepFail, "窗户任务超时"):
                WindowStep().run(ctx, None)
            self.assertIsNone(link.task_deadline)
            self.assertFalse(link.epoch or link.grant)


def mav(msgid, data):
    padded = data + bytes(-len(data) % 8)
    return NS(sysid=1, compid=1, msgid=msgid, framing_status=1, FRAMING_OK=1, len=len(data),
              payload64=struct.unpack("<%dQ" % (len(padded)//8), padded))


def vision(t, kind=2, z=-1.):
    data = bytearray(232)
    struct.pack_into("<Q10f", data, 0, round(t*1.e6), 1., 2., z, 1., 0., 0., 0., .1, .2, .3)
    data[228:] = bytes([20, 12, 0, kind])
    return mav(331, data)


class Mico(unittest.TestCase):
    def setUp(self):
        self.s = VisualStream()
        self.s.feed(mav(32, struct.pack("<I", 5000)), 10.)

    def test_only_advancing_raw_exposures(self):
        self.assertIsNone(self.s.feed(vision(5., 8), 10.))
        for i in range(3):
            out = self.s.feed(vision(5.+i*.03), 10.+i*.03)
        stamp, p, q, v = out
        self.assertAlmostEqual(stamp, 10.06)
        self.assertEqual(p, (2., 1., 1.))
        np.testing.assert_allclose(q, (0., 0., 2**-.5, 2**-.5))
        np.testing.assert_allclose(v, (.1, -.2, -.3))
        self.assertIsNone(self.s.feed(vision(5.06), 10.1))
        self.assertIsNone(self.s.feed(vision(5.12, 8), 10.12))
        self.assertTrue(self.s.fault)
        self.assertIsNone(self.s.feed(vision(5.14), 10.14))

    def test_delayed_nan_jump(self):
        self.assertIsNone(self.s.feed(vision(4.), 10.))
        self.assertEqual(self.s.count, 0)
        self.s.feed(vision(5.), 10.)
        self.s.feed(vision(5.05, z=-3.), 10.05)
        self.assertTrue(self.s.fault)
        self.setUp()
        self.s.feed(vision(5., z=math.nan), 10.)
        self.assertTrue(self.s.fault)


class Transport(unittest.TestCase):
    def test_only_detection_and_click_cross_socket(self):
        a, b = socket.socketpair()
        a.settimeout(2.)
        b.settimeout(2.)
        worker = Mock()
        worker.detect.return_value = dict(boxes=[[400, 150, 520, 340]], scores=[.98], items=[])
        image = np.zeros((540, 960, 3), np.uint8)
        cv2.rectangle(image, (400, 150), (520, 340), (255, 255, 255), 3)
        rig = NS(size=(960, 540), f=840., cx=450., cy=260., B=.06)
        def display(left, state):
            self.assertEqual(render(left, state).shape, (662, 960, 3))
            return ([450, 260] if state["stage"] == "SELECT" else None), False
        with tempfile.TemporaryDirectory() as tmp, a, b, ThreadPoolExecutor(1) as pool:
            s = live.Session(a, "v", rig, Path(tmp))
            key, stages = None, []
            for seq in range(6):
                t = 10. + seq*.2
                s.on_control(NS(data=json.dumps(dict(version="v", bridge=s.bridge, epoch="a"*32,
                                                      grant="", granted_at=0., t=t))))
                future = pool.submit(live.ground_frame, b, worker, key, display)
                r = s.process(image, image, live.sample(np.eye(4), np.eye(3), t, None), seq, lambda: t)
                key = future.result(timeout=3)
                stages.append(r["stage"])
                self.assertFalse(any(r["v"]) or r["yaw_rate"])
            self.assertIn("SELECT", stages)
            self.assertIn("OBSERVE", stages)
            s.interrupt()
            self.assertIn("a"*32, s.retired)
            self.assertFalse(s.grant)


if __name__ == "__main__":
    unittest.main()
