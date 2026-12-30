"""手持入口离线回归。只用内存帧、模拟检测和本地套接字。"""
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import window_handheld as hh
from tools.window_far import CACHE, LongRange, load_tracker
from tools.window_handheld_ui import matches, point, render
from tools.window_seed.tests.mission.test_window_takeover import Detector
from vb09.perception.window.guidance_image import GuidanceObserver


def observe(left, right, pose, box, quad, **kwargs):
    ray = [0., 0., 1.]
    obs = dict(pose, seen=True, precise=True, parallax=1., hits=6, z=8.-pose["p"][2],
               center=[0., 0., 8.], normal=[0., 0., -1.], angle=0., sigma_d=.02,
               sigma_a=.5, ray=ray, box_ray=ray, optical=ray)
    return obs, dict(fit_reason="fit", quad=quad, disp=[6., None, 6.1, 6.2])


class HandheldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.frame = np.zeros((540, 960, 3), np.uint8)
        self.rig = SimpleNamespace(size=(960, 540), f=840., cx=160., cy=150., B=.06)
        self.preview = hh.Preview(self.rig, Detector(), Path(self.tmp.name))
        self.addCleanup(self.preview.reset)

    def step(self, i, distance=8., speed=0.):
        pose = dict(t=.2*i, dt=.2, p=[0., 0., 8.-distance], yaw=0., pose_ok=True, v=[0., 0., speed],
                    R=np.diag([1., -1., 1.]).tolist())
        return self.preview.step(self.frame, self.frame, pose, i)

    def test_click_approach_reset_and_gap(self):
        with patch.object(GuidanceObserver, "observe", side_effect=observe):
            stages = []
            for i in range(1, 12):
                state = self.step(i)
                self.assertNotIn("command", state)
                stages.append(state["stage"])
                if state["stage"] == "SELECT":
                    self.assertFalse(self.preview.click(160, 150, i-1))
                    self.assertTrue(self.preview.click(160, 150, i))
            self.assertIn("READY", stages)
            self.assertIn("PENDING", stages)
            self.assertIn("APPROACH", stages)
            self.assertEqual([m[0] for m in matches(state)], [0, 2, 3])
            self.assertEqual(render(self.frame, self.frame, state).shape, (662, 1368, 3))
            log = self.preview.trial.log.root
            self.assertTrue(json.loads((log/"run.json").read_text())["dry_run"])
            stale = self.step(16)
            self.assertTrue(stale["gap"])
            self.assertFalse(stale["lock_valid"])
            self.assertIsNone(stale["chosen"])
            with self.assertRaises(ValueError):
                self.step(16)
            self.preview.reset()
            self.assertFalse(self.preview.click(160, 150, 16))

    @patch.object(GuidanceObserver, "observe", side_effect=observe)
    def test_far_to_near_stays_on_same_pane(self, _observe):
        self.assertEqual(hh.CFG.handoff_max_m, 10.)
        self.assertEqual(hh.PREVIEW_CFG.handoff_max_m, 15.)
        for i in range(1, 5):
            state = self.step(i, 12.)
            if state["stage"] == "SELECT":
                self.assertTrue(self.preview.click(160, 150, i))
                break
        chosen = None
        for n in range(1, 3):
            state = self.step(i+n, 12.)
            self.assertEqual(state["far_hits"], n)
            self.assertEqual(state["simulate"], n == 2)
            self.assertTrue(state["far"])
            self.assertNotIn("command", state)
            chosen = chosen or state["chosen"]
            self.assertEqual(state["chosen"], chosen)
            render(self.frame, self.frame, state)
        self.assertEqual(self.step(i+3, 12.)["stage"], "PENDING")
        for n in range(4, 29):
            d = 12. - (n-4)*.10
            self.preview.worker.factor = 12./d
            state = self.step(i+n, d)
            self.assertEqual(state["stage"], "APPROACH", state["reason"])
            self.assertEqual(state["chosen"], chosen)
            self.assertEqual(state["far"], d > 10.)
            self.assertNotIn("command", state)

    @patch.object(GuidanceObserver, "observe", side_effect=observe)
    def test_far_review_rejects_over_range_and_drops_bad_frames(self, _observe):
        for distance in (15.1, 12.):
            self.preview.reset()
            for i in range(1, 10):
                state = self.step(i, distance)
                if state["stage"] == "SELECT":
                    self.preview.click(160, 150, i)
                    break
            for n in range(1, 6 if distance > 15. else 2):
                state = self.step(i+n, distance)
                self.assertFalse(state["simulate"])
                self.assertEqual(state["far_hits"], 0 if distance > 15. else n)
            self.preview.worker.missing = True
            lost = self.step(i+n+1, distance)
            self.assertFalse(lost["simulate"])
            self.assertEqual(lost["far_hits"], 0)
            self.preview.worker.missing = False
            self.assertFalse(self.step(i+n+2, distance)["simulate"])

    def test_long_review_needs_strong_unique_current_pane(self):
        tracker = Mock(lost=False, box=np.array([130., 90., 190., 210.]))
        tracker.window_width_px.return_value = 60.
        tracker.update.return_value = (True, "high")
        far = self.preview.long_range = LongRange(lambda box: tracker, 1.5, self.rig.f)
        for i in range(1, 5):
            state = self.step(i)
        self.assertEqual(state["long"]["status"], "select")
        self.assertFalse(self.preview.click(160, 150, 3))
        self.assertTrue(self.preview.click(160, 150, 4))
        for i in (5, 6):
            self.assertEqual(self.step(i)["long"]["status"], "lock")
        self.assertAlmostEqual(self.preview.state["long"]["approx_m"], 21.)
        self.preview.request = True
        self.assertEqual(self.step(7, speed=.5)["long"]["status"], "steady")
        tracker.update.return_value = (False, "coast")
        self.preview.request = True
        coast = self.step(8)
        self.assertEqual(coast["long"]["status"], "coast")
        self.assertIsNone(coast["long"]["approx_m"])
        self.assertEqual(render(self.frame, self.frame, coast).shape, (662, 1368, 3))
        tracker.update.return_value = (True, "low")
        self.preview.worker.score = .1
        self.assertEqual(self.step(9)["long"]["status"], "weak")
        self.preview.worker.score = .8
        tracker.update.return_value = (True, "high")
        self.preview.worker.extra = [[133., 91., 193., 211.]]
        self.assertEqual(self.step(10)["long"]["status"], "weak")
        self.preview.worker.extra = []
        for i in (11, 12):
            self.preview.request = True
            state = self.step(i)
        self.assertEqual(state["long"]["status"], "handoff")
        self.assertTrue(far.done)
        self.assertNotIn("long", self.step(13))
        self.assertTrue(self.step(18)["gap"])
        self.assertIsNone(far.track)

    def test_group_needs_click_inside_current_track(self):
        far = LongRange(Mock(), 1.5, self.rig.f)
        far.track = Mock()
        trial = Mock(snapshot=({}, {"t": 1.}))
        outer = [40., 40., 160., 140.]
        state = dict(t=1., seq=5, stage="SELECT", long=dict(status="pane", box=outer, high=[]),
                     panes=[dict(box=[40, 40, 100, 140]), dict(box=[100, 40, 160, 140])])
        self.assertEqual(far._bind(trial, state, outer), "pane")
        trial.click.assert_not_called()
        trial.preview_click.return_value = dict(raw_quad=[[0, 0]]*4, box=[40, 40, 100, 140])
        self.assertFalse(far.select(trial, state, 190, 85, 5))
        self.assertTrue(far.select(trial, state, 72, 85, 5))
        trial.click.assert_called_once_with(72, 85, 5)

    def test_long_loss_requires_reselection(self):
        tracker = Mock(lost=False, box=np.array([130., 90., 190., 210.]))
        tracker.update.return_value = (False, "coast")
        self.preview.long_range = LongRange(lambda box: tracker, 1.5, self.rig.f)
        for i in range(1, 5):
            self.step(i)
        self.assertTrue(self.preview.click(160, 150, 4))
        for i in range(5, 11):
            state = self.step(i)
        self.assertEqual(state["long"]["status"], "lost")
        tracker.update.return_value = (True, "high")
        self.assertEqual(self.step(11)["long"]["status"], "lost")
        self.assertFalse(self.preview.click(160, 150, 11))

    @unittest.skipUnless((CACHE/"tracker_adv.py").is_file(), "需先准备巡检组 AdvTracker")
    @patch.object(GuidanceObserver, "observe", side_effect=observe)
    def test_full_50_to_4_one_click(self, _observe):
        # 真实 AdvTracker、选窗、双目交接和抵近状态机。检测框、窗面和位姿为合成输入。
        class Pane(Detector):
            def detect(self, left, meta):
                w = self.width
                a, b, c, d = 160-w/2, 150-.60*w, 160+w/2, 150+.60*w
                item = dict(boundary="frame_outer", track_id="W0", score=.8,
                            polygon=[[a,b], [c,b], [c,d], [a,d]])
                return dict(boxes=[[a,b,c,d]], scores=[.8], items=[item], inference_ms=1.)
        worker = self.preview.worker = Pane()
        self.preview.long_range = LongRange(load_tracker(), .72, self.rig.f)
        path = [50.]*6 + [50.-.2*i for i in range(1,191)] + [12.]*8
        path += [12.-.1*i for i in range(1,81)] + [4.]*20
        stages = []
        for i, d in enumerate(path, 1):
            worker.width = self.rig.f*.72/d
            speed = 0. if i == 1 else (path[i-2]-d)/.2
            state = self.step(i, d, speed)
            phase = state.get("long", {}).get("status", state["stage"])
            if i == 4:
                self.assertTrue(self.preview.click(160, 150, i))
            if phase == "handoff":
                self.assertEqual(d, 12.)
                self.assertFalse(speed)
            self.assertNotIn("command", state)
            if not stages or stages[-1] != phase:
                stages.append(phase)
        self.assertEqual(stages, ["PATROL", "BRAKE", "select", "lock", "steady", "handoff",
                                  "OBSERVE", "READY", "PENDING", "APPROACH", "DOCKED"])

    def test_frame_boundary_and_missing_matches(self):
        self.assertEqual(point(959, 587), (959, 539))
        for xy in ((960, 80), (-1, 80), (30, 588), (30, 47)):
            self.assertIsNone(point(*xy))
        self.assertEqual(matches(dict(quad=[[80, 80]]*4, disp=[None, -1, float("nan"), 90])), [])

    def test_air_only_subscribes_to_pose(self):
        # 极小 ROS 接口，无 Publisher、ServiceProxy、参数写入或飞行节点。
        ros = SimpleNamespace(init_node=Mock(), get_param=Mock(return_value=False),
                              is_shutdown=lambda: True, Subscriber=Mock())
        bridge = SimpleNamespace(rospy=ros, NewCam=Mock(), PoseBuffer=Mock(), PoseStamped=object,
                                 make_T_BC=Mock())
        params = dict.fromkeys(("cam_pitch_deg", "cam_roll_deg", "cam_yaw_deg", "cam_x", "cam_y", "cam_z"), 0.)
        with patch.dict(sys.modules, vision_bridge=bridge, run_vision=SimpleNamespace(CAM=params)), \
                patch.object(hh.socket, "create_server") as server, patch.object(hh.threading, "Thread"):
            hh.air(self.rig)
        server.assert_called_once_with(("127.0.0.1", 5568))
        ros.Subscriber.assert_called_once_with("/mavros/local_position/pose", object,
                                               bridge.PoseBuffer.return_value.add, queue_size=10)

    def test_ground_half_closes_before_display(self):
        left, right = self.frame, 255-self.frame
        def serve(sock):
            hh.handshake(sock)
            # 握手之后对端只能读。即使本地开始抵近，也不能回传点击、授权或速度。
            self.assertEqual(sock.recv(1), b"")
            hh.send_pair(sock, 42, {"t": 1.}, left, right)
        def display(frames, preview):
            meta, data = frames.take()
            self.assertEqual(meta["seq"], 42)
            a, b = hh.decode_pair(data)
            self.assertLess(a.mean(), 1.)
            self.assertGreater(b.mean(), 254.)
        a, b = socket.socketpair()
        with a, b, ThreadPoolExecutor(1) as pool, patch.object(hh, "InspectionWorker"), \
                patch.object(hh.socket, "create_connection", return_value=b), \
                patch.object(hh.cv2, "destroyAllWindows"), patch.object(hh, "show", side_effect=display):
            task = pool.submit(serve, a)
            hh.ground(self.rig, Path("unused"))
            task.result(timeout=5)

    def test_reject_flight_or_mismatched_handshake(self):
        for kind in ("hello", "handheld"):
            a, b = socket.socketpair()
            with a, b:
                hh.send(a, dict(kind=kind, version="old"))
                with self.assertRaises(ValueError):
                    hh.handshake(b)


if __name__ == "__main__":
    unittest.main()
