"""离线任务接管验收。替代检测和双目测量，使用正式点选、时序、日志和引导。"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.window_seed.fpv import OperatorInterrupt, WindowTrial
from vb09.perception.window.guidance_image import GuidanceObserver
from vb09.perception.window.settings import WindowSettings


class Detector:
    def __init__(self):
        self.dead = self.missing = False
        self.resets = 0
        self.factor = 1.
        self.score = .8
        self.extra = []

    def reset(self, task_id, attempt):
        self.resets += 1
        if self.dead:
            raise RuntimeError("插件已退出")

    def detect(self, left, meta):
        if self.dead:
            raise RuntimeError("插件超时")
        boxes = [] if self.missing else [[160 - 30*self.factor, 150 - 60*self.factor,
                                         160 + 30*self.factor, 150 + 60*self.factor]]
        boxes.extend(self.extra)
        return dict(boxes=boxes, scores=[self.score]*len(boxes), items=[], inference_ms=10.)


class TakeoverTest(unittest.TestCase):
    def setUp(self):
        stub = patch.object(GuidanceObserver, "observe", side_effect=self.observe)
        stub.start()
        self.addCleanup(stub.stop)
        self.new_trial()

    def new_trial(self, **settings):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.detector = Detector()
        self.image = np.zeros((300, 320, 3), dtype=np.uint8)
        self.seq = 0
        self.overrides = {}
        self.pos_z = 0.
        self.trial = WindowTrial((320, 300, 200., 160., 150., .06), self.detector,
                                 WindowSettings(**settings), Path(folder.name) / "logs", dry_run=True)
        self.addCleanup(self.trial.__exit__, None, None, None)

    def observe(self, left, right, pose, box, quad, **kwargs):
        ray = [0., 0., 1.]
        data = dict(pose, seen=box is not None, precise=True, parallax=1., hits=6, z=8.-self.pos_z,
                    center=[0., 0., 8.], normal=[0., 0., -1.], angle=0., sigma_d=.02,
                    sigma_a=.5, ray=ray, box_ray=ray, optical=ray)
        return dict(data, **self.overrides), dict(fit_reason="test")

    def step(self, keys="", delay=0., pair=None, **extra):
        self.seq += 1
        self.detector.factor = 8. / (8. - self.pos_z)
        pose = dict(t=.2*self.seq, dt=.2, p=[0., 0., self.pos_z], yaw=0., pose_ok=True,
                    v=[0.]*3, R=np.diag([1., -1., 1.]).tolist())
        left, right = pair if pair is not None else (self.image, self.image)
        return self.trial.step(left, right, dict(pose, **extra), self.seq, delay, keys)

    def stopped(self, state):
        self.assertEqual(state["command"]["v"], [0.]*3)
        self.assertEqual(state["command"]["yaw_rate"], 0.)

    def select(self):
        for _ in range(5):
            state = self.step()
            self.stopped(state)
            if state["stage"] == "SELECT":
                break
        self.assertEqual(state["stage"], "SELECT")
        self.assertFalse(self.trial.click(160., 150., self.seq - 1))
        self.assertTrue(self.trial.click(160., 150., self.seq))

    def ready(self, delay=0.):
        self.select()
        for _ in range(5):
            state = self.step(delay=delay)
            self.stopped(state)
            if state["stage"] == "READY":
                break
        self.assertEqual(state["stage"], "READY")

    def start(self):
        self.ready()
        state = self.step("K")
        self.assertEqual(state["stage"], "PENDING")
        self.stopped(state)
        state = self.step()
        self.assertEqual(state["stage"], "APPROACH")
        self.assertGreater(state["command"]["v"][2], 0.)

    def test_simultaneous_move_and_confirm_cannot_authorize(self):
        self.ready(delay=.2)
        old = self.seq
        state = self.step("kW")
        self.assertEqual(state["stage"], "MANUAL")
        self.assertFalse(self.trial.pending)
        self.stopped(state)
        self.assertFalse(self.trial.click(160., 150., old))
        self.stopped(self.step("K"))

    def test_pending_takeover_wins_before_inference(self):
        for key in "M WASDRFQEJLX":
            with self.subTest(key=key):
                self.new_trial()
                self.ready()
                self.stopped(self.step("K"))
                with patch.object(self.detector, "detect") as detect:
                    state = self.step(key + "K")
                    detect.assert_not_called()
                self.assertEqual(state["stage"], "MANUAL")
                self.assertIsNone(state["chosen"])
                self.stopped(state)

    def test_takeover_after_plugin_failure_never_calls_plugin(self):
        self.start()
        self.detector.dead = True
        attempts = self.detector.resets
        state = self.step()
        self.assertEqual(state["stage"], "HOLD")
        self.stopped(state)
        state = self.step("M")
        self.stopped(state)
        self.assertEqual(state["stage"], "MANUAL")
        self.assertEqual(self.detector.resets, attempts)
        state = self.step("T")
        self.stopped(state)
        self.assertEqual(state["stage"], "HOLD")

    def test_takeover_during_inference_revokes_pending_approach(self):
        self.start()
        self.stopped(self.step(delay=.4))
        with patch.object(self.detector, "detect", side_effect=OperatorInterrupt):
            state = self.step()
            self.assertEqual(state["stage"], "MANUAL")
            self.assertIsNone(state["chosen"])
            self.assertFalse(self.trial.pending)
            self.stopped(state)
            self.stopped(self.step("k"))

    def test_first_arrival_requires_tighter_range_than_reverification(self):
        for tol, expected in ((.02, "APPROACH"), (.05, "DOCKED")):
            self.new_trial(arrival_tol_m=tol)
            self.start()
            self.pos_z = 3.965
            for _ in range(4):
                state = self.step()
            self.assertEqual(state["stage"], expected)
            self.pos_z = 4.
            self.assertEqual(self.step()["stage"], "DOCKED")
            self.pos_z = 3.965
            state = self.step()
            self.stopped(state)
            self.assertTrue(state["command"]["arrived"])

    def test_delayed_preconfirm_frame_and_lost_authorization(self):
        self.ready(delay=.2)
        state = self.step("K", delay=.8)
        self.assertEqual(state["stage"], "PENDING")
        self.assertLess(state["source_seq"], self.seq)
        self.stopped(state)
        for _ in range(7):
            state = self.step(delay=.8)
            self.stopped(state)
        self.assertEqual(state["stage"], "HOLD")
        self.assertEqual(state["reason"], "confirmation_expired")
        self.stopped(self.step("K"))

    def test_lost_target_latches_until_reselected(self):
        self.start()
        self.detector.missing = True
        for _ in range(7):
            state = self.step()
            self.stopped(state)
        self.assertEqual(state["stage"], "HOLD")
        self.detector.missing = False
        state = self.step("K")
        self.stopped(state)
        self.assertEqual(state["stage"], "HOLD")

    def test_expired_ready_key_is_not_buffered(self):
        self.ready()
        self.seq += 2  # 距上一次有效测量已 0.6 s，超过默认 0.45 s
        self.stopped(self.step("K"))
        state = self.step()
        self.assertEqual(state["stage"], "READY")
        self.stopped(state)

    def test_reselect_wins_over_confirmation(self):
        self.ready()
        old = self.seq
        state = self.step("CK")
        self.stopped(state)
        self.assertIsNone(state["chosen"])
        self.assertFalse(self.trial.click(160., 150., old))
        state = self.step("K")
        self.assertEqual(state["stage"], "SELECT")
        self.stopped(state)

    def test_angle_or_depth_missing_does_not_authorize(self):
        self.select()
        for missing in (dict(angle=None), dict(z=None)):
            self.overrides = dict(missing, center=None, normal=None, precise=False)
            for _ in range(4):
                state = self.step("K")
                self.stopped(state)
                self.assertEqual(state["stage"], "OBSERVE")
                self.assertEqual(state["reason"], "await_stereo_range")

    def test_pose_reset_discards_pending(self):
        self.start()
        self.stopped(self.step(delay=.4))
        state = self.step(reset_id=2)
        self.assertEqual(state["stage"], "HOLD")
        self.stopped(state)
        self.assertFalse(self.trial.pending)

    def test_short_range_even_off_axis_cannot_turn_or_resume(self):
        self.start()
        self.overrides = dict(z=2.8, center=None, normal=None, box_ray=[.4, 0., 1.])
        state = self.step()
        self.stopped(state)
        self.assertEqual(state["stage"], "HOLD")
        self.overrides = {}
        self.stopped(self.step())

    def test_invalid_stereo_is_latched_before_inference(self):
        wrong_type = self.image.astype(np.float32)
        for pair in ((None, self.image), (self.image, None), (self.image[:-1], self.image),
                     (self.image, wrong_type), (self.image, self.image[:, :, 0])):
            with self.subTest(shape=[getattr(i, "shape", None) for i in pair]):
                self.new_trial()
                self.start()
                self.stopped(self.step(delay=.4))
                self.assertTrue(self.trial.pending)
                with patch.object(self.detector, "detect") as detect:
                    state = self.step(pair=pair)
                    detect.assert_not_called()
                self.stopped(state)
                self.assertEqual(state["stage"], "HOLD")
                self.assertFalse(self.trial.pending)
                self.stopped(self.step("K"))

    def test_stale_or_unhealthy_pose_cancels_confirmation(self):
        for pose in (dict(quality=.64), dict(pose_t=0.), dict(reset=True),
                     dict(pose_ok=False), dict(R=np.eye(3).tolist()), dict(R=[[], [1]]),
                     dict(R=[[0, "bad"]]), dict(quality=float("nan"))):
            with self.subTest(pose=pose):
                self.new_trial()
                self.ready()
                self.stopped(self.step("K"))
                state = self.step(**pose)
                self.stopped(state)
                self.assertEqual(state["stage"], "HOLD")
                self.assertEqual(state["reason"], "invalid_pose")
                self.stopped(self.step("K"))

    def test_low_confidence_never_authorizes_or_commands(self):
        self.new_trial(conf=.7)
        self.ready()
        self.stopped(self.step("K"))
        self.detector.score = .005
        state = self.step()
        self.stopped(state)
        self.assertEqual(state["stage"], "PENDING")
        self.assertEqual(state["boxes"], [])
        self.assertNotEqual(state["via"], "yolo")
        self.detector.score = .8
        self.assertEqual(self.step()["stage"], "APPROACH")
        self.detector.score = .005
        state = self.step()
        self.assertNotEqual(state["via"], "yolo")
        self.stopped(state)

    def test_profile_limits_forward_yaw_and_initial_lock(self):
        self.new_trial(max_speed_mps=.15, max_yaw_dps=3., min_parallax_deg=1.5)
        self.ready()
        self.step("K")
        state = self.step()
        self.assertLessEqual(np.linalg.norm(state["command"]["v"]), .150001)
        self.assertIsNone(self.trial.mission.control.control.lock)
        self.overrides = dict(center=None, normal=None, box_ray=[.35, 0., 1.], precise=False)
        state = self.step()
        self.assertAlmostEqual(abs(state["command"]["yaw_rate"]), 3.)
        self.assertEqual(state["command"]["v"], [0.]*3)

    def test_skip_batch_rejects_repeats_and_new_patrol_needs_new_click(self):
        self.ready()
        for i in range(7):
            state = self.step("NK" if i == 0 else "K")
            self.stopped(state)
            self.assertEqual(state["stage"], "PATROL")
            self.assertEqual(state["hits"], 0)
        self.detector.missing = True
        for _ in range(8):
            self.stopped(self.step())
        self.detector.missing = False
        for _ in range(5):
            state = self.step("K")
            self.stopped(state)
        self.assertEqual(state["stage"], "SELECT")
        self.assertIsNone(state["chosen"])

    def test_space_overrides_pending_and_explicit_resume_restarts_patrol(self):
        self.ready()
        self.stopped(self.step("K"))
        state = self.step("K T")
        self.assertEqual(state["stage"], "MANUAL")
        self.stopped(state)
        self.stopped(self.step("K"))
        state = self.step("T")
        self.assertEqual(state["stage"], "PATROL")
        self.stopped(state)
        self.assertIsNone(state["chosen"])

    def test_click_only_in_stopped_unambiguous_view(self):
        for _ in range(5):
            self.stopped(self.step("K", v=[.2, 0., 0.]))
            self.assertFalse(self.trial.click(160., 150., self.seq))
        self.detector.extra = [[106, 90, 166, 210]]
        self.assertEqual(self.step()["stage"], "SELECT")
        for xy in ((148, 150), (12, 150), (-1, 0)):
            self.assertFalse(self.trial.click(*xy, self.seq))
        self.assertTrue(self.trial.click(180., 150., self.seq))
        self.assertFalse(self.trial.click(120., 150., self.seq))
        self.stopped(self.step("K"))
        state = self.step()
        self.assertEqual(state["stage"], "READY")
        self.stopped(state)

    def test_observe_mode_never_authorizes(self):
        self.new_trial(mode="observe")
        self.select()
        for _ in range(6):
            state = self.step("kK")
            self.stopped(state)
            self.assertEqual(state["stage"], "OBSERVE")
            self.assertEqual(state["reason"], "observe_only")

    def test_custom_handoff_accepts_endpoints_but_never_outside(self):
        for d in (7.79, 7.8, 8.2, 8.21):
            with self.subTest(distance=d):
                self.new_trial(handoff_min_m=7.8, handoff_max_m=8.2)
                self.overrides = dict(z=d, center=[0., 0., d])
                self.select()
                for _ in range(4):
                    state = self.step()
                    self.stopped(state)
                if 7.8 <= d <= 8.2:
                    self.assertEqual(state["stage"], "READY")
                else:
                    self.assertEqual(state["reason"], "outside_handoff")
                    for _ in range(3):
                        self.stopped(self.step("K"))
                    self.assertEqual(self.trial.mission.stage, "OBSERVE")

    def test_confirmation_rechecks_latest_distance_even_if_median_good(self):
        for d in (7.79, 8.21):
            with self.subTest(distance=d):
                self.new_trial(handoff_min_m=7.8, handoff_max_m=8.2)
                self.ready()
                self.stopped(self.step("K"))
                self.overrides = dict(z=d, center=[0., 0., d])
                state = self.step()
                self.stopped(state)
                self.assertEqual(state["stage"], "HOLD")
                self.assertEqual(state["reason"], "outside_handoff")

    def test_docked_must_reverify_new_geometry(self):
        self.start()
        self.pos_z = 4.
        for _ in range(4):
            state = self.step()
        self.assertEqual(state["stage"], "DOCKED")
        self.assertTrue(state["command"]["arrived"])
        self.overrides = dict(center=None, normal=None, z=None, precise=False)
        state = self.step()
        self.stopped(state)
        self.assertFalse(state["command"]["arrived"])


if __name__ == "__main__":
    unittest.main()
