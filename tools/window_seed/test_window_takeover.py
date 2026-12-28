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
        self.show_quads = True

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
        items = [dict(boundary="frame_outer", track_id="W%d" % i, score=self.score,
                      polygon=[[a, b], [c, b], [c, d], [a, d]])
                 for i, (a, b, c, d) in enumerate(boxes)] if self.show_quads else []
        return dict(boxes=boxes, scores=[self.score]*len(boxes), items=items, inference_ms=10.)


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
        obs = dict(data, **self.overrides)
        reason = "no_quad" if quad is None else "fit" if obs.get("center") is not None else "collect"
        return obs, dict(fit_reason=reason)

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

    def test_partial_preview_blocks_delayed_complete_pair(self):
        self.start()
        self.assertTrue(self.trial.mission.control.suspend())
        first = self.step()
        self.stopped(first)
        self.assertTrue(first["evidence"]["first_vote"])
        self.assertFalse(first["evidence"]["pair_confirmed"])
        detect = self.trial._detect

        def fragment(*args):
            result, frame, eligible = detect(*args)
            frame.update(partial_review=True, disp=[4.]*4,
                         right_quad=(np.asarray(frame["raw_quad"]) - [4., 0.]).tolist())
            return result, frame, eligible

        with patch.object(self.trial, "_detect", side_effect=fragment):
            waiting = self.step(delay=.8)
        self.stopped(waiting)
        self.assertIsNone(waiting["source_seq"])
        self.assertEqual(self.trial.mission.control.first_match_at, first["t"])
        self.assertFalse(waiting["evidence"]["first_vote"])
        # 当前局部帧不应直接清空原票，也不应允许之前的完整包完成第二票。
        self.stopped(self.step(delay=.2))
        with patch.object(self.trial, "_detect", side_effect=fragment):
            state = self.step(delay=.2)
        self.stopped(state)
        self.assertEqual(state["source_seq"], self.seq - 1)
        info = state["evidence"]
        self.assertTrue(info["preview_partial"] and info["rechecking"])
        self.assertFalse(info["source_partial"] or info["pair_confirmed"] or info["motion_requested"])
        self.assertFalse(info["lock_updated"] or info["arrival_votes"])

    def test_coarse_motion_cannot_use_old_frame_after_disparity_conflict(self):
        self.overrides.update(center=None, normal=None, precise=False)
        self.ready()
        self.stopped(self.step("K"))
        self.stopped(self.step())
        self.assertGreater(self.step()["command"]["v"][2], 0.)
        self.assertIsNone(self.trial.mission.control.control.identity)
        self.step(delay=.2)
        detect = self.trial._detect

        def inconsistent(*args):
            result, frame, eligible = detect(*args)
            frame.update(fit_reason="disparity_conflict")
            return result, frame, eligible

        with patch.object(self.trial, "_detect", side_effect=inconsistent):
            state = self.step(delay=.2)
        self.assertEqual(state["source_seq"], self.seq - 1)
        self.stopped(state)
        self.assertFalse(state["evidence"]["motion_requested"])

    def test_pending_current_ambiguity_vetoes_delayed_start(self):
        self.ready(delay=.2)
        self.stopped(self.step("k", delay=.2))
        self.stopped(self.step(delay=.2))
        self.detector.extra = [[132, 90, 192, 210]]
        state = self.step(delay=.2)
        self.assertEqual((state["via"], state["source_via"]), ("ambiguous", "yolo"))
        self.assertEqual((state["stage"], state["reason"]), ("PENDING", "await_pane"))
        self.stopped(state)
        self.detector.extra = []
        state = self.step(delay=.2)
        self.assertEqual(state["stage"], "HOLD")
        self.stopped(state)

    def test_lost_ambiguous_frame_still_invalidates_older_pending_evidence(self):
        self.ready()
        self.stopped(self.step("k"))
        self.stopped(self.step(delay=.4))
        previous = self.seq
        self.detector.extra = [[132, 90, 192, 210]]
        self.stopped(self.step(delay=.8))
        self.detector.extra = []
        state = self.step(delay=.2)
        self.assertEqual(state["source_seq"], previous)
        self.assertEqual(state["stage"], "PENDING")
        self.assertFalse(self.trial.mission.ranges)
        self.stopped(state)
        self.stopped(self.step(delay=.2))
        self.assertEqual(self.step(delay=.2)["stage"], "APPROACH")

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

    def test_same_tick_late_pane_only_keeps_identity_when_newest_is_missing(self):
        self.start()
        mission = self.trial.mission
        lock = mission.control.control.lock
        # 前三拍超时，第四拍中的四角与第五拍的缺测一同在第六拍抵达。
        self.detector.missing = True
        for _ in range(3):
            self.stopped(self.step(delay=.8))
        self.detector.missing = False
        older = self.step(delay=.4)
        self.detector.missing = True
        self.stopped(self.step(delay=.2))
        state = self.step(delay=.2)
        self.stopped(state)
        self.assertEqual((state["source_seq"], state["source_via"]), (older["seq"]+1, "lost"))
        self.assertEqual(state["auxiliary_seqs"], [older["seq"]])
        self.assertEqual(mission.last_seen, older["t"])
        self.assertIs(mission.control.control.lock, lock)
        self.assertEqual(state["stage"], "APPROACH")
        self.detector.missing = False
        self.assertGreater(self.step()["command"]["v"][2], 0.)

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
        self.stopped(self.step())  # 原窗横向跳变 2.8 m，不能追随。
        self.overrides = dict(center=None, normal=None, precise=False)
        state = self.step(yaw=-20.)  # 原窗不动，机头有偏差。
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

    def test_tentative_needs_current_single_pane_and_new_confirmation(self):
        self.detector.show_quads = False
        self.select()
        for _ in range(2):
            state = self.step("K")
            self.assertEqual((state["stage"], state["via"]), ("OBSERVE", "tentative"))
            self.stopped(state)
        self.detector.show_quads = True
        for _ in range(2):
            state = self.step()
            self.stopped(state)
        self.assertEqual(state["stage"], "READY")
        self.assertIsNone(self.trial.mission.confirmed)

    def test_click_snapshot_preserves_pane_inside_merged_box(self):
        self.detector.extra = [[50, 85, 255, 215], [133, 95, 169, 207]]
        actual_detect = self.detector.detect

        def single(*args):
            raw = actual_detect(*args)
            raw["items"] = raw["items"][:1]
            raw["scores"] = [.1, .7, .95]
            return raw

        with patch.object(self.detector, "detect", side_effect=single):
            for _ in range(5):
                state = self.step()
            self.assertEqual(len(state["panes"]), 1)
            state["panes"][0]["raw_quad"][0][0] = 0
            self.assertTrue(self.trial.click(144, 150, self.seq))
            self.assertEqual(self.trial.chosen, 1)
            state = self.step()
            self.assertEqual(state["box"], [130., 90., 190., 210.])
            self.assertEqual(state["track"], "W0")
            self.stopped(state)

    def test_hidden_multi_pane_box_cannot_be_selected_in_the_gaps(self):
        self.detector.extra = [[5, 75, 315, 225]]
        original = self.detector.detect

        def merged(*args):
            result = original(*args)
            return dict(result, items=result["items"][:1])

        with patch.object(self.detector, "detect", side_effect=merged):
            for _ in range(5):
                state = self.step()
            self.assertEqual(len(state["panes"]), 1)
            self.assertFalse(self.trial.click(288, 145, self.seq))
            self.assertTrue(self.trial.click(162, 145, self.seq))

    def test_ready_needs_both_delivered_and_displayed_pane(self):
        self.ready(delay=.2)
        self.detector.extra = [[132, 90, 192, 210]]
        state = self.step(delay=.2)
        self.assertEqual((state["via"], state["source_via"]), ("ambiguous", "yolo"))
        self.assertEqual(state["stage"], "OBSERVE")
        self.detector.extra = []
        state = self.step("k", delay=.2)
        self.assertEqual((state["via"], state["source_via"]), ("yolo", "ambiguous"))
        self.assertEqual(state["stage"], "OBSERVE")
        self.assertIsNone(self.trial.mission.confirmed)
        self.stopped(state)

    def test_competing_quads_stop_and_recover_after_two_delivered_frames(self):
        self.start()
        self.detector.extra = [[132, 90, 192, 210]]
        self.stopped(self.step(delay=.2))
        one = self.step(delay=.2)
        self.assertEqual(one["reason"], "ambiguous_wait")
        self.detector.extra = []
        for expected in ("ambiguous_wait", "recheck_once"):
            state = self.step(delay=.2)
            self.assertEqual(state["reason"], expected)
            self.stopped(state)
        self.assertGreater(self.step(delay=.2)["command"]["v"][2], 0.)
        self.detector.extra = [[132, 90, 192, 210]]
        for _ in range(3):
            state = self.step()
            self.stopped(state)
        self.assertEqual(state["stage"], "HOLD")
        self.detector.extra = []
        self.assertEqual(self.step("k")["stage"], "HOLD")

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

    def test_rejected_observation_breaks_arrival_streak(self):
        for bad, reason in ((dict(z=31.), "invalid_depth"),
                            (dict(box_ray=[0., 0., 0.]), "invalid_exposure")):
            with self.subTest(reason=reason):
                self.new_trial()
                self.start()
                self.pos_z = 4.
                for _ in range(2):
                    self.assertEqual(self.step()["stage"], "APPROACH")
                self.overrides = bad
                rejected = self.step()
                self.stopped(rejected)
                self.assertEqual(rejected["reason"], reason)
                self.overrides = {}
                for _ in range(2):
                    self.assertEqual(self.step()["stage"], "APPROACH")
                self.assertEqual(self.step()["stage"], "DOCKED")

    def dock(self):
        self.start()
        self.pos_z = 4.
        for _ in range(4):
            state = self.step()
        self.assertEqual(state["stage"], "DOCKED")
        self.stopped(state)

    def test_hover_deadband_start_stop_and_sign_change(self):
        self.dock()
        for offset in (.038, -.03, .039, .07, .01):
            self.pos_z = 4. - offset
            self.stopped(self.step())
        self.pos_z = 3.91
        self.stopped(self.step())
        for _ in range(3):
            state = self.step()
        self.assertEqual(state["stage"], "DOCKED")
        self.assertEqual(state["reason"], "hover_correct")
        self.assertFalse(state["command"]["arrived"])
        self.assertGreater(state["command"]["v"][2], 0.)
        self.pos_z = 3.97
        self.assertGreater(self.step()["command"]["v"][2], 0.)
        self.pos_z = 3.985
        self.stopped(self.step())
        self.pos_z = 4.12
        for _ in range(5):
            state = self.step()
        self.assertLess(state["command"]["v"][2], 0.)
        self.pos_z = 3.9
        self.stopped(self.step())

    def test_hover_corrects_axes_independently_and_respects_global_limits(self):
        self.new_trial(max_speed_mps=.05, max_yaw_dps=1.)
        self.dock()
        for _ in range(6):
            state = self.step(p=[-.09, .08, 4.], yaw=3.)
        cmd = state["command"]
        self.assertEqual(cmd["hover_axes"], [False, True, True, True])
        self.assertGreater(cmd["v"][0], 0.)
        self.assertLess(cmd["v"][1], 0.)
        self.assertEqual(cmd["v"][2], 0.)
        self.assertAlmostEqual(np.linalg.norm(cmd["v"]), .05)
        self.assertEqual(cmd["yaw_rate"], -1.)
        self.stopped(self.step())

    def test_hover_drops_stale_frames_and_honours_takeover(self):
        self.dock()
        self.overrides = dict(precise=False, parallax=.1)
        self.pos_z = 3.89
        for _ in range(4):
            state = self.step()
        self.assertEqual(state["reason"], "hover_correct")
        self.assertAlmostEqual(np.linalg.norm(state["command"]["v"]), .10)
        for _ in range(3):
            state = self.step(delay=.8)
            self.stopped(state)
            self.assertFalse(state["command"]["arrived"])
        self.stopped(self.step())
        for _ in range(3):
            state = self.step()
        self.assertEqual(state["reason"], "hover_correct")
        self.stopped(self.step("M"))
        for _ in range(4):
            state = self.step("K")
            self.assertEqual(state["stage"], "MANUAL")
            self.stopped(state)

    def test_hover_cannot_renew_expired_lock_on_low_parallax(self):
        self.dock()
        self.pos_z = 3.9
        self.overrides = dict(center=None, normal=None, precise=False)
        for _ in range(11):
            self.stopped(self.step())
        self.overrides = dict(precise=False, parallax=.1)
        for _ in range(3):
            self.stopped(self.step())
        self.assertIsNone(self.trial.mission.control.control.lock)
        self.overrides.clear()
        self.stopped(self.step())
        self.assertEqual(self.step()["reason"], "hover_correct")

    def test_hover_checks_braking_margin_before_waiting_for_fit(self):
        self.dock()
        self.pos_z = 4.45
        self.overrides = dict(center=None, normal=None, precise=False)
        state = self.step(v=[0., 0., .8])
        self.assertEqual(state["reason"], "braking_margin")
        self.assertEqual(state["stage"], "HOLD")
        self.stopped(state)
        self.overrides.clear()
        for _ in range(3):
            self.stopped(self.step())

    def test_hover_cannot_fly_on_old_lock_or_coarse_ray(self):
        self.dock()
        self.pos_z = 3.905
        for _ in range(3):
            state = self.step()
        self.assertEqual(state["reason"], "hover_correct")
        for data in (dict(z=None), dict(center=None, normal=None, precise=False),
                     dict(box_ray=[.35, 0., 1.])):
            self.overrides = data
            state = self.step()
            self.stopped(state)
            self.assertFalse(state["command"]["arrived"])
        state = self.step(reset=True)
        self.assertEqual(state["stage"], "HOLD")
        self.stopped(state)
        self.stopped(self.step())

    def test_hover_safety_fault_latches(self):
        self.dock()
        self.pos_z = 3.9
        for _ in range(4):
            state = self.step()
        self.assertEqual(state["reason"], "hover_correct")
        self.overrides = dict(z=2.9)
        state = self.step()
        self.assertEqual(state["reason"], "short_range")
        self.assertEqual(state["stage"], "HOLD")
        self.stopped(state)
        self.overrides.clear()
        self.stopped(self.step())

    def test_unsafe_preview_vetoes_older_safe_handoff_packet(self):
        self.ready()
        self.assertEqual(self.step("K")["stage"], "PENDING")
        self.assertEqual(self.step(delay=.2)["stage"], "PENDING")
        self.overrides = dict(z=2.9)
        state = self.step(delay=.8)
        self.assertEqual(state["source_seq"], self.seq - 1)
        self.assertEqual(state["stage"], "HOLD")
        self.assertEqual(state["reason"], "short_range")
        self.stopped(state)

    def test_unsafe_preview_cannot_disappear_with_a_dropped_packet(self):
        self.dock()
        self.overrides = dict(z=2.9)
        state = self.step(delay=.8)
        self.assertIsNone(state["source_seq"])
        self.assertEqual(state["stage"], "HOLD")
        self.assertEqual(state["reason"], "short_range")
        self.stopped(state)
        self.overrides = {}
        for _ in range(4):
            self.stopped(self.step(delay=.8))
        self.assertFalse(self.trial.mission.landmark.valid)

    def test_range_preview_prevents_delayed_start(self):
        self.ready()
        self.stopped(self.step("K"))
        self.stopped(self.step(delay=.2))
        self.overrides = dict(z=9.5, center=None, normal=None)
        state = self.step(delay=.8)
        self.assertEqual((state["source_seq"], state["stage"]), (self.seq-1, "PENDING"))
        self.stopped(state)

    def test_current_contradiction_stops_earlier_motion_packets(self):
        for docked in (False, True):
            with self.subTest(docked=docked):
                self.new_trial()
                if docked:
                    self.dock()
                else:
                    self.start()
                p = [.08 if docked else 0., 0., self.pos_z]
                for _ in range(6):
                    previous = self.step(p=p)
                self.assertGreater(np.linalg.norm(previous["command"]["v"]), 0.)
                self.step(delay=.2, p=p)
                self.overrides = dict(center=[.20, 0., 8.])
                state = self.step(delay=.8, p=p)
                self.assertEqual(state["source_seq"], self.seq-1)
                self.stopped(state)

    def test_conflict_at_arrival_vetoes_gap_until_newer_exposure(self):
        for change in (dict(z=4.6, center=None, normal=None), dict(center=[.20, 0., 8.]),
                       dict(normal=[.08716, 0., -.9962])):
            with self.subTest(change=change):
                self.new_trial()
                self.start()
                for j in range(1, 51):
                    self.pos_z = .08*j
                    self.step(v=[0., 0., .4])
                # 留 1 cm 误差，让引导器到位前计算出非零速度。任务层仍须原子地
                # 同步首停并归零，不能在旧包否决后残留内层 DOCKED、外层 APPROACH。
                self.pos_z = 3.99
                for _ in range(3):
                    self.assertEqual(self.step(delay=.2)["stage"], "APPROACH")
                self.overrides = change
                state = self.step(delay=.8)
                self.assertEqual((state["source_seq"], state["stage"]), (self.seq-1, "DOCKED"))
                self.stopped(state)
                self.assertTrue(self.trial.mission.control.control.docked)
                self.assertTrue(self.trial.mission.landmark.trusted())
                self.overrides = {}
                gap = self.step(delay=.8, p=[.06, 0., 4.])
                self.assertIsNone(gap["source_seq"])
                self.stopped(gap)
                for _ in range(3):
                    self.step()
                self.assertEqual(self.step(delay=.8, p=[.06, 0., 4.])["reason"], "landmark_hold")

    def test_one_minute_feedback_with_drift_and_delayed_observations(self):
        # 小型确定性闭环。模拟观测与位姿，同一漂移同时改变机位和当帧窗位。
        self.dock()
        offset = np.zeros(4)
        servo = np.zeros(4)
        wind = np.array([.004, -.003, -.003, .045])
        corrected = np.zeros(4, dtype=bool)
        for i in range(300):
            t = .2 * i
            drift = t * np.array([-.002, .004, .001])
            pose = offset[:3] + [0., 0., 4.] + drift
            center = np.array([0., 0., 8.]) + drift
            c, s = np.cos(np.radians(offset[3])), np.sin(np.radians(offset[3]))
            rot = np.array([[c, 0., s], [0., -1., 0.], [-s, 0., c]])
            ray = center - pose
            self.overrides = dict(center=center.tolist(), z=float(ray @ rot[:, 2]),
                                  box_ray=ray.tolist(), ray=ray.tolist(), optical=rot[:, 2].tolist(),
                                  precise=False, parallax=.1)
            lag = ([.2, .4, .2, .2, .4] * 3 + [.2, .4, .2, .2, .8])[i % 20]
            state = self.step(delay=lag, p=pose.tolist(), v=servo[:3].tolist(),
                              yaw=float(offset[3]), R=rot.tolist())
            self.assertEqual(state["stage"], "DOCKED")
            cmd = state["command"]
            if state["source_seq"] is None:
                self.stopped(state)
            corrected |= np.abs([*cmd["v"], cmd["yaw_rate"]]) > 1.e-6
            servo += .55 * (np.array([*cmd["v"], cmd["yaw_rate"]]) - servo)
            offset += .2 * (wind + servo)
            self.assertLess(np.max(np.abs(offset[:3])), .10)
            self.assertLess(abs(offset[3]), 1.5)
        self.assertTrue(corrected.all())
        self.assertTrue(np.all(abs(60. * wind) > [.10, .10, .10, 1.5]))


if __name__ == "__main__":
    unittest.main()
