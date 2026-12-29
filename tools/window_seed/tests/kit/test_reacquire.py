"""单窗暂存和重建。每步使用当帧左右图，独立检查退化状态不泄漏位置和授权。"""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from tools.window_seed.run_session import example_pair, example_rig
    from .test_session import SyncWorker, command
    from .test_temporal import identify
else:
    from run_session import example_pair, example_rig
    from test_session import SyncWorker, command
    from test_temporal import identify
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.session import WindowSession


class ReacquireTest(unittest.TestCase):
    def start(self, stable=True, recording=True, **options):
        self.worker = SyncWorker()
        if stable:
            self.worker.post = identify
        self.seq, self.wall = 0, 1.
        self.session = WindowSession(example_rig(), WindowConfig(**options), self.worker,
                                     recording=recording, clock=lambda: self.wall, localize_only=True)
        self.addCleanup(self.session.close)
        for _ in range(10):
            state = self.feed()
            if state["stage"] == "SELECT":
                self.session.action(command(state, "select", idx=1))
        self.assertEqual(state["stage"], "POSITIONED")
        self.assertEqual(state["recovery"]["anchor_id"], 1)
        self.assertGreaterEqual(state["corner_ms"], 0.)
        return state["geometry"]["position"]["anchor"]

    def feed(self, fault="", stamp=None, x=None):
        i = self.seq
        self.seq += 1
        left, right, pose = example_pair(4.5, camera_x=.03*i if x is None else x)
        if fault in ("missing", "missing_no_pose"):
            left.fill(0)
        if fault in ("few", "few_bad_pose", "few_shift"):
            right.fill(0)
        if fault == "missing_no_pose":
            pose = None
        if fault == "few_bad_pose":
            pose[1, 1] = -1.
        if fault == "few_shift":
            pose[0, 3] += .09
        if fault == "appearance":
            # 检测器仍返回同一框，但实测的角点图块反相。
            left = 255 - left
        fr = self.session.push(left, right, i, i*.1 if stamp is None else stamp, T_WC=pose)
        self.assertFalse(fr.target.valid)
        if self.session.stage == "PATROL" and self.session.recording:
            self.assertFalse(self.session.poll_recording())
        s = self.session.snapshot()
        self.assertFalse(s["approach_allowed"] or s["dock"] or "handoff" in s["actions"])
        if s["stage"] in ("REACQUIRING", "UNVERIFIED", "HOLD", "FAULT"):
            self.assertFalse(fr.cands or s["geometry"] or s["candidates"])
            self.assertNotIn("position", fr.dbg.get("window", {}))
            self.assertIsNone(s["recovery"]["anchor_id"])
            self.assertEqual(s["patrol"], "STOP")
        return s

    def test_two_misses_then_fresh_at_deadline_keep_one_immutable_anchor(self):
        old = self.start()
        hits = self.session.locator.hits
        for expected in (1, 2):
            state = self.feed("few")
            self.assertEqual(state["stage"], "UNVERIFIED")
            self.assertEqual(state["recovery"]["missed_frames"], expected)
            self.assertEqual(self.session.locator.hits, hits)
        s = self.feed()
        self.assertEqual(s["stage"], "POSITIONED")
        self.assertEqual(s["geometry"]["position"]["anchor"], old)
        self.assertEqual(s["geometry"]["position"]["anchor_id"], 1)
        self.assertEqual(s["recovery"]["event"], "reconfirmed")
        self.assertAlmostEqual(s["recovery"]["elapsed_s"], .3)
        self.assertIsNone(self.feed()["recovery"]["event"])

    def test_pending_reply_hides_previous_position_and_allows_cancellation(self):
        for action in ("reply", "cancel", "finish"):
            with self.subTest(action=action), ThreadPoolExecutor(max_workers=1) as pool:
                self.start()
                entered, release = Event(), Event()
                poll = self.worker.poll
                def delayed():
                    if release.is_set():
                        return poll()
                    entered.set()
                    return None
                self.worker.poll = delayed
                result = pool.submit(self.feed, "few")
                try:
                    self.assertTrue(entered.wait(1.))
                    state = self.session.snapshot()
                    self.assertEqual((state["stage"], state["capture_seq"]), ("VERIFY", 10))
                    self.assertFalse(state["geometry"] or state["candidates"] or state["anchor_check"])
                    self.assertIsNone(state["recovery"]["anchor_id"])
                    if action == "cancel":
                        self.session.action(command(state, action))
                    elif action == "finish":
                        self.session.finish_recording()
                finally:
                    release.set()
                expected = "UNVERIFIED" if action == "reply" else "DONE"
                self.assertEqual(result.result(timeout=1.)["stage"], expected)
                if action == "reply":
                    self.assertEqual(self.feed()["recovery"]["event"], "reconfirmed")

    def test_frame_and_time_cutoffs_are_independent(self):
        self.start()
        for _ in range(3):
            state = self.feed("few")
        self.assertEqual(state["stage"], "REACQUIRING")
        self.assertFalse(self.session.locator.position.views or self.session.locator.recent)
        self.assertEqual(self.session.locator.hits, 0)
        self.start(unverified_s=.15)
        self.assertEqual(self.feed("few")["stage"], "UNVERIFIED")
        # 超时后即使第一张图已经恢复，也只能从头积累。
        s = self.feed()
        self.assertEqual(s["stage"], "LOCATING")
        self.assertTrue(s["recovery"]["rebuilding"])
        self.assertEqual(s["geometry"]["hits"], 1)
        self.assertIsNone(s["geometry"]["position"]["anchor"])

    def test_rebuild_increments_id_and_demands_fresh_parallax(self):
        old = self.start()
        self.assertEqual(self.feed("missing")["stage"], "REACQUIRING")
        self.assertIsNone(self.session.locator.reference)
        for _ in range(7):
            s = self.feed(x=.4)
            self.assertEqual(s["stage"], "LOCATING")
            self.assertIsNone(s["geometry"]["position"]["anchor"])
        self.assertEqual(s["reason"], "low_parallax")
        s = self.feed(x=.5)
        self.assertEqual(s["stage"], "POSITIONED", s["reason"])
        self.assertEqual(s["recovery"]["event"], "rebuilt")
        self.assertEqual(s["geometry"]["position"]["anchor_id"], 2)
        self.assertGreater(s["geometry"]["position"]["anchor"]["t_cap"], old["t_cap"])

    def test_repeated_misses_and_candidate_frames_cannot_renew_deadline(self):
        self.start(reacquire_s=.5)
        for fault in ("missing", "", "few", "", "missing"):
            self.assertIn(self.feed(fault)["stage"], ("REACQUIRING", "LOCATING"))
        s = self.feed()
        self.assertEqual((s["stage"], s["reason"]), ("HOLD", "reacquire_timeout"))
        self.assertIsNone(self.session.recovery.anchor)
        self.assertEqual(self.feed()["stage"], "HOLD")

    def test_no_auto_rebuild_without_stable_id_or_after_user_pause(self):
        self.start(stable=False)
        self.assertEqual(self.feed("missing")["stage"], "HOLD")
        self.start()
        s = self.feed("few")
        self.session.action(command(s, "pause"))
        self.assertIsNone(self.session.recovery.anchor)
        self.assertIsNone(self.session.locator.position.anchor)
        self.assertEqual(self.feed()["stage"], "PAUSED")

    def test_lost_pose_or_conflicting_left_or_partial_disparity_revokes_immediately(self):
        for fault, reason in (("few_bad_pose", "bad_rotation"), ("missing_no_pose", "no_pose"),
                              ("few_shift", "anchor_projection_changed")):
            with self.subTest(fault=fault):
                self.start()
                s = self.feed(fault)
                self.assertIn(s["stage"], ("HOLD", "FAULT"))
                self.assertEqual(s["reason"], reason)
                self.assertIsNone(self.session.recovery.anchor)
        self.start()
        with patch("vb09.perception.window.stereo.match_window", return_value=[30., None, None, None]):
            s = self.feed()
        self.assertEqual((s["stage"], s["reason"]), ("HOLD", "anchor_disparity_changed"))

    def test_neighbour_id_reuse_ambiguity_boundary_and_appearance_conflict(self):
        changes = [
            lambda a: [dict(a[0], track_id=1)],
            lambda a: [dict(a[1], track_id=2)],
            lambda a: [dict(a[1], track_id=1), dict(a[1], track_id=2)],
            lambda a: [dict(a[1], track_id=1, boundary="glass")],
            lambda a: [dict(a[1], track_id=1, polygon=(np.array(a[1]["polygon"])+[12., 0.]).tolist())],
        ]
        for change in changes:
            self.start()
            self.feed("missing")
            self.worker.post = change
            self.assertEqual(self.feed()["stage"], "HOLD")
            self.assertIsNone(self.session.recovery.image)
        self.start()
        self.feed("missing")
        # 令检测器保持正常输出，仅改变测得的外观。
        left, _, _ = example_pair(4.5, camera_x=.33)
        with patch.object(self.worker, "submit", side_effect=lambda m, _: SyncWorker.submit(self.worker, m, left)):
            s = self.feed("appearance")
        self.assertEqual((s["stage"], s["reason"]), ("HOLD", "appearance_changed"))

    def test_right_miss_cannot_hide_bad_left_image_or_changed_appearance(self):
        self.start()
        left, _, _ = example_pair(4.5, camera_x=.30)
        with patch.object(self.worker, "submit", side_effect=lambda m, _: SyncWorker.submit(self.worker, m, left)):
            state = self.feed("missing")
        self.assertEqual((state["stage"], state["reason"]), ("REACQUIRING", "weak_corner"))
        self.start()
        self.assertEqual(self.feed("few")["stage"], "UNVERIFIED")
        left, _, _ = example_pair(4.5, camera_x=.33)
        with patch.object(self.worker, "submit", side_effect=lambda m, _: SyncWorker.submit(self.worker, m, left)):
            state = self.feed("appearance")
        self.assertEqual((state["stage"], state["reason"]), ("HOLD", "appearance_changed"))

    def test_wall_clock_and_capture_clock_are_not_subtracted(self):
        self.start(recording=False)
        self.assertEqual(self.feed("few")["stage"], "UNVERIFIED")
        self.wall += .31
        self.assertEqual(self.session.snapshot()["stage"], "REACQUIRING")
        self.assertIsNone(self.session.locator.position.anchor)
        self.wall += 1.
        self.assertEqual(self.session.snapshot()["reason"], "frame_timeout")

    def test_slow_reply_obeys_deadline_with_or_without_ui_polling(self):
        for poll_ui in (False, True):
            with self.subTest(poll=poll_ui):
                self.start(recording=False)
                self.wall += .1
                self.assertEqual(self.feed("few")["stage"], "UNVERIFIED")
                poll = self.worker.poll

                def delayed():
                    self.wall += .25
                    if poll_ui:
                        self.session.snapshot()
                    return poll()

                self.worker.poll = delayed
                self.wall += .1
                state = self.feed()
                self.assertEqual(state["stage"], "LOCATING")
                self.assertTrue(state["recovery"]["rebuilding"])
                self.assertEqual(state["geometry"]["hits"], 1)
                self.assertIsNone(state["geometry"]["position"]["anchor"])

    def test_clipped_corner_never_used_as_full_observation(self):
        self.start()
        def clipped(items):
            target = identify(items)[1]
            target["polygon"][0][1] = 4.
            return [target]
        self.worker.post = clipped
        s = self.feed()
        self.assertEqual((s["stage"], s["reason"]), ("REACQUIRING", "clipped"))
        self.assertFalse(self.session.locator.position.views)


if __name__ == "__main__":
    unittest.main()
