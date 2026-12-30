"""到位后用冻结窗位等待独立复核，禁止以旧速度、时钟或预测续锁。"""
import unittest

from tools.window_seed.tests.mission import test_window_relock as relock


class DockedRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.camera = relock.WindowRelockTest()
        self.camera.setUp()
        self.h = self.camera.h

    def test_weak_evidence_does_not_count_as_three_contradictions_or_renew(self):
        h = self.h
        h.dock(hover_recovery_s=1.6)
        active = h.host.control
        frozen = active.control.dock_reference
        last = h.host.last_seen
        for source in ("ambiguous", "lost", "flow", "ambiguous", "yolo", None, "lost", "ambiguous"):
            h.stopped(h.tick(source, reason="current_view_conflict" if source == "yolo" else "no_quad"))
            self.assertEqual(h.host.stage, "DOCKED")
            self.assertIs(active.control.lock, frozen)
            self.assertEqual(h.host.last_seen, last)
        h.stopped(h.tick("ambiguous"), "recheck_timeout")
        self.assertEqual(h.host.stage, "HOLD")
        self.assertIsNone(h.host.control)

    def test_docked_repeated_geometric_contradiction_still_latches(self):
        h = self.h
        h.dock()
        for _ in range(2):
            h.stopped(h.tick(reason="stereo_line_conflict"), "ambiguous_wait")
        h.stopped(h.tick(reason="slant_conflict"), "ambiguous_target")
        self.assertEqual(h.host.stage, "HOLD")

    def test_first_verified_box_can_back_the_next_stereo_vote_only_briefly(self):
        h = self.h
        h.dock()
        seen = h.host.last_seen
        active = h.host.control
        original = active.control.lock
        h.stopped(h.tick("ambiguous"))
        for _ in range(5):
            h.stopped(h.tick(None))
        h.stopped(self.camera.stereo(via="yolo", stereo_only=False, lag=.2), "recheck_once")
        self.assertEqual(h.host.last_seen, seen)
        self.assertIs(active.control.lock, original)
        support = h.host.last_supported
        self.assertAlmostEqual(support, seen+1.2)
        h.stopped(self.camera.stereo(lag=.2))
        self.assertFalse(active.rechecking)
        self.assertIsNot(active.control.lock, original)
        self.assertIs(active.control.dock_reference, original)
        for _ in range(4):
            self.camera.stereo(lag=.2)
        last = active.control.lock
        h.stopped(self.camera.stereo(lag=.2))
        self.assertEqual(h.host.last_supported, support)
        self.assertIs(active.control.lock, last)

    def test_missing_peer_cannot_enable_stereo_vote(self):
        h = self.h
        h.dock()
        active = h.host.control
        last = h.host.last_supported
        h.stopped(h.tick("ambiguous"))
        for _ in range(5):
            h.stopped(h.tick(None))
        h.stopped(self.camera.stereo(via="yolo", stereo_only=False, right_quad=None), "recheck_once")
        h.stopped(self.camera.stereo())
        self.assertTrue(active.rechecking)
        self.assertEqual(h.host.last_supported, last)
        self.assertEqual(h.host.last_seen, last)

    def test_long_gap_requires_two_new_precise_fits_after_expiry(self):
        h = self.h
        h.dock()
        active = h.host.control
        original = active.control.dock_reference
        last = h.host.last_seen
        h.stopped(h.tick("ambiguous"))
        for _ in range(8):
            h.stopped(h.tick(None))
        h.stopped(h.tick(), "recheck_once")
        h.stopped(h.tick(), "recheck_once")  # 精锁已过 2 s，上一拍的票作废
        self.assertIsNone(active.control.lock)
        self.assertEqual(h.host.last_seen, last)
        h.stopped(h.tick(seq=h.i))
        self.assertIsNone(active.control.lock)
        h.stopped(h.tick())
        self.assertFalse(active.rechecking)
        self.assertTrue(active.control.lock_valid(h.i*.2))
        self.assertIs(active.control.dock_reference, original)

    def test_in_flight_pair_captured_before_expiry_cannot_restore_or_renew(self):
        for gap in ("ambiguous", "empty", "collect"):
            with self.subTest(gap=gap):
                h = self.h
                h.dock()
                active = h.host.control
                deadline = active.control.lock[0] + 2.
                for i in range(10):
                    if gap == "collect":
                        h.stopped(h.tick(reason="collect", center=None, normal=None, precise=False))
                    else:
                        h.stopped(h.tick("ambiguous" if not i and gap == "ambiguous" else None))
                seen = h.host.last_seen
                for stamp in (deadline-.2, deadline):
                    h.stopped(h.tick(stamp=stamp))
                    self.assertIsNone(active.control.lock)
                    self.assertIsNone(active.first_match)
                    self.assertIsNone(active.control.relock_vote)
                    self.assertEqual(h.host.last_seen, seen)
                h.stopped(h.tick())
                self.assertIsNone(active.control.lock)
                h.stopped(h.tick())
                self.assertTrue(active.control.lock_valid(h.i*.2))

    def test_auxiliary_captured_in_time_but_delivered_after_expiry_cannot_refresh(self):
        # 同一张辅助精解在控制时刻仍有锁时可以补身份时钟。若在刚过期这拍
        # 送达，即使 lock 对象尚未移除，也不能借旧曝光把 last_seen 往后移。
        for count in (8, 9):
            h = self.h
            h.dock()
            active = h.host.control
            for _ in range(count):
                h.stopped(h.tick(reason="collect", center=None, normal=None, precise=False))
            seen = h.host.last_seen
            h.stopped(h.tick(None))
            self.assertIsNotNone(active.control.lock)
            earlier = h.older(precise=True, center=[0., 0., 8.], normal=[0., 0., -1.],
                              sigma_d=.02, sigma_a=.5, parallax=1., hits=6)
            earlier["fit_reason"] = "fit"
            h.stopped(h.tick("lost", auxiliary=(earlier,)))
            expected = seen if count == 9 else earlier["t"]
            self.assertEqual((h.host.last_seen, h.host.last_identity), (expected, expected))
            self.assertEqual(active.control.relocking, count == 9)
            self.assertIsNone(active.control.relock_vote)

    def test_in_flight_conflict_after_expiry_still_vetoes(self):
        h = self.h
        h.dock()
        deadline = h.host.control.control.lock[0] + 2.
        for _ in range(10):
            h.stopped(h.tick(None))
        h.stopped(h.tick(stamp=deadline, center=[.2, 0., 8.]), "lock_conflict")
        self.assertEqual(h.host.stage, "HOLD")

    def test_unobserved_gap_cannot_resume_on_the_first_fit(self):
        h = self.h
        h.dock()
        active = h.host.control
        original = active.control.lock
        for _ in range(6):
            h.stopped(h.tick(None))
        h.stopped(h.tick(), "recheck_once")
        self.assertIs(active.control.lock, original)
        h.stopped(h.tick())
        self.assertFalse(active.rechecking)
        self.assertIsNot(active.control.lock, original)

    def test_ongoing_health_and_clearance_guards_apply_without_packets(self):
        h = self.h
        for change, reason in ((dict(v=[0., 0., 1.6]), "braking_margin"),
                               (dict(p=[0., 0., 5.1]), "safety_distance"),
                               (dict(quality=.5), "invalid_pose"), (dict(reset=True), "invalid_pose")):
            h.dock()
            h.stopped(h.tick(None, pose=change), reason)
            self.assertIsNone(h.host.control)
        h.dock()
        for _ in range(11):
            h.stopped(h.tick("ambiguous"))
        h.stopped(h.tick(key="m"), "operator_takeover")
        self.assertEqual(h.host.stage, "MANUAL")

    def test_small_consistent_steps_cannot_drag_the_original_pane_forever(self):
        h = self.h
        h.dock()
        original = h.host.control.control.dock_reference
        for index in range(1, 11):
            dx = .05*index
            h.tick(center=[dx, 0., 8.], pose=dict(p=[dx, 0., 4.]))
            self.assertIs(h.host.control.control.dock_reference, original)
            self.assertEqual(h.host.stage, "DOCKED")
        h.stopped(h.tick(center=[.55, 0., 8.], pose=dict(p=[.55, 0., 4.])), "lock_conflict")
        self.assertEqual(h.host.stage, "HOLD")


if __name__ == "__main__":
    unittest.main()
