"""离线单窗定位的权限边界，均由合成传感与像素记录驱动。"""
import unittest

import numpy as np

from tools.window_seed.tests.mission import test_pane_recheck as harness


class WindowRelockTest(unittest.TestCase):
    def setUp(self):
        self.h = harness.PaneRecheckTest()

    def no_plane(self, count):
        for _ in range(count):
            self.h.stopped(self.h.tick(reason="collect", center=None, normal=None, precise=False))

    def stereo(self, *, lag=0., visible=True, observation=None, **overrides):
        h = self.h
        h.i += 1
        t = h.i * .2
        pose = dict(t=t, pose_ok=True, p=[0., 0., h.z], v=[0.]*3, dt=.2, yaw=0.,
                    R=np.diag([1., -1., 1.]).tolist())
        ray = [0., 0., 1.]
        obs = dict(pose, seen=True, center=[0., 0., 8.], normal=[0., 0., -1.],
                   ray=ray, box_ray=ray, optical=ray, z=8.-h.z, parallax=1., hits=6,
                   sigma_d=.02, sigma_a=.5, precise=True)
        left = np.array([[100, 100], [180, 100], [180, 210], [100, 210]])
        frame = dict(seq=h.i, t=t, obs=obs, fit_reason="fit", via="stereo",
                     raw_quad=left.tolist(), right_quad=(left-[6, 0]).tolist(), disp=[6.]*4,
                     stereo_only=True, followed_edges=True, corner_source="stereo_lines")
        frame["t"] = obs["t"] = t - lag
        obs.update(observation or {})
        frame.update(overrides)
        return h.host.update(pose, frame, visible_pane=visible)

    def approach_gap(self, count):
        h = self.h
        h.start()
        self.stereo(via="yolo", stereo_only=False)
        for _ in range(count):
            h.stopped(h.tick(None))
        self.assertEqual(h.host.stage, "APPROACH")
        self.assertTrue(h.host.control.rechecking)
        return h.host.control

    def test_approach_cannot_relock_from_images_captured_before_or_at_expiry(self):
        h = self.h
        for lag in (.41, .40):
            with self.subTest(lag=lag):
                link = self.approach_gap(9)
                guide = link.control
                old, seen = guide.identity, h.host.last_seen
                packet = dict(via="yolo", stereo_only=False, lag=lag)
                # 第 2.0 s 原锁仍有效。之后两张分别在 1.79/1.99 或 1.8/2.0 s 拍摄。
                h.stopped(self.stereo(**packet), "recheck_once")
                self.assertIs(guide.lock, old)
                for _ in range(2):
                    h.stopped(self.stereo(**packet))
                    self.assertIsNone(guide.lock)
                    self.assertIsNone(link.first_capture)
                    self.assertIsNone(guide.relock_vote)
                    self.assertIs(guide.identity, old)
                    self.assertEqual((h.host.last_seen, h.host.last_identity), (seen, seen))
                h.stopped(self.stereo(**packet), "recheck_once")
                self.assertGreater(link.first_capture, old[0] + 2.)
                self.assertIsNone(guide.lock)
                cmd = self.stereo(**packet)
                self.assertAlmostEqual(cmd["v"][2], .16)
                self.assertTrue(guide.lock_valid(h.i*.2))
                self.assertFalse(link.rechecking)

    def test_approach_vote_expires_with_lock_and_two_fresh_fits_suffice(self):
        h = self.h
        link = self.approach_gap(9)
        ref = link.control.approach_reference
        old = link.control.lock
        packet = dict(via="yolo", stereo_only=False)
        h.stopped(self.stereo(**packet), "recheck_once")
        self.assertAlmostEqual(link.first_capture, old[0] + 2.)
        h.stopped(self.stereo(**packet), "recheck_once")
        self.assertGreater(link.first_capture, old[0] + 2.)
        self.assertIsNone(link.control.lock)
        self.assertEqual(h.host.last_seen, old[0])
        self.assertGreater(self.stereo(**packet)["v"][2], 0.)
        self.assertIs(link.control.approach_reference, ref)
        self.assertTrue(link.control.lock_valid(h.i*.2))
        self.assertIsNone(link.control.relock_vote)

    def test_approach_relock_rejects_weak_or_unconfirmed_second_fit(self):
        h = self.h
        for defect in (dict(visible=False), dict(right_quad=None),
                       dict(observation=dict(precise=False, parallax=.01))):
            with self.subTest(defect=defect):
                link = self.approach_gap(10)
                seen = h.host.last_seen
                packet = dict(via="yolo", stereo_only=False)
                h.stopped(self.stereo(**packet), "recheck_once")
                h.stopped(self.stereo(**packet, **defect))
                self.assertIsNone(link.first_capture)
                self.assertIsNone(link.control.lock)
                self.assertEqual(h.host.last_seen, seen)
                h.stopped(self.stereo(**packet), "recheck_once")
                self.assertGreater(self.stereo(**packet)["v"][2], 0.)

    def test_approach_in_flight_conflict_after_expiry_still_stops(self):
        self.approach_gap(10)
        cmd = self.stereo(via="yolo", stereo_only=False, lag=.4,
                          observation=dict(center=[.2, 0., 8.]))
        self.h.stopped(cmd, "lock_conflict")
        self.assertEqual(self.h.host.stage, "HOLD")

    def test_approach_old_auxiliary_cannot_refresh_identity_via_newer_coarse_range(self):
        h = self.h
        h.start()
        for _ in range(9):
            h.tick(reason="collect", center=None, normal=None, precise=False)
        seen = h.host.last_seen
        h.stopped(h.tick(None))
        previous = h.older()
        h.stopped(h.tick(None))
        self.assertTrue(h.host.control.control.relocking)
        h.stopped(h.tick("lost", auxiliary=(previous,)))
        self.assertEqual((h.host.last_seen, h.host.last_identity), (seen, seen))
        self.assertIsNone(h.host.control.control.relock_vote)

    def test_rejected_range_cannot_prepare_handoff(self):
        h = self.h
        for reason in ("disparity_conflict", "current_view_conflict", "few_matches"):
            h.select()
            for _ in range(3):
                h.stopped(h.tick(reason=reason, center=None, normal=None, precise=False, hits=0, angle=0.))
                self.assertEqual(h.host.stage, "OBSERVE")
                self.assertFalse(h.host.ranges)
            h.stopped(h.tick(key="k"), "await_stereo_range")
            h.stopped(h.tick(), "press_k_in_terminal")

    def test_collect_mismatch_cannot_replace_active_reference_or_steer(self):
        h = self.h
        h.start()
        ctl = h.host.control
        coarse, lock, stamp = ctl.coarse, ctl.control.lock, h.host.last_identity
        for _ in range(5):
            h.stopped(h.tick(reason="collect", center=None, normal=None, precise=False,
                             hits=2, angle=0., box_ray=[.03, 0., 1.], ray=[.03, 0., 1.]))
            self.assertIs(ctl.coarse, coarse)
            self.assertIs(ctl.control.lock, lock)
            self.assertEqual(h.host.last_identity, stamp)
        h.stopped(h.tick(), "target_timeout")

    def test_bad_strip_is_not_a_relock_vote_or_a_conclusive_pane_change(self):
        h = self.h
        for reason in ("few_matches", "collect"):
            h.dock()
            self.no_plane(11)
            h.stopped(h.tick(), "await_relock")
            ctl = h.host.control.control
            previous = h.host.last_identity
            self.assertIsNotNone(ctl.relock_vote)
            h.stopped(h.tick(reason=reason, z=3.6, center=None, normal=None, precise=False), "await_relock")
            self.assertEqual(h.host.last_identity, previous)
            self.assertIsNone(ctl.relock_vote)
            h.stopped(h.tick(), "await_relock")
            h.tick()
            self.assertTrue(ctl.lock_valid(h.i*.2))

    def test_stereo_does_not_self_renew_detection_support(self):
        h = self.h
        h.start()
        stamp = h.host.last_supported
        for _ in range(5):
            self.assertGreater(self.stereo()["v"][2], 0.)
            self.assertEqual(h.host.last_supported, stamp)
        h.stopped(self.stereo())
        self.assertAlmostEqual(h.host.last_identity, stamp+1.)
        for _ in range(4):
            h.stopped(self.stereo())
        h.stopped(self.stereo(), "target_timeout")

    def test_old_recheck_vote_cannot_pair_after_one_second(self):
        h = self.h
        h.start(lost_timeout=1.8)
        h.stopped(h.tick("ambiguous"), "ambiguous_wait")
        h.stopped(h.tick(), "recheck_once")
        for _ in range(4):
            h.stopped(h.tick(None))
        h.stopped(h.tick(), "recheck_once")
        self.assertGreater(h.tick()["v"][2], 0.)

    def test_first_authorized_measurement_must_still_match_ready_window(self):
        h = self.h
        h.select()
        h.tick()
        h.tick()
        h.stopped(h.tick(key="k"))
        h.stopped(h.tick(center=[.32, 0., 8.], box_ray=[.04, 0., 1.], ray=[.04, 0., 1.]), "await_pane")
        self.assertEqual(h.host.stage, "PENDING")
        self.assertIsNone(h.host.control)
        h.stopped(h.tick(), "await_stereo_range")
        self.assertGreater(h.tick()["v"][2], 0.)

    def test_first_coarse_reference_also_rejects_lateral_jump(self):
        h = self.h
        h.start(min_parallax_deg=2.)
        ref = h.host.control.coarse
        stamp = h.host.last_identity
        h.stopped(h.tick(reason="collect", center=None, normal=None, precise=False, hits=2,
                         angle=0., box_ray=[.03, 0., 1.], ray=[.03, 0., 1.]), "await_stereo_range")
        self.assertIs(h.host.control.coarse, ref)
        self.assertEqual(h.host.last_identity, stamp)

    def test_relock_requires_close_captures_even_if_delivered_together(self):
        h = self.h
        h.dock()
        self.no_plane(11)
        h.stopped(h.tick(None))
        h.stopped(h.tick(None))
        h.stopped(h.tick(stamp=(h.i-1)*.2), "await_relock")
        h.stopped(h.tick(None), "await_relock")
        h.stopped(h.tick(), "await_relock")
        h.tick()
        self.assertTrue(h.host.control.control.lock_valid(h.i*.2))

    def test_late_batch_can_only_stop_and_ask_for_two_new_precise_fits(self):
        h = self.h
        for variant in ("valid", "once", "no_pair", "stale", "wrong", "missing", "late", "duplicate", "conflict", "bias", "history"):
            h.dock(hover_recovery_s=1.)
            ctl = h.host.control.control
            ref = ctl.identity
            for _ in range(5):
                h.stopped(h.tick(None))
            h.i += 1
            t = h.i*.2
            pose = dict(t=t, pose_ok=True, p=[0., 0., h.z], v=[0.]*3, dt=.2, yaw=0.,
                        R=np.diag([1., -1., 1.]).tolist())
            raw = np.array([[100, 100], [180, 100], [180, 210], [100, 210]])
            pair = []
            for i in (-2, -1):
                item = h.older()
                item.update(seq=h.i+i, t=t+i*.2, corner_source="stereo_lines",
                            right_quad=(raw-[6, 0]).tolist(), disp=[None, 6., 6., 6.], fit_reason="collect")
                item["obs"]["t"] = item["t"]
                pair.append(item)
            first, second = pair
            if variant == "stale":
                first["obs"]["t"] = first["t"] = t-.5
            elif variant == "late":
                second["obs"]["t"] = second["t"] = t-.1
            elif variant == "duplicate":
                first["seq"] = second["seq"]
            elif variant == "bias":
                first["obs"]["fit_evidence"] = dict(conflict=True)
            elif variant == "history":
                first["obs"]["fit_evidence"] = dict(conflict=False, new_view=False, stamps=[first["t"]]*5)
            elif variant == "wrong":
                first["obs"]["z"] = 4.24
            elif variant == "conflict":
                second["fit_reason"] = "fit"
                second["obs"].update(precise=True, center=[0., 0., 8.], normal=[.14, 0., -.99])
            elif variant == "missing":
                second["disp"] = [None, None, 6., 6.]
            cmd = h.host.update(pose, second, auxiliary=() if variant == "no_pair" else (first,))
            if variant not in ("valid", "once"):
                h.stopped(cmd, "target_timeout")
                self.assertEqual(h.host.stage, "HOLD")
                continue
            h.stopped(cmd, "await_relock")
            self.assertIs(ctl.identity, ref)
            self.assertIsNone(ctl.lock)
            self.assertIsNone(ctl.relock_vote)
            self.assertEqual(h.host.last_seen, second["t"])
            if variant == "valid":
                h.stopped(h.tick(), "await_relock")
                h.tick()
                self.assertTrue(ctl.lock_valid(h.i*.2))
            else:
                for _ in range(4):
                    h.stopped(h.tick(None))
                h.stopped(h.tick(), "target_timeout")

    def test_expired_lock_rejects_shift_instead_of_switching_pane(self):
        h = self.h
        h.dock()
        ref = h.host.control.control.identity
        self.no_plane(17)
        self.assertIsNone(h.host.control.control.lock)
        self.assertIs(h.host.control.control.identity, ref)
        h.stopped(h.tick(center=[.35, 0., 8.], box_ray=[.35/4., 0., 1.]), "lock_conflict")
        self.assertEqual(h.host.stage, "HOLD")
        h.stopped(h.tick(key="k"), "lock_conflict")

    def test_two_new_precise_fits_required_to_restore_same_window(self):
        h = self.h
        h.dock()
        self.no_plane(11)
        ctl = h.host.control.control
        h.stopped(h.tick(precise=False, parallax=.02), "await_relock")
        self.assertIsNone(ctl.relock_vote)
        h.stopped(h.tick(), "await_relock")
        self.assertIsNone(ctl.lock)
        h.stopped(h.tick(seq=h.i), "await_relock")
        self.assertFalse(ctl.lock_valid(h.i*.2))
        h.tick()
        self.assertTrue(ctl.lock_valid(h.i*.2))
        self.assertIsNone(ctl.relock_vote)

    def test_missing_new_lock_has_hard_deadline_even_with_depth(self):
        h = self.h
        h.dock()
        self.no_plane(30)
        h.stopped(h.tick(), "recheck_timeout")
        self.assertEqual(h.host.stage, "HOLD")

    def test_only_first_vote_inside_deadline_can_wait_for_second(self):
        h = self.h
        for kind in ("valid", "missing", "late", "manual"):
            h.dock()
            self.no_plane(29)
            h.stopped(h.tick(), "await_relock")
            if kind == "valid":
                h.stopped(h.tick(None), "await_relock")
                h.tick()
                self.assertTrue(h.host.control.control.lock_valid(h.i*.2))
            elif kind == "missing":
                self.no_plane(1)
                h.stopped(h.tick(), "recheck_timeout")
            elif kind == "late":
                for _ in range(3):
                    h.stopped(h.tick(None), "await_relock")
                h.stopped(h.tick(), "recheck_timeout")
            else:
                h.stopped(h.tick(key="MK"), "operator_takeover")
                self.assertEqual(h.host.stage, "MANUAL")

    def test_boxes_do_not_renew_identity_or_drive(self):
        h = self.h
        h.start()
        previous = h.host.last_identity
        lock = h.host.control.control.lock
        for _ in range(5):
            h.stopped(h.tick(raw=False))
            self.assertIs(h.host.control.control.lock, lock)
            self.assertEqual(h.host.last_identity, previous)
            self.assertGreater(h.host.last_visible, previous)
        h.stopped(h.tick(raw=False), "target_timeout")

    def test_unconfirmed_stereo_cannot_start_or_authorize(self):
        h = self.h
        h.select()
        h.tick()
        h.tick()
        h.stopped(h.tick(key="k"))
        h.stopped(self.stereo())
        self.assertIsNone(h.host.control)
        self.assertEqual(h.host.stage, "PENDING")
        self.assertGreater(h.tick()["v"][2], 0.)

    def test_stereo_requires_source_and_independent_evidence(self):
        h = self.h
        for bad in (dict(stereo_only=False), dict(followed_edges=False), dict(right_quad=None),
                    dict(disp=[None, None, 6., 6.]), dict(raw_quad=None), dict(corner_source="plugin"),
                    dict(right_quad=[[0., 0.]]*4), dict(disp=[9., 6., 6., 6.]),
                    dict(fit_reason="current_view_conflict")):
            h.start()
            previous = h.host.last_identity
            h.stopped(self.stereo(**bad))
            self.assertEqual(h.host.last_identity, previous)
        h.start()
        h.stopped(h.tick("ambiguous"), "ambiguous_wait")
        h.stopped(self.stereo(), "recheck_once")
        self.assertGreater(self.stereo()["v"][2], 0.)

    def test_slant_in_pending_needs_two_new_measurements_after_conflict(self):
        h = self.h
        for kind in ("valid", "foreign", "timeout"):
            h.select(confirm_timeout_s=1.2)
            h.tick()
            h.tick()
            h.stopped(h.tick(key="k"))
            if kind == "foreign":
                h.stopped(h.tick(reason="slant_conflict", box_ray=[.05, 0., 1.]), "ambiguous_target")
                continue
            h.stopped(h.tick(reason="slant_conflict"), "await_pane")
            self.assertFalse(h.host.ranges)
            if kind == "valid":
                h.stopped(h.tick(), "await_stereo_range")
                self.assertGreater(h.tick()["v"][2], 0.)
            else:
                for _ in range(5):
                    h.stopped(h.tick(reason="slant_conflict"), "await_pane")
                h.stopped(h.tick(reason="slant_conflict"), "confirmation_expired")

    def test_late_docked_exposure_can_only_start_a_new_pair(self):
        h = self.h
        for bad in (None, "no_current", "no_peer", "late", "stale", "no_box", "approach", "gap",
                    "second_early", "second_invisible"):
            if bad == "approach":
                h.start()
            else:
                h.dock(hover_recovery_s=1.)
            old, lock = h.host.last_seen, h.host.control.control.lock
            h.stopped(h.tick("ambiguous", visible_conflict=True), "ambiguous_wait")
            for _ in range(4):
                h.stopped(h.tick(None), "ambiguous_wait")
            packet = dict(via="yolo", stereo_only=False, visible=bad != "no_current",
                          lag={"late": .1, "stale": .6}.get(bad, .4))
            if bad == "no_peer":
                packet.update(right_quad=None)
            elif bad == "no_box":
                packet.update(via="stereo", stereo_only=True)
            if bad not in (None, "gap", "second_early", "second_invisible"):
                h.stopped(self.stereo(**packet), "recheck_timeout")
                self.assertEqual(h.host.stage, "HOLD")
                continue
            h.stopped(self.stereo(**packet), "recheck_once")
            self.assertIs(h.host.control.control.lock, lock)
            self.assertEqual(h.host.last_seen, old)
            if bad == "gap":
                h.stopped(h.tick(None))
                h.stopped(h.tick(None))
                h.stopped(h.tick(), "recheck_timeout")
            elif bad in ("second_early", "second_invisible"):
                h.stopped(self.stereo(via="yolo", stereo_only=False, lag=.4 if bad == "second_early" else .2,
                                      visible=bad != "second_invisible"))
                self.assertEqual(h.host.last_seen, old)
                self.assertIs(h.host.control.control.lock, lock)
                self.assertTrue(h.host.control.rechecking)
            else:
                h.tick(stamp=(h.i-0.5)*.2)
                self.assertEqual(h.host.stage, "DOCKED")
                self.assertFalse(h.host.control.rechecking)

    def test_new_conflict_clears_vote_but_not_bounded_stationary_wait(self):
        h = self.h
        for success in (True, False):
            h.start()
            seen, lock = h.host.last_seen, h.host.control.control.lock
            h.stopped(h.tick("ambiguous"), "ambiguous_wait")
            h.stopped(h.tick(None), "ambiguous_wait")
            h.stopped(h.tick(), "recheck_once")
            h.stopped(h.tick("ambiguous"), "ambiguous_wait")
            self.assertIsNone(h.host.control.first_match)
            h.stopped(h.tick(None), "ambiguous_wait")
            h.stopped(h.tick(), "recheck_once")
            self.assertIs(h.host.control.control.lock, lock)
            self.assertEqual(h.host.last_seen, seen)
            if success:
                self.assertGreater(h.tick()["v"][2], 0.)
                self.assertIsNone(h.host.review_until)
            else:
                h.stopped(h.tick("ambiguous"), "ambiguous_wait")
                h.stopped(h.tick(), "recheck_once")
                h.stopped(h.tick(), "recheck_timeout")
                self.assertEqual(h.host.stage, "HOLD")

    def test_late_first_identity_vote_gets_only_one_bounded_window(self):
        h = self.h
        for success in (True, False):
            h.start()
            h.stopped(h.tick("ambiguous"), "ambiguous_wait")
            for _ in range(3):
                h.stopped(h.tick(None), "ambiguous_wait")
            h.stopped(h.tick(), "recheck_once")
            h.stopped(h.tick(None), "recheck_once")
            if success:
                self.assertGreater(h.tick()["v"][2], 0.)
            else:
                h.stopped(h.tick(None), "recheck_once")
                h.stopped(h.tick(None), "recheck_once")
                h.stopped(h.tick(), "recheck_timeout")


if __name__ == "__main__":
    unittest.main()
