"""合成曝光包和位姿，仅验证离线任务的歧义保护与抵近停车。"""
import unittest

import numpy as np

from vb09.perception.window.mission import WindowMission
from vb09.perception.window.settings import WindowSettings


class PaneRecheckTest(unittest.TestCase):
    def select(self, **settings):
        self.host = WindowMission(WindowSettings(patrol_hits=1, **settings), dry_run=True)
        self.i = 0
        self.z = 0.
        self.tick()
        self.tick()
        self.host.select(.2*self.i)

    def tick(self, via="yolo", *, key="", seq=None, stamp=None, raw=True, pose=None,
             reason="fit", **overrides):
        self.i += 1
        t = self.i * .2
        sensor = dict(t=t, p=[0., 0., self.z], v=[0.]*3, dt=.2, pose_ok=True,
                      yaw=0., R=np.diag([1., -1., 1.]).tolist())
        sensor.update(pose or {})
        self.host.operator(key, sensor, [])
        if stamp is None:
            stamp = t
        ray = [0., 0., 1.]
        obs = dict(sensor, t=stamp, seen=True, center=[0., 0., 8.], normal=[0., 0., -1.],
                   box_ray=ray, optical=ray, ray=ray, z=8.-self.z, sigma_d=.02, sigma_a=.5,
                   parallax=1., hits=6, precise=True)
        obs.update(overrides)
        quad = [[100, 100], [180, 100], [180, 210], [100, 210]] if raw else None
        frame = dict(seq=self.i if seq is None else seq, t=stamp, via=via, obs=obs,
                     boxes=[[100, 100, 180, 210]], fit_reason=reason, raw_quad=quad)
        if self.host.stage not in ("HOLD", "MANUAL") and not self.host.valid_pose(sensor):
            return self.host.hold("invalid_pose")
        return self.host.update(sensor, frame if via is not None else None)

    def start(self, **settings):
        self.select(**settings)
        self.tick()
        self.tick()
        self.tick(key="k")
        self.assertGreater(self.tick()["v"][2], 0.)
        self.assertEqual(self.host.stage, "APPROACH")

    def dock(self):
        self.start()
        self.z = 4.
        for _ in range(3):
            self.tick()
        self.assertEqual(self.host.stage, "DOCKED")

    def stopped(self, cmd, reason=None):
        self.assertEqual(cmd["v"], [0.]*3)
        self.assertEqual(cmd["yaw_rate"], 0.)
        self.assertFalse(cmd["arrived"])
        if reason:
            self.assertEqual(cmd["reason"], reason)

    def test_waiting_for_pane_or_ambiguity_revokes_ready(self):
        for via, reason in (("tentative", "await_pane"), ("ambiguous", "ambiguous_wait")):
            self.select()
            self.tick()
            self.tick()
            self.assertEqual(self.host.stage, "READY")
            self.stopped(self.tick(via), reason)
            self.assertEqual(self.host.stage, "OBSERVE")
            self.stopped(self.tick(key="k"), "await_stereo_range")
            self.assertEqual(self.host.stage, "OBSERVE")
            self.stopped(self.tick(), "press_k_in_terminal")
            self.assertIsNone(self.host.confirmed)

    def test_confirm_ignores_earlier_and_simultaneous_ambiguity(self):
        self.select()
        self.tick()
        self.tick()
        seen = self.host.last_seen
        prior = list(self.host.ranges)
        confirm = (self.i + 1)*.2
        self.stopped(self.tick("ambiguous", key="k", stamp=confirm-.1), "await_confirmation_frame")
        self.stopped(self.tick("ambiguous", stamp=confirm), "await_confirmation_frame")
        self.assertEqual(self.host.stage, "PENDING")
        self.assertEqual((self.host.last_seen, list(self.host.ranges)), (seen, prior))
        self.assertGreater(self.tick()["v"][2], 0.)

    def test_confirm_needs_new_raw_quad_and_stereo_even_on_matched_box(self):
        self.select()
        self.tick()
        self.tick()
        self.stopped(self.tick(key="k"))
        self.stopped(self.tick(raw=False), "await_pane")
        self.stopped(self.tick(z=None), "await_stereo_range")
        self.stopped(self.tick(reason="current_view_conflict"), "await_stereo_range")
        self.assertEqual(self.host.stage, "PENDING")
        self.stopped(self.tick(raw=False), "await_pane")
        self.stopped(self.tick(), "confirmation_expired")
        self.assertEqual(self.host.stage, "HOLD")

    def test_short_range_wins_even_without_authorizing_corners(self):
        self.select()
        self.tick()
        self.tick()
        self.stopped(self.tick(key="k", raw=False, z=2.9), "short_range")
        self.assertEqual(self.host.stage, "HOLD")
        self.start()
        self.stopped(self.tick("ambiguous"))
        self.stopped(self.tick(raw=False, z=2.9), "short_range")
        self.assertEqual(self.host.stage, "HOLD")

    def test_cannot_auto_recover_without_first_geometric_lock(self):
        self.start(min_parallax_deg=2.)
        self.assertIsNone(self.host.control.control.lock)
        self.stopped(self.tick("ambiguous"), "ambiguous_target")
        self.stopped(self.tick(), "ambiguous_target")
        self.assertEqual(self.host.stage, "HOLD")

    def test_frozen_reference_requires_two_real_measurements(self):
        for count in (1, 2):
            self.start()
            active = self.host.control
            lock = active.control.lock
            seen = self.host.last_seen
            for _ in range(count):
                self.stopped(self.tick("ambiguous"), "ambiguous_wait")
                self.assertIs(lock, active.control.lock)
            self.stopped(self.tick(precise=False, parallax=.01), "recheck_once")
            self.assertIs(lock, active.control.lock)
            self.assertEqual(seen, self.host.last_seen)
            self.stopped(self.tick(None), "recheck_once")
            self.assertGreater(self.tick(precise=False, parallax=.01)["v"][2], 0.)
            self.assertIs(self.host.control, active)
            self.assertGreater(active.control.lock[0], lock[0])
            self.assertFalse(active.rechecking)

    def test_no_quad_no_depth_or_no_precision_cannot_restore_or_refresh(self):
        for change in (dict(raw=False), dict(z=None), dict(hits=1), dict(center=None),
                       dict(via="tentative"), dict(via="flow"), dict(via="lost")):
            with self.subTest(change=change):
                self.start()
                lock = self.host.control.control.lock
                self.stopped(self.tick("ambiguous"))
                self.stopped(self.tick(), "recheck_once")
                self.stopped(self.tick(**change), "ambiguous_wait")
                self.stopped(self.tick(), "recheck_once")
                self.assertIs(self.host.control.control.lock, lock)
                self.assertGreater(self.tick()["v"][2], 0.)

    def test_three_fresh_failures_latch_until_reselect(self):
        self.start()
        self.stopped(self.tick("ambiguous"), "ambiguous_wait")
        self.stopped(self.tick("ambiguous", seq=self.i), "ambiguous_wait")
        self.stopped(self.tick(None), "ambiguous_wait")
        self.stopped(self.tick("ambiguous"), "ambiguous_wait")
        self.stopped(self.tick("ambiguous"), "ambiguous_target")
        self.assertEqual(self.host.stage, "HOLD")
        self.stopped(self.tick(key="k"), "ambiguous_target")
        self.assertIsNone(self.host.control)

    def test_replayed_or_expired_exposure_cannot_supply_second_vote(self):
        for change in ("seq", "time", "stale", "future"):
            self.start(lost_timeout=2.)
            self.stopped(self.tick("ambiguous"))
            self.stopped(self.tick(), "recheck_once")
            if change == "stale":
                for _ in range(2):
                    self.stopped(self.tick(None), "recheck_once")
            bad = {"seq": dict(seq=self.i), "time": dict(stamp=self.i*.2),
                   "stale": dict(stamp=(self.i-1.5)*.2),
                   "future": dict(stamp=(self.i+2)*.2)}[change]
            self.stopped(self.tick(**bad), "recheck_once")
            self.assertGreater(self.tick()["v"][2], 0.)

    def test_missing_packets_expire_on_seen_deadline_or_lock_age(self):
        for deadline, empty in ((1., 4), (3., 9)):
            self.start(lost_timeout=deadline)
            self.stopped(self.tick("ambiguous"))
            for _ in range(empty):
                self.stopped(self.tick(None), "ambiguous_wait")
            self.stopped(self.tick(), "recheck_timeout")
            self.assertEqual(self.host.stage, "HOLD")

    def test_long_packet_gap_must_not_forget_the_active_pane(self):
        for shifted in (True, False):
            self.start()
            for _ in range(3):
                self.stopped(self.tick(None))
            if shifted:
                self.stopped(self.tick(center=[.6, 0., 8.]), "lock_conflict")
                self.assertEqual(self.host.stage, "HOLD")
            else:
                self.assertGreater(self.tick()["v"][2], 0.)

    def test_mirror_plane_cannot_be_reused_for_coarse_motion(self):
        self.start()
        last = self.host.last_seen
        for reason in ("ambiguous_wait", "ambiguous_wait", "ambiguous_target"):
            cmd = self.tick(center=None, normal=None, angle=1., precise=False, hits=0,
                            reason="slant_conflict")
            self.stopped(cmd, reason)
            self.assertEqual(self.host.last_seen, last)
        self.assertEqual(self.host.stage, "HOLD")

    def test_reference_conflict_and_safety_win_over_recovery(self):
        for change, reason in ((dict(center=[.2, 0., 8.]), "lock_conflict"),
                               (dict(normal=[.1, 0., -1.]), "lock_conflict"),
                               (dict(z=6.), "fit_depth_conflict"),
                               (dict(z=2.9), "short_range"),
                               (dict(pose=dict(reset=True)), "invalid_pose")):
            self.start()
            self.stopped(self.tick("ambiguous"))
            self.stopped(self.tick(**change), reason)
            self.assertEqual(self.host.stage, "HOLD")
        self.dock()
        self.stopped(self.tick("ambiguous"))
        self.stopped(self.tick(None, pose=dict(v=[0., 0., 1.6])), "braking_margin")
        self.assertEqual(self.host.stage, "HOLD")

    def test_recovery_matches_must_agree_with_each_other(self):
        self.start()
        self.stopped(self.tick("ambiguous"))
        self.stopped(self.tick(center=[.1, 0., 8.]), "recheck_once")
        self.stopped(self.tick(center=[-.1, 0., 8.]), "lock_conflict")
        self.assertEqual(self.host.stage, "HOLD")

    def test_manual_takeover_and_reselection_preempt_second_recheck(self):
        for prepare in (self.start, self.dock):
            for key, expected in (("mK", "MANUAL"), (" K", "MANUAL"), ("cK", "SELECT")):
                prepare()
                self.stopped(self.tick("ambiguous"))
                self.stopped(self.tick(), "recheck_once")
                self.stopped(self.tick(key=key))
                self.stopped(self.tick(key="k"))
                self.assertEqual(self.host.stage, expected)
                self.assertIsNone(self.host.control)

    def test_docked_recovery_preserves_stage_but_clears_hover_history(self):
        self.dock()
        self.z = 3.9
        self.tick()
        self.assertGreater(self.tick()["v"][2], 0.)
        self.stopped(self.tick("ambiguous"))
        self.stopped(self.tick(), "recheck_once")
        self.stopped(self.tick())
        self.assertEqual(self.host.stage, "DOCKED")
        self.assertGreater(self.tick()["v"][2], 0.)

    def test_three_of_five_includes_current_and_keeps_tighter_last_gate(self):
        self.start()
        self.z = 3.965
        for via in ("yolo", "yolo", None, "yolo", None):
            self.assertFalse(self.tick(via)["arrived"])
        self.z = 4.
        self.assertTrue(self.tick()["arrived"])
        self.assertEqual(self.host.stage, "DOCKED")
        self.start()
        self.z = 4.
        for via in ("yolo", "yolo", None, None, None, "yolo", "yolo"):
            self.assertFalse(self.tick(via)["arrived"])
        self.assertTrue(self.tick()["arrived"])

    def test_invalid_view_or_excursion_breaks_arrival_evidence(self):
        for bad in (dict(z=31.), dict(pose=dict(yaw=1.2)), dict(pose=dict(v=[.18, 0., 0.])),
                    dict(center=None, normal=None, reason="current_view_conflict")):
            self.start()
            self.z = 4.
            self.tick()
            self.tick()
            self.assertFalse(self.tick(**bad)["arrived"])
            for _ in range(2):
                self.assertFalse(self.tick()["arrived"])
            self.assertTrue(self.tick()["arrived"])


if __name__ == "__main__":
    unittest.main()
