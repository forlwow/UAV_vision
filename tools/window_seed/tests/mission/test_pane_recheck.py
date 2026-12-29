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
             reason="fit", auxiliary=(), visible_pane=True, visible_conflict=False, **overrides):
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
        return self.host.update(sensor, frame if via is not None else None,
                                auxiliary=auxiliary, visible_pane=visible_pane,
                                visible_conflict=visible_conflict)

    def older(self, **overrides):
        """本拍收到的新结果前还有上拍实测。模块编号只作展示，不作为身份依据。"""
        t = self.i * .2
        ray = [0., 0., 1.]
        obs = dict(t=t, seen=True, pose_ok=True, p=[0., 0., self.z], box_ray=ray,
                   optical=ray, ray=ray, z=8.-self.z, angle=0.)
        obs.update(overrides)
        return dict(seq=self.i, t=t, via="yolo", obs=obs, fit_reason="few_matches",
                    raw_quad=[[100, 100], [180, 100], [180, 210], [100, 210]])

    def start(self, **settings):
        self.select(**settings)
        self.tick()
        self.tick()
        self.tick(key="k")
        self.assertGreater(self.tick()["v"][2], 0.)
        self.assertEqual(self.host.stage, "APPROACH")

    def dock(self, **settings):
        self.start(**settings)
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

    def test_coarse_recovery_needs_two_independent_depths_without_lock(self):
        for via in ("ambiguous", "tentative"):
            self.start(min_parallax_deg=2.)
            control = self.host.control
            self.assertIsNone(control.control.lock)
            seen = self.host.last_seen
            self.stopped(self.tick(via), "ambiguous_wait")
            self.stopped(self.tick(), "recheck_once")
            self.stopped(self.tick(None), "recheck_once")
            self.assertEqual(self.host.last_seen, seen)
            self.assertGreater(self.tick()["v"][2], 0.)
            self.assertIs(self.host.control, control)
            self.assertIsNone(control.control.lock)
            self.assertFalse(control.rechecking)

    def test_coarse_reference_is_frozen_and_cannot_rescue_another_pane(self):
        for override in (dict(box_ray=[.03, 0., 1.]), dict(z=6.9)):
            self.start(min_parallax_deg=2.)
            self.stopped(self.tick("ambiguous"))
            self.stopped(self.tick(center=None, normal=None), "recheck_once")
            self.stopped(self.tick(center=None, normal=None, **override), "lock_conflict")
            self.assertEqual(self.host.stage, "HOLD")
        self.start(min_parallax_deg=2.)
        self.stopped(self.tick("ambiguous"))
        self.stopped(self.tick(reason="current_view_conflict"), "ambiguous_wait")
        self.stopped(self.tick(raw=False), "ambiguous_target")
        self.assertEqual(self.host.stage, "HOLD")

    def test_coarse_recheck_ignores_replay_and_honors_safety_and_override(self):
        for extra, reason in ((dict(key="MK"), "operator_takeover"),
                              (dict(z=2.9), "short_range"), (dict(pose=dict(reset=True)), "invalid_pose")):
            self.start(min_parallax_deg=2.)
            self.stopped(self.tick(reason="slant_conflict"), "ambiguous_wait")
            self.stopped(self.tick(), "recheck_once")
            self.stopped(self.tick(seq=self.i), "recheck_once")
            self.stopped(self.tick(**extra), reason)
            self.assertIsNone(self.host.control)

    def test_confirm_timeout_independent_of_observation_age(self):
        for timeout, state in ((.95, "HOLD"), (1.2, "APPROACH")):
            self.select(confirm_timeout_s=timeout)
            self.tick(stamp=.45)
            self.tick(stamp=.55)
            self.stopped(self.tick(key="k"))
            for _ in range(3):
                self.stopped(self.tick(None))
            self.stopped(self.tick(stamp=(self.i-1)*.2), "await_stereo_range")
            self.tick(stamp=self.i*.2)
            self.assertEqual(self.host.stage, state)
            if state == "HOLD":
                self.stopped(self.tick(key="k"), "confirmation_expired")

    def test_handoff_waits_for_current_and_delivered_evidence_together(self):
        # 5 Hz 交接中，两次送达好包时，屏幕上的新图恰好有视差冲突。
        # 只有确认后的第七拍同时通过两道检查。等待期间始终禁止运动。
        for settings in ({}, {"confirm_timeout_s": 1.2}):
            with self.subTest(settings=settings):
                self.select(**settings)
                self.tick()
                self.tick()
                self.stopped(self.tick(key="k"))
                self.stopped(self.tick(None))
                for attempt in range(2):
                    self.stopped(self.tick(visible_pane=False, stamp=self.i*.2), "await_pane")
                    if attempt == 0:
                        self.stopped(self.tick(None))
                    self.stopped(self.tick(reason="disparity_conflict", stamp=self.i*.2))
                cmd = self.tick(stamp=self.i*.2)
                if settings:
                    self.stopped(cmd, "confirmation_expired")
                else:
                    self.assertEqual(self.host.stage, "APPROACH")
                    self.assertGreater(cmd["v"][2], 0.)

    def test_auxiliary_exposure_only_updates_identity_at_capture_time(self):
        for threshold in (.75, 2.):
            self.start(min_parallax_deg=threshold)
            control = self.host.control
            lock, coarse, capture = control.control.lock, control.coarse, control.last_capture
            for _ in range(5):
                self.stopped(self.tick(None))
            earlier = self.older()
            self.stopped(self.tick("flow", auxiliary=(earlier,)), "await_fresh_frame")
            self.assertEqual(self.host.last_seen, earlier["t"])
            self.assertIs(control.control.lock, lock)
            self.assertIs(control.coarse, coarse)
            self.assertEqual(control.last_capture, capture)
            self.assertEqual(control.control.settled, 0)
            self.assertGreater(self.tick()["v"][2], 0.)

    def test_auxiliary_does_not_authorize_or_vote(self):
        self.select()
        self.tick()
        self.tick()
        self.stopped(self.tick(key="k"))
        self.stopped(self.tick(None))
        self.stopped(self.tick("lost", auxiliary=(self.older(),)))
        self.assertEqual(self.host.stage, "PENDING")
        self.start()
        self.stopped(self.tick("ambiguous"))
        seen = self.host.last_seen
        self.stopped(self.tick(None))
        self.stopped(self.tick("flow", auxiliary=(self.older(),)))
        self.assertEqual(self.host.last_seen, seen)
        self.assertIsNone(self.host.control.first_match)
        self.stopped(self.tick(), "recheck_once")

    def test_pending_auxiliary_only_refreshes_identity_before_the_k_deadline(self):
        for variant in ("same", "neighbor", "conflict", "reset", "weak", "other_world", "stale"):
            with self.subTest(variant=variant):
                self.select(confirm_timeout_s=.65)
                self.tick()
                self.tick()
                seen = self.host.last_seen
                self.stopped(self.tick(key="k"))
                self.stopped(self.tick(None))
                m = self.older()
                m["fit_reason"] = "collect"
                if variant == "neighbor":
                    m["obs"]["p"][0] = .3
                elif variant == "reset":
                    m["obs"]["reset"] = True
                elif variant == "weak":
                    m["fit_reason"] = "disparity_conflict"
                elif variant == "other_world":
                    m["obs"]["world_id"] = "other"
                elif variant == "stale":
                    m["t"] = m["obs"]["t"] = self.host.confirmed
                self.stopped(self.tick("flow", auxiliary=(m,), visible_conflict=variant == "conflict"))
                self.assertEqual(self.host.stage, "PENDING")
                self.assertEqual(self.host.last_seen, m["t"] if variant == "same" else seen)
                self.assertTrue(all(t <= self.host.confirmed for t, _ in self.host.ranges))
                self.stopped(self.tick(None))
                self.stopped(self.tick(), "confirmation_expired")

    def test_hover_auxiliary_does_not_correct_or_renew_lock(self):
        for invalid in ({}, {"precise": False}, {"center": None}, {"normal": None}, {"sigma_a": 50.}):
            self.dock()
            seen = self.host.last_seen
            lock = self.host.control.control.lock
            self.stopped(self.tick(None))
            earlier = self.older(precise=True, sigma_d=.02, sigma_a=.5, hits=6, parallax=1.,
                                 center=[0., 0., 8.], normal=[0., 0., -1.])
            earlier["obs"].update(invalid)
            earlier["fit_reason"] = "fit"
            self.stopped(self.tick("flow", auxiliary=(earlier,)))
            self.assertEqual(self.host.stage, "DOCKED")
            self.assertEqual(self.host.last_seen, seen if invalid else earlier["t"])
            self.assertIs(self.host.control.control.lock, lock)

    def test_auxiliary_rejects_stale_conflicted_or_missing_measurements(self):
        for bad in ("expired", "seq", "raw", "z", "slant", "reset", "time", "world_id",
                    "bad_quad", "disparity_conflict"):
            self.start()
            seen = self.host.last_seen
            self.stopped(self.tick(None))
            earlier = self.older()
            if bad == "expired":
                for _ in range(2):
                    self.stopped(self.tick(None))
            elif bad == "seq":
                earlier["seq"] -= 1
            elif bad == "raw":
                earlier["raw_quad"] = None
            elif bad == "slant":
                earlier["fit_reason"] = "slant_conflict"
            elif bad in ("bad_quad", "disparity_conflict"):
                earlier["fit_reason"] = bad
            elif bad == "time":
                earlier["obs"]["t"] += .01
            else:
                earlier["obs"][bad] = None if bad == "z" else 1
            self.stopped(self.tick("lost", auxiliary=(earlier,)))
            self.assertEqual(self.host.last_seen, seen, bad)

    def test_auxiliary_conflict_or_takeover_preempts_recovery(self):
        for obs, key, reason in ((dict(z=2.9), "", "short_range"),
                                 (dict(box_ray=[.04, 0., 1.]), "", "lock_conflict"),
                                 ({}, "mk", "operator_takeover")):
            self.start()
            self.stopped(self.tick(None))
            self.stopped(self.tick("flow", key=key, auxiliary=(self.older(**obs),)), reason)
            self.assertIsNone(self.host.control)

    def test_display_conflict_vetoes_motion_without_counting_the_packet_twice(self):
        for threshold in (.75, 2.):
            self.start(min_parallax_deg=threshold)
            seen = self.host.last_seen
            self.stopped(self.tick(visible_conflict=True, stamp=seen+.05), "ambiguous_wait")
            self.assertEqual(self.host.failures, 0)
            self.stopped(self.tick(stamp=seen+.15), "ambiguous_wait")
            self.assertIsNone(self.host.control.first_match)
            self.stopped(self.tick(reason="stereo_line_conflict", stamp=seen+.2), "ambiguous_wait")
            self.assertEqual(self.host.failures, 1)
            self.assertEqual(self.host.last_seen, seen)
            self.stopped(self.tick(), "recheck_once")
            self.assertGreater(self.tick()["v"][2], 0.)

    def test_display_veto_prevents_hover_update_or_second_vote(self):
        self.dock()
        self.z = 3.9
        self.tick()
        self.assertGreater(self.tick()["v"][2], 0.)
        control = self.host.control
        lock = control.control.lock
        self.stopped(self.tick(visible_conflict=True), "ambiguous_wait")
        self.assertIs(lock, control.control.lock)
        self.assertEqual(self.host.stage, "DOCKED")
        self.stopped(self.tick(), "recheck_once")
        self.stopped(self.tick(visible_conflict=True), "ambiguous_wait")
        self.assertIsNone(control.first_match)
        self.assertIs(lock, control.control.lock)
        self.stopped(self.tick(z=2.9, visible_conflict=True), "short_range")

    def test_stereo_line_conflict_cannot_prompt_confirm_or_authorize(self):
        self.select()
        self.tick()
        self.tick()
        seen = self.host.last_seen
        self.stopped(self.tick(reason="stereo_line_conflict"), "ambiguous_wait")
        self.assertEqual((self.host.stage, self.host.last_seen), ("OBSERVE", seen))
        self.tick()
        self.tick()
        self.stopped(self.tick(key="k"))
        self.stopped(self.tick(reason="stereo_line_conflict"), "ambiguous_target")
        self.assertEqual(self.host.stage, "HOLD")

    def coarse_angle(self, angle=7.1, **changes):
        return self.tick(center=None, normal=None, angle=angle, precise=False, hits=0, **changes)

    def near_without_fit(self, *, locked=False, p=3.5):
        self.start(min_parallax_deg=.75 if locked else 2.)
        self.z = 2.
        self.coarse_angle()
        self.z = p
        self.coarse_angle()
        self.assertEqual(self.host.stage, "APPROACH")
        self.assertFalse(self.host.control.rechecking)

    def test_coarse_angle_outlier_brakes_then_requires_two_fresh_headings(self):
        self.near_without_fit()
        active = self.host.control
        prior = active.coarse
        self.stopped(self.coarse_angle(-12.46), "ambiguous_wait")
        self.assertIs(active.coarse, prior)
        self.assertTrue(active.require_heading)
        self.stopped(self.coarse_angle(7.2), "recheck_once")
        self.stopped(self.coarse_angle(-12.), "ambiguous_wait")
        self.stopped(self.coarse_angle(6.9), "recheck_once")
        self.assertGreater(np.linalg.norm(self.coarse_angle(7.3)["v"]), 0.)
        self.assertFalse(active.rechecking or active.require_heading)
        self.assertIsNone(active.control.lock)

    def test_coarse_angle_wait_has_a_deadline_and_never_uses_bare_range(self):
        self.near_without_fit()
        self.stopped(self.coarse_angle(-12.46), "ambiguous_wait")
        self.stopped(self.coarse_angle(None), "ambiguous_wait")
        self.stopped(self.coarse_angle(None), "ambiguous_target")
        self.assertEqual(self.host.stage, "HOLD")
        self.near_without_fit()
        self.stopped(self.coarse_angle(-12.46), "ambiguous_wait")
        for _ in range(5):
            self.stopped(self.tick(None), "ambiguous_wait")
        self.stopped(self.coarse_angle(), "recheck_timeout")
        self.stopped(self.coarse_angle(key="k"), "recheck_timeout")
        self.near_without_fit()
        self.stopped(self.coarse_angle(-12.46))
        self.stopped(self.coarse_angle())
        self.stopped(self.coarse_angle(key="km"), "operator_takeover")
        self.assertIsNone(self.host.control)

    def test_missing_heading_cannot_bypass_braking_or_safety_distance(self):
        for setup, change, reason in (({}, dict(z=2.9), "short_range"),
                                      ({}, dict(z=None), "braking_margin"),
                                      ({}, dict(raw=False), "braking_margin"),
                                      ({}, dict(pose=dict(v=[0., 0., 2.])), "braking_margin"),
                                      (dict(p=4.2), {}, "braking_margin"),
                                      (dict(locked=True, p=3.2), {}, "braking_margin")):
            with self.subTest(setup=setup, change=change):
                self.near_without_fit(**setup)
                self.stopped(self.coarse_angle(-12.46, **change), reason)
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
            if change == "stale":
                # 第二张新曝光已经超过首票 0.65 s，只能从首票重计。
                self.stopped(self.tick(), "recheck_once")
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
