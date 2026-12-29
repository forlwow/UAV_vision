"""合成曝光与位姿的离线回归。只运行 dry-run 任务，不接入相机或飞控。"""
import unittest

import numpy as np

from tools.window_seed.tests.mission import test_pane_recheck as harness


class BrakeRecheckTest(unittest.TestCase):
    def step(self, via="yolo", *, speed=0., enable_corners=True, bad_obs=None,
             visible_pane=True, delay=0., **changes):
        h = self.h
        h.i += 1
        pose = dict(t=h.i*.2, p=[0., 0., h.z], v=[0., 0., speed], dt=.2, pose_ok=True,
                    yaw=0., R=np.diag([1., -1., 1.]).tolist())
        f = h.older(center=[0., 0., 8.], normal=[0., 0., -1.], ray=[0., 0., 1.],
                    sigma_d=.02, sigma_a=.5, parallax=1., hits=6, precise=True)
        f["t"] -= delay
        f["obs"].update(t=f["t"])
        f["obs"].update(bad_obs or {})
        f.update(via=via, fit_reason="fit", corner_source="stereo_lines", disp=[8.]*4,
                 right_quad=[[x-8, y] for x, y in f["raw_quad"]],
                 followed_edges=True, stereo_only=via == "stereo")
        if enable_corners:
            f["corners_world_m"] = [[-.4, .55, 8.], [.4, .55, 8.],
                                    [.4, -.55, 8.], [-.4, -.55, 8.]]
        f.update(changes)
        self.assertTrue(h.host.valid_pose(pose))
        return h.host.update(pose, f if via else None, visible_pane=visible_pane)

    def approach(self, *, votes=2, corners=True, **settings):
        h = self.h = harness.PaneRecheckTest()
        h.start(**settings)
        for i in range(1, 26):
            h.z = i * .16
            self.step(speed=.8, enable_corners=corners)
        for _ in range(votes):
            self.step(enable_corners=corners)
        self.assertEqual(h.host.stage, "APPROACH")
        self.assertTrue(h.host.landmark.trusted())
        self.assertEqual(h.host.control.control.settled, votes)
        return h

    def waiting(self):
        h = self.approach()
        h.stopped(h.tick("ambiguous", visible_conflict=True))
        for _ in range(3):
            h.stopped(h.tick(reason="current_view_conflict"))
        h.stopped(h.tick(None))
        h.stopped(h.tick(None))
        self.assertTrue(h.host.brake_waiting)
        self.assertEqual(h.host.stage, "APPROACH")
        return h

    def test_recovery_requires_boxed_vote_then_independent_follow(self):
        h = self.waiting()
        m = h.host
        before = m.last_seen, m.last_supported, m.landmark.source_seq
        lock = m.control.control.lock
        h.stopped(self.step(), "recheck_once")
        self.assertEqual((m.last_seen, m.last_supported, m.landmark.source_seq), before)
        self.assertIs(m.control.control.lock, lock)
        self.assertEqual(m.control.control.settled, 0)
        h.stopped(self.step(None), "recheck_once")
        cmd = self.step("stereo")
        self.assertEqual(cmd["reason"], "current_fit")
        self.assertFalse(cmd["arrived"])
        self.assertFalse(m.brake_waiting)
        self.assertEqual(m.control.control.settled, 1)
        self.assertEqual(m.landmark.source_seq, before[-1])
        self.step()
        self.assertTrue(self.step()["arrived"])
        self.assertEqual(m.stage, "DOCKED")
        self.assertFalse(m.resume_limited)

    def test_last_vote_cannot_extend_fixed_deadline_or_use_stale_data(self):
        h = self.waiting()
        h.stopped(self.step("stereo"), "ambiguous_wait")
        h.stopped(self.step(delay=.6), "ambiguous_wait")
        h.stopped(self.step(), "recheck_once")
        h.stopped(self.step("stereo"), "recheck_timeout")
        self.assertEqual(h.host.stage, "HOLD")
        self.assertFalse(h.host.brake_waiting)

    def test_no_weak_support_for_either_vote(self):
        for defect in (dict(partial_review=True), dict(bad_obs={"identity_only": True}),
                       dict(bad_obs={"coarse_only": True}), dict(weak_ambiguity=True),
                       dict(right_quad=None), dict(visible_pane=False),
                       dict(bad_obs={"z": 4.17})):
            for second in (False, True):
                with self.subTest(defect=defect, second=second):
                    h = self.waiting()
                    if second:
                        h.stopped(self.step(), "recheck_once")
                    h.stopped(self.step("stereo" if second else "yolo", **defect))
                    self.assertTrue(h.host.brake_waiting)
                    self.assertIsNone(h.host.control.first_match)
                    self.assertEqual(h.host.control.control.settled, 0)

    def test_repeated_first_votes_do_not_move_brake_deadline(self):
        h = self.approach()
        before = h.host.last_seen
        for _ in range(3):
            h.stopped(h.tick("ambiguous"))
            h.stopped(self.step(), "recheck_once")
            self.assertEqual(h.host.last_seen, before)
            self.assertIsNone(h.host.review_until)
        h.stopped(h.tick(reason="current_view_conflict"))
        h.stopped(self.step(), "recheck_once")
        h.stopped(self.step(None), "recheck_once")
        h.stopped(self.step(), "recheck_timeout")
        self.assertEqual(h.host.stage, "HOLD")

    def test_silence_cannot_resume_on_one_delayed_vote(self):
        h = self.approach()
        for _ in range(6):
            h.stopped(h.tick(None))
        self.assertTrue(h.host.brake_waiting)
        h.stopped(self.step(delay=.2), "recheck_once")
        self.assertEqual(self.step()["reason"], "current_fit")

    def test_partial_only_starts_normal_recheck_then_needs_complete_stereo(self):
        for second in ({}, {"partial_review": True}, {"bad_obs": {"identity_only": True}},
                       {"bad_obs": {"coarse_only": True}}, {"right_quad": None}):
            with self.subTest(second=second):
                h = self.h = harness.PaneRecheckTest()
                h.start()
                m = h.host
                h.stopped(h.tick("ambiguous"))
                guide = m.control.control
                before = m.last_seen, m.last_supported, m.landmark.source_seq
                lock = guide.lock
                h.stopped(self.step(partial_review=True), "recheck_once")
                self.assertIs(guide.lock, lock)
                self.assertEqual((m.last_seen, m.last_supported, m.landmark.source_seq), before)
                self.assertIsNone(m.review_until)
                cmd = self.step(**second)
                if second:
                    h.stopped(cmd)
                    self.assertTrue(m.control.rechecking)
                    self.assertEqual((m.last_seen, m.last_supported, m.landmark.source_seq), before)
                    self.assertIs(guide.lock, lock)
                    self.assertEqual(guide.settled, 0)
                else:
                    self.assertFalse(m.control.rechecking)
                    self.assertEqual(cmd["reason"], "current_fit")
                    self.assertAlmostEqual(np.linalg.norm(cmd["v"]), .16)

    def test_partial_cannot_launch_update_or_dock(self):
        h = self.h = harness.PaneRecheckTest()
        h.select()
        h.tick()
        h.tick()
        h.stopped(h.tick(key="k"))
        h.stopped(self.step(partial_review=True))
        self.assertEqual(h.host.stage, "PENDING")
        h = self.approach(brake_recovery_s=0.)
        m = h.host
        lock = m.control.control.lock
        before = m.last_seen, m.last_supported, m.landmark.source_seq
        h.stopped(self.step(partial_review=True))
        self.assertEqual(m.stage, "APPROACH")
        self.assertEqual(m.control.control.settled, 0)
        self.assertEqual((m.last_seen, m.last_supported, m.landmark.source_seq), before)
        self.assertIs(m.control.control.lock, lock)
        for _ in range(3):
            self.step()
        self.assertEqual(m.stage, "DOCKED")
        lock = m.control.control.lock
        h.stopped(h.tick("ambiguous"))
        h.stopped(self.step(partial_review=True))
        self.assertIsNone(m.control.first_match)
        self.assertIs(m.control.control.lock, lock)

    def test_no_extra_wait_for_unconfirmed_or_disabled(self):
        for options in (dict(votes=1), dict(corners=False), dict(brake_recovery_s=0.),
                        dict(brake_recovery_s=1.)):
            with self.subTest(options=options):
                h = self.approach(**options)
                for _ in range(3):
                    h.stopped(h.tick("ambiguous"))
                self.assertEqual(h.host.stage, "HOLD")
                self.assertFalse(h.host.brake_waiting)

    def test_recheck_cannot_hide_wrong_window_or_expired_motion_lock(self):
        h = self.waiting()
        h.stopped(self.step(), "recheck_once")
        h.stopped(self.step(bad_obs={"center": [.17, 0., 8.]}), "lock_conflict")
        self.assertEqual(h.host.stage, "HOLD")

        h = self.approach(brake_recovery_s=2.)
        h.stopped(h.tick("ambiguous"))
        for _ in range(8):
            h.stopped(h.tick(None))
        h.stopped(self.step(), "recheck_once")
        h.stopped(self.step(), "recheck_timeout")
        self.assertEqual(h.host.stage, "HOLD")

    def test_hard_conflict_takeover_motion_and_short_range_always_stop(self):
        h = self.approach()
        for _ in range(3):
            h.stopped(self.step(fit_reason="stereo_line_conflict"))
        self.assertEqual(h.host.stage, "HOLD")
        for args, stage, reason in ((dict(key="m"), "MANUAL", "operator_takeover"),
                                    (dict(z=2.9), "HOLD", "short_range"),
                                    (dict(pose={"v": [0., 0., .16]}), "HOLD", "recheck_timeout"),
                                    (dict(pose={"reset": True}), "HOLD", "invalid_pose")):
            with self.subTest(args=args):
                h = self.waiting()
                h.stopped(h.tick(**args), reason)
                self.assertEqual(h.host.stage, stage)
                self.assertFalse(h.host.brake_waiting)

    def test_gaps_veto_and_reversals_discard_previous_motion_allowance(self):
        h = harness.PaneRecheckTest()
        h.start()
        h.stopped(h.tick("ambiguous"))
        h.stopped(h.tick(), "recheck_once")
        for source, heading, speed, rate in (("yolo", -8., .16, 2.), (None, -8., 0., 0.),
                                             ("yolo", -8., .16, 2.), ("yolo", -8., .32, 4.),
                                             ("yolo", 8., .48, -2.)):
            cmd = h.tick(source, pose={"yaw": heading})
            self.assertAlmostEqual(np.linalg.norm(cmd["v"]), speed)
            self.assertAlmostEqual(cmd["yaw_rate"], rate)
        # 对向速度不继承原方向的加速余量，小幅降速立即生效。
        cmd = h.host._limit_approach(dict(v=[0., 0., -.8], yaw_rate=20.), .2)
        self.assertAlmostEqual(cmd["v"][2], -.16)
        self.assertAlmostEqual(cmd["yaw_rate"], 2.)
        cmd = h.host._limit_approach(dict(v=[0., 0., -.03], yaw_rate=.5), .2)
        self.assertAlmostEqual(cmd["v"][2], -.03)
        cmd = h.host._limit_approach(dict(v=[0., 0., -.8], yaw_rate=20.), .2)
        self.assertAlmostEqual(cmd["v"][2], -.19)
        self.assertAlmostEqual(cmd["yaw_rate"], 2.5)
        # 新反证否决旧包的运动，提前返回的零速也须成为下个周期的起点。
        h.host.veto_prediction(dict(via="ambiguous", t=.2*(h.i+1)))
        h.stopped(h.tick(stamp=h.i*.2+.1), "await_verification")
        cmd = h.tick(pose={"yaw": -8.})
        self.assertAlmostEqual(np.linalg.norm(cmd["v"]), .16)
        self.assertAlmostEqual(cmd["yaw_rate"], 2.)

    def test_identity_only_resume_caps_final_command_with_residual_motion(self):
        h = self.h = harness.PaneRecheckTest()
        h.start(resume_accel_mps2=1.5)
        for i in range(1, 22):
            h.z = i * .16
            self.step(speed=.8)
        lock = h.host.control.control.lock
        h.z += .16
        h.stopped(self.step("ambiguous", speed=.8, fit_reason="no_quad"))
        weak = dict(identity_only=True, recheck_eligible=True, sigma_a=1.7, precise=False)
        h.z += .16
        h.stopped(self.step(speed=.8, bad_obs=weak), "recheck_once")
        h.z += .16
        cmd = self.step(speed=.8, bad_obs=weak)
        self.assertEqual(cmd["reason"], "recent_fit")
        self.assertAlmostEqual(np.linalg.norm(cmd["v"]), .20)
        self.assertIs(h.host.control.control.lock, lock)
        self.assertEqual(h.host.control.control.arrival_votes, 0)

    def test_approach_restarts_gradually_and_stops_immediately(self):
        h = harness.PaneRecheckTest()
        h.start()
        h.stopped(h.tick("ambiguous"))
        h.stopped(h.tick(), "recheck_once")
        for n in (1, 2):
            cmd = h.tick(pose={"yaw": -3.})
            self.assertTrue(h.host.resume_limited)
            self.assertAlmostEqual(np.linalg.norm(cmd["v"]), n*.16)
            self.assertAlmostEqual(cmd["yaw_rate"], n*2.)
        h.stopped(h.tick("ambiguous"))
        self.assertFalse(h.host.resume_limited)
        h.stopped(h.tick(), "recheck_once")
        self.assertAlmostEqual(np.linalg.norm(h.tick()["v"]), .16)
        h.stopped(h.tick(key="m"), "operator_takeover")
        self.assertFalse(h.host.resume_limited)
