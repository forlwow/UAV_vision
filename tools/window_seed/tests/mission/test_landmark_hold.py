"""复用合成的双目曝光和人工交接，检查短时保持绝不能自行续期或换窗。"""
import unittest

import numpy as np

from tools.window_seed.tests.mission import test_pane_recheck


class LandmarkHoldTest(unittest.TestCase):
    def setup_trial(self, **cfg):
        h = test_pane_recheck.PaneRecheckTest()
        h.start(**cfg)
        # 匀速靠近。不能用瞬移代替位姿输入，跳变会停用长期参照。
        for j in range(1, 51):
            h.z = .08 * j
            h.tick(pose={"v": [0., 0., .4]})
        for _ in range(5):
            h.tick()
        self.assertEqual(h.host.stage, "DOCKED")
        self.assertTrue(h.host.landmark.trusted())
        return h

    def test_pose_only_is_tangent_not_a_vote_and_expires_by_exposure(self):
        h = self.setup_trial()
        h.tick(stamp=.2 * h.i + .05)
        host, memory = h.host, h.host.landmark
        accepted, seq, stamp = memory.accepted, h.i, memory.reference[0]
        last_seen, lock = host.last_seen, host.control.control.lock
        for x, y in ((.06, -.05), (.065, 0.), (-.01, .055)):
            cmd = h.tick(None, pose={"p": [x, y, 4.]})
            self.assertEqual(cmd["reason"], "landmark_hold")
            self.assertEqual((cmd["anchor_seq"], cmd["anchor_t"]), (seq, stamp))
            self.assertAlmostEqual(cmd["anchor_age_s"], .2*h.i - stamp)
            self.assertAlmostEqual(np.dot(cmd["anchor_normal"], cmd["v"]), 0.)
            self.assertEqual(cmd["yaw_rate"], 0.)
            self.assertLessEqual(np.linalg.norm(cmd["v"]), .06 + 1.e-9)
            self.assertLess(np.dot(cmd["v"], [x, y, 0.]), 0.)
            self.assertFalse(cmd["arrived"])
        # 收到后仅隔 0.8 s，但距该图曝光已 0.95 s，必须停止。
        h.stopped(h.tick(None, pose={"p": [0., .06, 4.]}))
        self.assertEqual((memory.accepted, host.last_seen), (accepted, last_seen))
        self.assertIs(host.control.control.lock, lock)
        self.assertIsNone(host.control.first_match_at)

    def test_bands_speed_and_disable(self):
        h = self.setup_trial(hover_prediction_mps=.03, hover_speed_mps=.02)
        h.stopped(h.tick(None, pose={"p": [.03, .03, 3.94]}))
        for x in (.07, .025, -.061):
            cmd = h.tick(None, pose={"p": [x, .01, 3.98]})
            self.assertAlmostEqual(cmd["v"][0], -.02 * np.sign(x) if abs(x) > .04 else 0.)
            self.assertEqual(cmd["v"][1:], [0., 0.])
        h = self.setup_trial(hover_prediction_s=0.)
        h.stopped(h.tick(None, pose={"p": [.07, 0., 4.]}))

    def test_rejected_packets_and_strong_conflict_cannot_predict(self):
        for options in (dict(seq=1), dict(stamp=.3), dict(reason="disparity_conflict"),
                        dict(visible_conflict=True), dict(via="tentative"), dict(via="ambiguous")):
            with self.subTest(options=options):
                h = self.setup_trial()
                before = h.host.landmark.accepted
                h.stopped(h.tick(pose={"p": [.06, 0., 4.]}, **options))
                self.assertEqual(h.host.landmark.accepted, before)
                if "seq" not in options and "stamp" not in options:
                    h.stopped(h.tick(None, pose={"p": [.06, 0., 4.]}))

    def test_no_approach_prediction_and_manual_always_wins(self):
        h = test_pane_recheck.PaneRecheckTest()
        h.start()
        for _ in range(5):
            h.tick()
        self.assertTrue(h.host.landmark.trusted())
        self.assertEqual(h.host.stage, "APPROACH")
        h.stopped(h.tick(None, pose={"p": [.06, 0., 0.]}))
        h = self.setup_trial()
        self.assertEqual(h.tick(None, pose={"p": [.06, 0., 4.]})["reason"], "landmark_hold")
        h.stopped(h.tick(key="m", pose={"p": [.06, 0., 4.]}), "operator_takeover")
        self.assertFalse(h.host.landmark.valid)
        self.assertIsNone(h.host.landmark.reference)

    def test_no_hold_after_pose_jump_reset_speed_or_excessive_yaw(self):
        for extra in ({"reset": True}, {"reset_id": 2}, {"quality": .4},
                      {"v": [.25, 0., 0.]}, {"p": [.12, 0., 4.]}, {"yaw": 4.}):
            with self.subTest(extra=extra):
                h = self.setup_trial()
                pose = {"p": [.06, 0., 4.], **extra}
                h.stopped(h.tick(None, pose=pose))

    def test_search_credit_cannot_relax_station_keeping_guard(self):
        h = self.setup_trial()
        lm = h.host.landmark
        # 连续同格测量可沿漂移后的世界系搜索，不能靠累计漂移放宽运动界。
        _, c, n = lm.fixed
        lm.fixed = (lm.fixed[0], c + [.16, 0., 0.], n)
        self.assertTrue(lm.trusted())
        h.stopped(h.tick(None, pose={"p": [.06, 0., 4.]}))

    def test_filtered_lock_cannot_hide_raw_drift_outside_first_dock(self):
        h = self.setup_trial()
        for x in (.10, .11, .18):
            h.tick(center=[x, 0., 8.])
        self.assertLess(h.host.control.control.lock[1][0], .15)
        self.assertTrue(h.host.landmark.trusted())
        self.assertGreater(h.host.prediction_after, h.host.landmark.reference[0])
        h.stopped(h.tick(None, pose={"p": [-.01, 0., 4.]}))

    def test_keyframe_retry_requires_slow_near_locked_approach(self):
        h = test_pane_recheck.PaneRecheckTest()
        h.start()
        for j in range(1, 51):
            h.z = .08*j
            h.tick(pose={"v": [0., 0., .4]})
        host = h.host
        self.assertEqual(host.stage, "APPROACH")
        pose = dict(t=h.i*.2, dt=.2, p=[0., 0., 4.], v=[0.]*3, pose_ok=True, yaw=0.,
                    R=np.diag([1., -1., 1.]).tolist())
        self.assertFalse(host.pane_support(pose))
        lm = host.landmark
        lm._corners = np.array([[-.4, .7, 8.], [.4, .7, 8.], [.4, -.7, 8.], [-.4, -.7, 8.]])
        lm._corner_t = pose["t"]
        self.assertTrue(host.pane_support(pose)["near_locked"])
        self.assertFalse(host.pane_support(dict(pose, v=[0., 0., .15])))
        host.control.suspend()
        self.assertFalse(host.pane_support(pose))

    def test_weak_loss_does_not_add_or_erase_recheck_vote(self):
        h = self.setup_trial()
        h.stopped(h.tick("ambiguous"))
        h.stopped(h.tick(), "recheck_once")
        first, accepted = h.host.control.first_match_at, h.host.landmark.accepted
        h.i += 1
        t = .2 * h.i
        pose = dict(t=t, p=[0., 0., 4.], v=[0.]*3, dt=.2, pose_ok=True, yaw=0.,
                    R=np.diag([1., -1., 1.]).tolist())
        frame = dict(seq=h.i, t=t, via="lost", weak_ambiguity=True, obs={"seen": False},
                     fit_reason="no_quad", raw_quad=None)
        h.stopped(h.host.update(pose, frame))
        self.assertEqual(h.host.control.first_match_at, first)
        self.assertEqual(h.host.landmark.accepted, accepted)
        h.tick()
        self.assertFalse(h.host.control.rechecking)
        self.assertEqual(h.host.landmark.accepted, accepted + 1)

    def test_failed_weak_measurement_revokes_first_vote(self):
        for rejection in ("disparity_conflict", "current_view_conflict", "fit"):
            with self.subTest(rejection=rejection):
                h = self.setup_trial()
                h.stopped(h.tick("ambiguous"))
                h.stopped(h.tick(), "recheck_once")
                h.i += 1
                t = .2 * h.i
                pose = dict(t=t, p=[0., 0., 4.], v=[0.]*3, dt=.2, pose_ok=True, yaw=0.,
                            R=np.diag([1., -1., 1.]).tolist())
                frame = h.older(fit_reason=rejection)
                frame.update(via="stereo", stereo_only=True, weak_ambiguity=True, fit_reason=rejection)
                h.stopped(h.host.update(pose, frame))
                self.assertIsNone(h.host.control.first_match_at)
                h.stopped(h.tick(), "recheck_once")
                self.assertTrue(h.host.control.rechecking)

    @staticmethod
    def boxed_tick(h, *, preview=False, marked=True, z=4., **changes):
        # 模拟新的屏幕与 200 ms 前的送达曝光，左右目均有独立实测。
        frame = h.older(z=z, precise=True, hits=6, parallax=1., sigma_d=.02, sigma_a=.5,
                        center=[0., 0., 8.], normal=[0., 0., -1.])
        frame.update(fit_reason="fit", corner_source="stereo_lines", disp=[6.]*4,
                     right_quad=(np.asarray(frame["raw_quad"])-[6, 0]).tolist())
        frame.update(changes)
        h.i += 1
        pose = dict(t=.2*h.i, p=[0., 0., h.z], v=[0.]*3, dt=.2, pose_ok=True, yaw=0.,
                    R=np.diag([1., -1., 1.]).tolist())
        return h.host.update(pose, frame, visible_conflict=preview, visible_pane=not preview,
                             preview_ambiguous=preview and marked)

    def expired_lock(self, **changes):
        # 在旧档案的 3 秒边界注入两次独立曝光。
        h = self.setup_trial(hover_recovery_s=3.)
        h.stopped(h.tick("ambiguous"))
        for _ in range(12):
            h.stopped(h.tick(None))
        self.assertTrue(h.host.control.control.relocking)
        h.stopped(self.boxed_tick(h, **changes), "recheck_once")
        return h

    def test_expired_pair_can_retain_identity_only_during_new_box_ambiguity(self):
        h = self.expired_lock()
        link = h.host.control
        old = link.control.identity
        count = h.host.landmark.accepted
        capture = .2*h.i
        h.stopped(self.boxed_tick(h, preview=True))
        self.assertEqual(h.host.last_seen, capture)
        self.assertEqual(h.host.landmark.accepted, count)
        self.assertIs(link.control.identity, old)
        self.assertTrue(link.control.relocking)
        self.assertIsNone(link.first_match)
        h.stopped(h.tick(None))
        h.stopped(self.boxed_tick(h), "recheck_once")
        self.assertTrue(link.control.relocking)
        self.boxed_tick(h)
        self.assertFalse(link.control.relocking)
        self.assertFalse(link.rechecking)

    def test_first_exposure_needs_independent_support_too(self):
        for bad in (dict(z=4.25), dict(weak_ambiguity=True)):
            with self.subTest(bad=bad):
                h = self.expired_lock(**bad)
                original = h.host.last_seen
                h.stopped(self.boxed_tick(h, preview=True))
                self.assertEqual(h.host.last_seen, original)
                self.assertIsNone(h.host.control.first_match)
                h.stopped(h.tick(None), "recheck_timeout")

    def test_unverified_pair_cannot_prolong_identity(self):
        for bad in (dict(marked=False), dict(right_quad=None), dict(weak_ambiguity=True),
                    dict(z=4.25), dict(fit_reason="current_view_conflict"), dict(disp=[None]*4),
                    dict(stereo_only=True)):
            with self.subTest(bad=bad):
                h = self.expired_lock()
                original = h.host.last_seen
                h.stopped(self.boxed_tick(h, preview=True, **bad))
                self.assertEqual(h.host.last_seen, original)
                self.assertIsNone(h.host.control.first_match)
                h.stopped(h.tick(None), "recheck_timeout")
