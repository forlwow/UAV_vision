"""共偏反证不得借旧锁、延迟队列或单独的引导入口重新授权。"""
import unittest
from unittest.mock import patch

from tools.window_seed.tests.mission import test_far_queue, test_pane_recheck
from tools.window_seed.tests.geometry.test_far_plane import _GOOD
from tools.window_seed.tests.kit.test_guidance_link import fit, pose
from vb09.perception.window.guidance import WindowGuidance
from vb09.perception.window.guidance_link import Approach, compensate


def suspect():
    return dict(fit_evidence=dict(conflict=True, reason="peer_disagreement"),
                coarse_only=True, precise=False)


class StereoBiasGuardTest(unittest.TestCase):
    def test_delivered_does_not_vote_or_renew(self):
        h = test_pane_recheck.PaneRecheckTest()
        h.start()
        link = h.host.control
        old = link.control.lock
        prior = h.host.last_seen
        h.stopped(h.tick(**suspect()))
        self.assertIs(link.control.lock, old)
        self.assertEqual(h.host.last_seen, prior)
        self.assertTrue(link.rechecking)
        h.stopped(h.tick(), "recheck_once")
        self.assertIs(link.control.lock, old)
        self.assertGreater(h.tick()["v"][2], 0.)

    def test_bias_cannot_start_or_hide_short_range(self):
        h = test_pane_recheck.PaneRecheckTest()
        h.select()
        h.tick()
        h.tick()
        h.tick(key="k")
        prior = h.host.last_seen
        h.stopped(h.tick(**suspect()))
        self.assertEqual(h.host.last_seen, prior)
        self.assertIsNone(h.host.control)
        h.stopped(h.tick(z=2.7, **suspect()), "short_range")

    def test_compensated_duplicates_cannot_vote_twice(self):
        g = WindowGuidance()
        obs = fit(5, fit_evidence=dict(conflict=False, new_view=True, stamps=[0., .2, .4, .6, .8, 1.]))
        g.step(compensate(obs, pose(5)))
        original = g.lock
        for i in (6, 7):
            cmd = g.step(compensate(obs, pose(i)))
            self.assertEqual(cmd["reason"], "invalid_exposure")
            self.assertFalse(cmd["arrived"])
            self.assertIs(g.lock, original)
        self.assertFalse(g.arrival_votes)

    def test_invalid_history_must_not_lock_before_landmark_checks(self):
        for stamps in ([1.2]*6, [.1, .3, .5, .7, .9], None):
            h = test_pane_recheck.PaneRecheckTest()
            h.select()
            h.tick()
            h.tick()
            h.tick(key="k")
            bad = dict(conflict=False, new_view=False, stamps=stamps)
            h.stopped(h.tick(fit_evidence=bad))
            self.assertIsNone(h.host.control)
            self.assertEqual(h.host.landmark.accepted, 0)
            data = fit(6, fit_evidence=bad)
            self.assertEqual(WindowGuidance().step(data)["reason"], "stereo_bias")
            cmd, _, _ = Approach(dry_run=True).step(pose(7), [(1, data)], measured_quad=True)
            self.assertEqual(cmd["reason"], "stereo_bias")

    def test_standalone_link_and_guide_cannot_use_suspect_as_coarse(self):
        data = fit(1, center=[0., 0., 8.], z=8., **suspect())
        guide = WindowGuidance()
        self.assertEqual(guide.step(data)["reason"], "stereo_bias")
        self.assertFalse(guide.ranges or guide.lock)
        link = Approach(dry_run=True)
        cmd, _, _ = link.step(pose(2), [(1, data)], measured_quad=True)
        self.assertEqual(cmd["reason"], "stereo_bias")
        self.assertFalse(link.control.lock or link.coarse)

    def test_current_conflict_blocks_inflight_good_packet(self):
        queue = test_far_queue.FarQueueTest()
        queue.setUp()
        for i in range(3, 12):
            state = queue.step(i, _GOOD, confirm=7)
        self.assertGreater(state["command"]["v"][2], 0.)
        trial = queue.trial
        detect = trial._detect

        def veto(*args):
            result, image, eligible = detect(*args)
            image["obs"].update(suspect())
            image["fit_reason"] = "stereo_bias"
            return result, image, eligible

        with patch.object(trial, "_detect", side_effect=veto):
            blocked = queue.step(12, _GOOD, confirm=7, delay=.8)
        self.assertEqual(blocked["source_seq"], 10)
        for item in (blocked, queue.step(13, _GOOD, confirm=7)):
            self.assertFalse(item["evidence"]["motion_requested"])
            self.assertFalse(item["evidence"]["lock_updated"])
        taken = queue.step(14, _GOOD, confirm=None)
        self.assertFalse(taken["evidence"]["motion_requested"])


class CoarseAnchorTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.link = Approach(dry_run=True)
        self.link.origin = (None, None)
        self.link.coarse = .8, np.array([0., 0., 9.2])
        self.link.confirmed_point = np.array([0., 0., 8.5])
        self.img = fit(5, z=8.2, center=[0., 0., 8.6], precise=False,
                       fit_evidence=dict(conflict=False, new_view=False, stamps=[.2, .4, .6, .8, 1.]))

    def test_far_jitter_compares_independent_range_with_original_confirmation(self):
        self.assertTrue(self.link.matches_identity(self.img))
        self.assertTrue(self.link.matches_identity(dict(self.img, capture_t=1., t=1.2)))
        self.assertIsNone(self.link.control.lock)
        self.assertEqual(self.link.coarse[1][2], 9.2)

    def test_never_rescue_neighbor_stale_bias_missing_or_duplicate_measurements(self):
        for bad in (dict(z=7.3), dict(far_guide=True), dict(coarse_only=True), dict(identity_only=True),
                    dict(center=[.2, 0., 8.5]), dict(t=2.), dict(p=[.2, 0., 0.]),
                    dict(fit_evidence=None), dict(fit_evidence=dict(self.img["fit_evidence"], conflict=True)),
                    dict(fit_evidence=dict(self.img["fit_evidence"], stamps=[1.]*5))):
            self.assertFalse(self.link.matches_identity(dict(self.img, **bad)), bad)
        self.link.rechecking = True
        self.assertFalse(self.link.matches_identity(self.img))
        self.link.rechecking = False
        self.link.control.lock = self.link.coarse + ([0., 0., -1.],)
        self.assertFalse(self.link.matches_identity(self.img))

    def test_pending_stereo_counterevidence_preserves_only_same_pane_time(self):
        for kind in ("same", "missing", "shifted", "inconsistent", "weak"):
            h = test_pane_recheck.PaneRecheckTest()
            h.select()
            h.tick()
            h.tick()
            h.tick(key="k")
            h.i += 1
            both = h.older()
            both.update(fit_reason="disparity_conflict", weak_ambiguity=kind == "weak",
                        disp=[5., 5., 5., None], right_quad=[[x-5., y] for x, y in both["raw_quad"]])
            if kind == "missing":
                both.pop("right_quad")
            if kind == "shifted":
                both["obs"]["p"][0] = .20
            if kind == "inconsistent":
                both["right_quad"][0][1] += 4.
            last = h.host.last_seen
            before = list(h.host.ranges)
            h.stopped(h.host.update(pose(h.i), both))
            self.assertEqual(h.host.last_seen, h.i*.2 if kind == "same" else last)
            self.assertIsNone(h.host.control)
            self.assertEqual(h.host.stage, "PENDING")
            self.assertTrue(all(item in before for item in h.host.ranges))
