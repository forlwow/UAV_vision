"""远距粗引导与严格拟合的证据隔离。只用合成校正双目与曝光位姿。"""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from vb09.perception.window import guidance_image, stereo
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.multiview import _solve


_CAM = (960, 540, 800., 480., 270., .06)
_Q = np.array([[400., 190.], [560., 190.], [560., 350.], [400., 350.]])
_R = np.diag([1., -1., 1.])
_GOOD = [6.] * 4
_WEAK = [6., 48. / 8.3, 48. / 8.6, None]


class FarPlaneTest(unittest.TestCase):
    def setUp(self):
        self.observer = guidance_image.GuidanceObserver(_CAM)
        self.image = np.zeros((540, 960, 3), np.uint8)

    def feed(self, seq, values, *, q=_Q, peer=None, angle=0., far=True, **kwargs):
        pose = dict(t=seq * .2, p=[0., 0., 0.], R=_R, pose_ok=True)
        if peer is None:
            peer = q - [6., 0.]
        with patch.object(guidance_image, "match_window", return_value=list(values)), \
                patch.object(guidance_image, "_slant", return_value=angle), \
                patch.object(guidance_image, "_stereo_band", return_value=(None, 0)):
            return self.observer.observe(self.image, self.image, pose, np.r_[q.min(0), q.max(0)], q,
                                         corner_source="stereo_lines", right_quad=peer, far_guide=far, **kwargs)

    def warm(self):
        for i, values in enumerate((_GOOD, _WEAK, _GOOD, _WEAK)):
            obs, _ = self.feed(i, values, coarse_range=True)
            self.assertNotIn("far_guide", obs)

    def test_strict_collect_keeps_its_own_range_and_main_fit_wins(self):
        self.warm()
        obs, detail = self.feed(4, _GOOD)
        self.assertTrue(obs["far_guide"] and obs["coarse_only"] and detail["far_strict_range"])
        self.assertEqual((obs["z"], obs["hits"], detail["far_weak_frames"]), (8., 5, 2))
        self.assertFalse(obs["precise"])
        self.assertNotIn("recheck_eligible", obs)
        self.assertNotIn("corners_world_m", detail)
        self.assertEqual(len(self.observer.fit.views), 3)
        self.assertIsNot(self.observer.fit.views[-1], self.observer.far.samples[-1][0])
        self.assertEqual(obs["guard_plane"][0], [0., 0., 8.])
        self.assertGreaterEqual(obs["sigma_d"], .19)
        for i in (5, 6):
            obs, detail = self.feed(i, _GOOD)
        self.assertNotIn("far_guide", obs)
        self.assertNotIn("coarse_only", obs)
        self.assertEqual((obs["hits"], detail["fit_reason"]), (5, "fit"))
        np.testing.assert_allclose(obs["center"], [0., 0., 8.], atol=1.e-8)

    def test_weak_update_cannot_change_primary_views_seed_or_history(self):
        self.warm()
        m = self.observer
        before = m.fit.views, m.rim.fit.views, m.history.previous, m._seed
        obs, detail = self.feed(4, _WEAK)
        self.assertTrue(obs["far_guide"] and obs["coarse_only"])
        self.assertFalse(obs["precise"])
        self.assertNotIn("far_strict_range", detail)
        self.assertAlmostEqual(obs["z"], 8.3)
        self.assertAlmostEqual(detail["coarse_spread_m"], .6)
        for a, b in zip(before, (m.fit.views, m.rim.fit.views, m.history.previous, m._seed)):
            self.assertIs(a, b)
        self.assertTrue(np.isnan(m.far.samples[-1][0].disp[3]))
        self.assertEqual(self.feed(4, _WEAK)[1]["fit_reason"], "stale")
        self.assertEqual(len(m.far.samples), 5)

    def test_weighted_solution_moves_less_towards_noisy_depth(self):
        self.warm()
        obs, _ = self.feed(4, _GOOD)
        views = [v for v, _ in self.observer.far.samples]
        cfg = self.observer.fit.cfg
        plain = _solve(views, _CAM, cfg)
        self.assertLess(abs(obs["center"][2] - 8.), abs(plain["center_world_m"][2] - 8.))
        self.assertGreater(obs["sigma_a"], plain["normal_sigma_deg"])
        for bad in ([1.] * 4, [1.] * 4 + [.9], [1.] * 4 + [np.nan], [1.] * 4 + [np.inf]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid_sigma_scale"):
                _solve(views, _CAM, cfg, sigma_scale=bad)

    def test_no_authority_from_weak_only_or_after_long_gap(self):
        for i in range(8):
            obs, detail = self.feed(i, _GOOD if i == 0 else _WEAK)
            self.assertNotIn("far_guide", obs)
        self.assertEqual(detail["fit_reason"], "disparity_conflict")
        obs, _ = self.feed(20, _GOOD)
        self.assertNotIn("center", obs)
        self.assertEqual(len(self.observer.far.samples), 1)

    def test_weak_measurements_do_not_refresh_strict_support(self):
        self.warm()
        for i in range(4, 8):
            self.assertTrue(self.feed(i, _WEAK)[0]["far_guide"])
        self.assertNotIn("far_guide", self.feed(8, _WEAK)[0])

    def test_bad_reprojection_does_not_poison_next_view(self):
        self.warm()
        old = self.observer.far.samples
        obs, detail = self.feed(4, _WEAK, q=_Q + [12., 0.])
        self.assertNotIn("far_guide", obs)
        self.assertEqual(detail["fit_reason"], "disparity_conflict")
        self.assertIs(old, self.observer.far.samples)
        self.assertTrue(self.feed(5, _WEAK)[0]["far_guide"])

    def test_no_credit_for_a_dispute_trial_or_unverified_right_edge(self):
        self.warm()
        old = self.observer.far.samples
        for i, kw in enumerate((dict(disputed_index=3), dict(locked=True), dict(docked_plugin=True),
                                dict(review_only=True), dict(identity_review=True), dict(far=False),
                                dict(peer=_Q - [6., 1.3]), dict(peer=_Q - [6.8, 0.]),
                                dict(angle=None), dict(angle=9.))):
            with self.subTest(kw=kw):
                obs, _ = self.feed(i + 4, _WEAK, **kw)
                self.assertNotIn("far_guide", obs)
                self.assertIs(old, self.observer.far.samples)

    def test_conservative_lower_bound_and_disabled_budget(self):
        self.warm()
        with patch("vb09.perception.window.coarse_fit._lower", return_value=5.99):
            self.assertNotIn("far_guide", self.feed(4, _WEAK)[0])
        self.observer = guidance_image.GuidanceObserver(_CAM, replace(WindowConfig(), coarse_spread_m=.50))
        self.warm()
        self.assertNotIn("far_guide", self.feed(4, _GOOD)[0])
        self.assertFalse(self.observer.far.samples)

    def test_saturation_recheck_requires_both_eyes_and_the_original_three_corners(self):
        left = np.full_like(self.image, 120)
        left[190:351, 400:561] = [40, 100, 180]
        right = np.roll(left, -6, axis=1)

        def measure(peer, ds=(6., 6., 5.1, None)):
            return stereo.coarse_range_measurement(
                _Q, _Q - [6., 0.], [ds], _CAM, WindowConfig(), 0., far_pair=(left, peer))

        result = measure(right)
        self.assertEqual(result["source"], "saturation_edges")
        self.assertAlmostEqual(result["z"], 8., places=4)
        self.assertIsNone(result["disp"][3])
        inverse = np.full_like(left, [40, 100, 180])
        inverse[190:351, 400:561] = 120
        self.assertIsNone(measure(np.roll(inverse, -6, axis=1)))
        self.assertIsNone(measure(self.image))
        self.assertIsNone(measure(right, (6., 6., 5.1, 5.1)))
        self.assertIsNone(measure(right, (6., 6., None, None)))
        with patch.object(stereo, "_edge_disparity", return_value=None):
            self.assertIsNone(measure(right))
