"""远距粗测距和短窗身份复核均不能建立精锁。全部输入为合成数据。"""
import unittest
from unittest.mock import patch

import numpy as np

from vb09.perception.window import guidance_fit, guidance_image, stereo
from vb09.perception.window.config import WindowConfig


_CAM = (960, 540, 800., 480., 270., .06)
_ROT = np.diag([1., -1., 1.])
_QUAD = np.array([[400., 190.], [560., 190.], [560., 350.], [400., 350.]])
_WEAK = [6., 48. / 8.3, 48. / 8.6, None]


class CoarseStereoTest(unittest.TestCase):
    def setUp(self):
        self.model = guidance_image.GuidanceObserver(_CAM)
        self.image = np.zeros((540, 960, 3), np.uint8)

    def observe(self, ds, t=1., *, coarse_range=True, peer=None, **kw):
        pose = dict(t=t, p=np.zeros(3), pose_ok=True, R=_ROT)
        with patch.object(guidance_image, "match_window", return_value=list(ds)), \
                patch.object(guidance_image, "_slant", return_value=0.), \
                patch.object(guidance_image, "_stereo_band", return_value=(None, 0)):
            return self.model.observe(
                self.image, self.image, pose, np.r_[_QUAD.min(0), _QUAD.max(0)], _QUAD,
                corner_source="stereo_lines", right_quad=_QUAD - [6., 0.] if peer is None else peer,
                coarse_range=coarse_range, **kw)

    def test_coarse_depth_does_not_enter_history_or_seed(self):
        self.observe([6.] * 4)
        old = self.model.history.previous, self.model._seed, self.model.fit.views
        obs, detail = self.observe(_WEAK, 1.2)
        self.assertTrue(obs["coarse_only"] and detail["coarse_only"])
        self.assertAlmostEqual(obs["z"], 8.3)
        self.assertAlmostEqual(detail["coarse_spread_m"], .6)
        self.assertAlmostEqual(detail["coarse_limit_m"], .75)
        self.assertFalse(obs["precise"] or obs["hits"])
        self.assertTrue({"center", "normal", "recheck_eligible"}.isdisjoint(obs))
        self.assertNotIn("corners_world_m", detail)
        self.assertIs(old[0], self.model.history.previous)
        self.assertEqual(self.model.history.stamp, 1.)
        self.assertIs(old[1], self.model._seed)
        self.assertIs(old[2], self.model.fit.views)
        self.assertEqual(len(self.model.fit.views), 1)
        self.assertEqual(self.observe(_WEAK, 1.2)[1]["fit_reason"], "stale")

    def test_strict_remeasurement_wins_before_any_fallback(self):
        with patch.object(stereo, "_edge_disparity", return_value=6.), \
                patch.object(guidance_image, "coarse_range_measurement") as coarse:
            obs, detail = self.observe(_WEAK)
        coarse.assert_not_called()
        self.assertFalse(obs.get("coarse_only"))
        self.assertEqual(detail["initial_disp"], _WEAK)
        self.assertEqual(detail["disp"], [6., 6., 6., None])
        self.assertEqual(obs["hits"], 1)

    def test_partial_and_identity_trials_do_not_refresh_any_geometry(self):
        for i in range(6):
            self.observe([6.] * 4, .2 * i)
        before = self.model.history.previous, self.model.fit.views, self.model._seed, self.model.rim.fit.views
        solve = guidance_fit._solve

        def try_fit(t, sigma, **kw):
            def supplied_sigma(*args, **kwargs):
                return dict(solve(*args, **kwargs), normal_sigma_deg=sigma, parallax_deg=1.)

            def new_rim(rim, *args):
                rim.fit.last_stamp = t
                rim.fit.views = list(rim.fit.views)

            with patch.object(guidance_fit, "_solve", side_effect=supplied_sigma), \
                    patch.object(guidance_image.RimReview, "add", new=new_rim):
                return self.observe([6.] * 4, t, followed_edges=True, locked=True, **kw)

        partial, detail = try_fit(1.2, 1.4, review_only=True)
        self.assertTrue(partial["precise"])
        self.assertNotIn("corners_world_m", detail)
        identity, detail = try_fit(1.4, 1.7, identity_review=True)
        self.assertTrue(identity["recheck_eligible"])
        self.assertFalse(identity["precise"])
        self.assertIs(self.model.history.previous, before[0])
        self.assertIs(self.model.fit.views, before[1])
        self.assertIs(self.model._seed, before[2])
        self.assertIs(self.model.rim.fit.views, before[3])
        self.assertIsNone(self.model.rim.fit.last_stamp)
        self.assertEqual(self.model.fit.last_stamp, 1.)
        self.assertEqual(self.model.history.stamp, 1.)
        strong, detail = try_fit(1.6, 1.4, identity_review=True)
        self.assertTrue(strong["precise"])
        self.assertIn("corners_world_m", detail)
        self.assertEqual(self.model.history.stamp, 1.6)
        self.assertEqual(self.model.rim.fit.last_stamp, 1.6)
        self.assertEqual(self.model._seed[0], 1.6)
        self.assertEqual(len(self.model.fit.views), len(before[1]) + 1)

    def test_remeasured_strip_can_rescue_failed_raw_measurement(self):
        with patch.object(stereo, "_edge_disparity", side_effect=np.repeat(_WEAK[:3], 2)), \
                patch.object(stereo, "_strip_measurements", return_value=[None] * 4):
            obs, detail = self.observe([6., 5.8, 5.2, None])
        self.assertTrue(obs["coarse_only"])
        self.assertEqual(detail["disp"], _WEAK)
        self.assertFalse(self.model.fit.views)

    def test_paired_edges_need_unique_same_polarity_on_both_eyes(self):
        gray = np.zeros((540, 960), np.uint8)
        gray[:, 400:560] = 180
        right = np.roll(gray, -6, axis=1)
        cfg = WindowConfig()
        raw = [6., 5.8, 5.2, None]

        def measure(image):
            return stereo.coarse_range_measurement(
                _QUAD, _QUAD - [6., 0.], [raw], _CAM, cfg, 0., images=(gray, image))

        result = measure(right)
        self.assertEqual(result["source"], "signed_edges")
        self.assertEqual(result["disp"], [6., 6., 6., None])
        self.assertIsNone(measure(255 - right))
        # 右图左窗棂上再插入一条反向强边。不能从两条相邻边中挑一条凑出平面。
        right[:, 396:410] = 0
        self.assertIsNone(measure(right))

    def test_off_by_default_locked_or_disputed_cannot_relax(self):
        for i, kw in enumerate((dict(coarse_range=False), dict(locked=True),
                                dict(docked_plugin=True), dict(disputed_index=3))):
            with self.subTest(kw=kw):
                obs, detail = self.observe(_WEAK, i + 1., **kw)
                self.assertEqual(detail["fit_reason"], "disparity_conflict")
                self.assertIsNone(obs["z"])
                self.assertFalse(obs.get("coarse_only"))

    def test_depth_scaled_limit_requires_one_consistent_plane(self):
        def measure(depths, shift=(6., 0.), angle=0., cfg=None):
            ds = [48. / d for d in depths] + [None] * (4 - len(depths))
            return stereo.coarse_range_measurement(
                _QUAD, _QUAD - shift, [ds], _CAM, cfg or WindowConfig(), angle)

        result = measure([7., 7.3, 7.55], (6.5, 0.))
        self.assertAlmostEqual(result["limit_m"], .55 * 7.3**2 / 48.)
        self.assertIsNone(measure([7., 7.3, 7.64], (6.5, 0.)))
        self.assertIsNone(measure([4., 4.3, 4.6], (11.2, 0.)))
        self.assertIsNone(measure([8., 8.3, 8.8]))
        self.assertIsNone(measure([8., 8., 8.6, 8.6]))
        self.assertIsNone(measure([8., 8.05, 8.48, 8.54]))
        self.assertIsNone(measure([8., 8.3, 8.6], cfg=WindowConfig(coarse_spread_m=.5)))
        for shift, angle in [((6., 1.1), 0.), ((5., 0.), 0.), ((6., 0.), None), ((6., 0.), 9.)]:
            self.assertIsNone(measure([8., 8.3, 8.6], shift, angle))


class ShortPaneTest(unittest.TestCase):
    @staticmethod
    def feed(fit, i, peer_error=None, step=.02):
        p = np.array([step * i, 0., 0.])
        q = (_QUAD - [480., 270.]) * [155. / 160., 60. / 160.] + [480. - 200. * p[0], 270.]
        peer = None
        if peer_error is not None:
            peer = q - [12., 0.]
            peer[1, 0] += peer_error
        return fit.add(.2 * i, p, _ROT, q, np.full(4, 12.), review_slant_deg=0., review_peer=peer)

    def test_right_vertical_edge_must_also_agree_with_gravity(self):
        for error in (0., 3.):
            fit = guidance_fit.GuidanceFit(_CAM)
            for i in range(12):
                out = self.feed(fit, i, error)
            self.assertEqual((fit.pose_review or {}).get("mode") == "upright", error == 0.)
            self.assertEqual(out["precise"], error == 0.)

    def test_recheck_flag_is_not_a_precise_fit_and_requires_other_gates(self):
        solve = guidance_fit._solve
        for sigma, step, precise, eligible in [(1.5, .02, True, False), (1.8, .02, False, True),
                                               (1.81, .02, False, False), (1.7, 0., False, False)]:
            def solve_with_sigma(*args, **kw):
                return dict(solve(*args, **kw), normal_sigma_deg=sigma)

            fit = guidance_fit.GuidanceFit(_CAM)
            with patch.object(guidance_fit, "_solve", side_effect=solve_with_sigma), \
                    patch.object(guidance_fit, "_stereo_review", side_effect=ValueError):
                for i in range(8):
                    out = self.feed(fit, i, peer_error=0., step=step)
            self.assertEqual(out["precise"], precise)
            self.assertEqual(bool(out.get("recheck_eligible")), eligible)
            self.assertNotIn("identity_only", out)

    def test_weak_identity_requires_current_right_vertical_edges(self):
        solve = guidance_fit._solve

        def weak(*args, **kwargs):
            return dict(solve(*args, **kwargs), normal_sigma_deg=1.7)

        for peer_error in (None, 3.):
            fit = guidance_fit.GuidanceFit(_CAM)
            with patch.object(guidance_fit, "_solve", side_effect=weak):
                for i in range(8):
                    out = self.feed(fit, i, peer_error)
            self.assertFalse(out.get("recheck_eligible"))

    def test_both_sides_need_support_independently_of_gravity(self):
        fit = guidance_fit.GuidanceFit(_CAM)
        self.feed(fit, 0, peer_error=0.)
        v = fit.views[-1]
        peer = v.uv - [12., 0.]
        peer[[0, 3], 0] += 1.2
        self.assertFalse(guidance_fit._identity_edges(v, peer, _CAM, fit.cfg))
        peer[3, 0] -= 1.2
        self.assertTrue(guidance_fit._identity_edges(v, peer, _CAM, fit.cfg))
