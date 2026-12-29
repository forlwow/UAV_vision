"""仅用合成双目校验分段重搜、测距互检和复核数据隔离。"""
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from .test_stereo import CAMERA, pair
else:
    from test_stereo import CAMERA, pair

from vb09.perception.window import edge_alignment, guidance_image as image
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.edge_alignment import measure_segments, review_segments


class EdgeAlignmentTest(unittest.TestCase):
    def setUp(self):
        self.cfg = WindowConfig()
        self.left, self.right, self.q, self.d = pair()
        self.peer = self.q.copy()
        self.peer[:, 0] -= self.d

    def test_measure_at_both_slants_and_pitch(self):
        for yaw in (-35., 0., 35.):
            for pitch in (-15., 0., 15.):
                with self.subTest(yaw=yaw, pitch=pitch):
                    left, right, q, d = pair(yaw, pitch)
                    samples = measure_segments(left, right, q, CAMERA, self.cfg)
                    np.testing.assert_allclose(samples, d, atol=.12)
                    ds = review_segments(left, right, q, [None]*4, samples, CAMERA, self.cfg)
                    np.testing.assert_allclose(ds, d, atol=.12)

    def test_narrow_color_gradient_restarts_full_search(self):
        original = edge_alignment._mutual

        def narrow_only(a, b, radius, limit, cfg):
            if a.ndim == 2:
                return np.full(len(a), np.nan)
            self.assertLess(radius + limit, a.shape[1] // 2)
            return original(a, b, radius, limit, cfg)

        with patch.object(edge_alignment, '_mutual', side_effect=narrow_only):
            d = measure_segments(self.left, self.right, self.q, CAMERA, self.cfg)
        np.testing.assert_allclose(d, self.d, atol=.12)

    def test_conflicting_channels_do_not_retry_as_missing(self):
        def conflict(a, b, radius, limit, cfg):
            self.assertEqual(a.ndim, 2, "矛盾段不可经窄带重试")
            return np.repeat([5., 5., 7.], len(a)//3)

        with patch.object(edge_alignment, "_mutual", side_effect=conflict):
            d = measure_segments(self.left, self.right, self.q, CAMERA, self.cfg)
        self.assertTrue(np.isnan(d).all())

    def test_vertical_disagreement_rejects_even_good_horizontal_profiles(self):
        left, right, q, expected = pair(0., 0.)
        shifted = np.roll(right, 8, axis=0)
        samples = measure_segments(left, shifted, q, CAMERA, self.cfg)
        np.testing.assert_allclose(samples, expected, atol=.12)
        self.assertIsNone(review_segments(left, shifted, q, [None]*4, samples, CAMERA, self.cfg))

    def test_missing_short_segment_never_inferred_from_other_end(self):
        self.right[:240, :360] = 32
        d = measure_segments(self.left, self.right, self.q, CAMERA, self.cfg)
        self.assertTrue(np.isnan(d[0]))
        np.testing.assert_allclose(d[1:], self.d[1:], atol=.12)
        self.right[:, :360] = 32
        d = measure_segments(self.left, self.right, self.q, CAMERA, self.cfg)
        self.assertTrue(np.isnan(d[[0, 3]]).all())
        self.assertIsNone(self.review(d))

    def test_blank_repeated_or_clipped_edges_are_not_measurements(self):
        stripe = np.empty_like(self.left)
        stripe[:] = np.where(np.arange(stripe.shape[1])[:, None] % 8 < 4, 20, 230)
        for a, b in [(self.left, self.left), (self.left, np.zeros_like(self.right)),
                     (stripe, np.roll(stripe, -5, axis=1))]:
            self.assertTrue(np.isnan(measure_segments(a, b, self.q, CAMERA, self.cfg)).all())
        q = self.q.copy()
        q[[0, 3], 0] = 4.
        self.assertTrue(np.isnan(measure_segments(self.left, self.right, q, CAMERA, self.cfg)[[0, 3]]).all())
        q[1] = q[0]
        self.assertTrue(np.isnan(measure_segments(self.left, self.right, q, CAMERA, self.cfg)).all())

    def test_misaligned_calibration_or_non_bgr_pair_is_rejected(self):
        for left, right in ((self.left[:, :, 0], self.right[:, :, 0]),
                            (self.left[:, 1:], self.right[:, 1:]),
                            (self.left, self.right[:, 1:]),
                            (self.left, self.right.astype(np.float32)), (None, None)):
            self.assertTrue(np.isnan(measure_segments(left, right, self.q, CAMERA, self.cfg)).all())

    def review(self, samples, old=None, peer=None):
        return review_segments(self.left, self.right, self.q, old or [None]*4, samples,
                               CAMERA, self.cfg, peer=peer)

    def test_consensus_requires_two_retained_2d_checks_and_compatible_old_measurements(self):
        self.assertIsNone(self.review(self.d, old=[self.d[0] + 2., None, None, None]))
        self.assertIsNone(self.review(self.d, peer=self.peer + [0., 2.]))
        self.assertIsNone(self.review(self.d, peer=self.peer + [3., 0.]))
        with patch('vb09.perception.window.plugin._match', return_value=[*self.d[:2], None, None]):
            self.assertIsNone(self.review(self.d))
            np.testing.assert_allclose(self.review(self.d, peer=self.peer), self.d)
            peer = self.peer.copy()
            peer[0, 0] -= 3.  # 两个 LK 中的一个已被右框剔除，另外三角只有一次二维支撑。
            self.assertIsNone(self.review(self.d, peer=peer))

    def observe(self, observer, **kwargs):
        pose = dict(t=.2, dt=.2, pose_ok=True, p=[0.]*3, v=[0.]*3, yaw=0., R=np.diag([1., -1., 1.]))
        return observer.observe(self.left, self.right, pose, np.r_[self.q.min(0), self.q.max(0)], self.q,
                                corner_source="stereo_lines", right_quad=self.peer, followed_edges=True, **kwargs)

    def test_line_measurements_precede_segment_fallback(self):
        for ncc in (list(self.d), [None]*4):
            obs = image.GuidanceObserver(CAMERA)
            with self.subTest(ncc=ncc), patch.object(image, "match_window", return_value=ncc), \
                    patch.object(image, "_match", return_value=list(self.d)), \
                    patch.object(image, "review_segments") as supplement, \
                    patch.object(obs.fit, "add", wraps=obs.fit.add) as add:
                _, detail = self.observe(obs)
                self.assertEqual(detail["fit_reason"], "collect")
                supplement.assert_not_called()
                self.assertNotIn("segment_used", detail)
                np.testing.assert_allclose(add.call_args.kwargs["review_segments"], self.d, atol=.12)

    def test_samples_cannot_confirm_their_own_measurement(self):
        obs = image.GuidanceObserver(CAMERA)
        lk = [*self.d[:2], None, None]
        with patch.object(image, "match_window", return_value=[None]*4), \
                patch.object(image, "_match", return_value=lk), \
                patch("vb09.perception.window.plugin._match", return_value=lk), \
                patch.object(obs.fit, "add", wraps=obs.fit.add) as add:
            _, detail = self.observe(obs)
            self.assertEqual(detail["fit_reason"], "collect")
            self.assertTrue(detail["segment_used"])
            self.assertIsNone(add.call_args.kwargs["review_segments"])

    def test_explicit_peer_disagreement_cannot_be_replaced_by_segments(self):
        for method in ("match_window", "_match"):
            obs = image.GuidanceObserver(CAMERA)
            conflict = [*self.d[:2], self.d[2] + 2., None]
            with self.subTest(method=method), \
                    patch.object(image, "match_window", return_value=conflict if method == "match_window" else [None]*4), \
                    patch.object(image, "_match", return_value=conflict if method == "_match" else [None]*4), \
                    patch.object(image, "review_segments") as supplement:
                _, detail = self.observe(obs)
                self.assertEqual(detail["fit_reason"], "stereo_line_conflict")
                supplement.assert_not_called()

    def test_remeasured_sides_cannot_confirm_with_overlapping_segments(self):
        observer = image.GuidanceObserver(CAMERA)
        with patch.object(image, "remeasure_sides", return_value=list(self.d)), patch.object(
                observer.fit, "add", wraps=observer.fit.add) as add:
            _, detail = self.observe(observer)
            self.assertIn("initial_disp", detail)
            self.assertIn("segment_disp", detail)
            self.assertIsNone(add.call_args.kwargs["review_segments"])

    def test_locked_or_disputed_view_cannot_use_segment_supplement(self):
        for changes in [dict(locked=True), dict(disputed_index=0)]:
            obs = image.GuidanceObserver(CAMERA)
            with patch.object(image, 'match_window', return_value=[None]*4), \
                    patch.object(image, 'review_segments') as supplement:
                self.observe(obs, **changes)
                supplement.assert_not_called()

    def test_slant_needs_stronger_peer_support_at_same_rows(self):
        for quality, offset, expected in [(.95, .5, True), (.84, .5, False), (.95, 4., False)]:
            observer = image.GuidanceObserver(CAMERA)
            votes = iter([(.70, 0., 15.), (quality, offset, 23.)])

            def fake_slant(gray, box, f, cx, support):
                score, dy, angle = next(votes)
                support.update(quality=score, rows=np.array([75., 300.])+dy)
                return angle

            with patch.object(image, '_slant', side_effect=fake_slant):
                result, detail = self.observe(observer)
            self.assertEqual('left_slant_deg' in detail, expected)
            if expected:
                self.assertAlmostEqual(result['angle'], 22., delta=.5)
            else:
                self.assertEqual(result['angle'], 15.)

    def test_bias_conflict_cannot_promote_a_rim_or_far_fit_or_seed(self):
        obs = image.GuidanceObserver(CAMERA)
        prev = obs.history.previous, obs.history.stamp
        conflict = dict(precise=True, recheck_eligible=True, corners_world_m=[[1., 0., 5.]]*4,
                        fit_evidence=dict(conflict=True), center=[0., 0., 5.], normal=[0., 0., -1.])
        with patch.object(obs.fit, 'add', return_value=conflict), patch.object(obs.rim, 'add') as rim, \
                patch.object(obs.far, 'add') as far:
            result, detail = self.observe(obs, far_guide=True)
        rim.assert_not_called()
        far.assert_not_called()
        self.assertIsNone(obs._seed)
        self.assertEqual((obs.history.previous, obs.history.stamp), prev)
        self.assertEqual(detail['fit_reason'], 'stereo_bias')
        self.assertFalse(result['precise'])
        self.assertTrue(result['coarse_only'])
        self.assertNotIn('corners_world_m', result)
        self.assertNotIn('recheck_eligible', result)


if __name__ == "__main__":
    unittest.main()
