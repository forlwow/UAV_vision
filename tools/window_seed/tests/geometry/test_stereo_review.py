"""跟边后才允许的双目复核，输入完全由内存合成。"""
import unittest
from unittest.mock import patch

import numpy as np

from vb09.perception.window.guidance_fit import GuidanceFit
from vb09.perception.window.guidance_image import GuidanceObserver


_CAM = (960, 540, 800., 480., 270., .06)
_ROT = np.diag([1., -1., 1.])


def _sample(i, dy=0., bottom=0., size=(200., 300.), roll=0., step=.02):
    p = np.array([i * step, 0., 0.])
    q = .5 * np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]) * size
    c, s = np.cos(roll), np.sin(roll)
    q = q @ [[c, s], [-s, c]] + [480. - 200. * p[0], 270. + dy]
    q[2:, 1] += bottom
    return .2 * i, p, _ROT, q, np.full(4, 12.)


def _feed(fit, i, *, peer=(12., 0.), slant=0., **kw):
    data = _sample(i, **kw)
    measured = None if peer is None else data[3] - peer
    return fit.add(*data, review_slant_deg=slant, review_peer=measured)


class StereoReviewTest(unittest.TestCase):
    def test_short_tilted_pane_keeps_free_normal(self):
        for pitch in (10., -15.):
            angle = np.radians(pitch)
            x = np.array([-.3875, .3875, .3875, -.3875])
            y = np.array([-.15, -.15, .15, .15])
            z = 4. + np.sin(angle) * y
            fit = GuidanceFit(_CAM)
            for i in range(12):
                p = np.array([i * .02, 0., 0.])
                q = np.column_stack((x-p[0], np.cos(angle)*y))*800./z[:, None] + [480., 270.]
                d = 48. / z
                out = fit.add(.2*i, p, _ROT, q, d,
                              review_slant_deg=np.degrees(np.arctan(p[0]/4.)),
                              review_peer=q - np.column_stack((d, np.zeros(4))))
            self.assertFalse(out["precise"])
            self.assertAlmostEqual(abs(out["normal"][1]), abs(np.sin(angle)), places=4)

    def test_disputed_disparity_never_reenters_geometry(self):
        image = np.zeros((540, 960, 3), np.uint8)
        t, p, rot, q, ds = _sample(1)
        for index in (2, 4, -1, True):
            model = GuidanceObserver(_CAM)
            with patch("vb09.perception.window.guidance_image.match_window", return_value=ds.tolist()):
                obs, detail = model.observe(
                    image, image, dict(t=t, p=p, R=rot, pose_ok=True), np.r_[q.min(0), q.max(0)], q,
                    corner_source="stereo_lines", right_quad=q - [12., 0.], followed_edges=True,
                    disputed_index=index)
            if index == 2:
                self.assertEqual(detail["disputed_corners"], [2])
                self.assertIsNone(detail["disp"][2])
                self.assertTrue(np.isnan(model.fit.views[-1].disp[2]))
                self.assertIsNone(model.fit.views[-1].peer_y)
            else:
                self.assertEqual(detail["fit_reason"], "stereo_line_conflict")
                self.assertFalse(obs["seen"])
                self.assertFalse(model.fit.views)

    def test_common_shift_keeps_raw_views_and_does_not_create_parallax(self):
        for step in (0., .02):
            fit = GuidanceFit(_CAM)
            for i in range(8):
                _feed(fit, i, step=step)
            state = _feed(fit, 8, dy=6., step=step)
            self.assertEqual(fit.pose_review["mode"], "stereo_jitter")
            self.assertEqual(state["precise"], step > 0.)
            self.assertLess(fit.pose_review["shape_last_px"], .01)
            expected = _sample(8, dy=6., step=step)
            np.testing.assert_array_equal(fit.views[-1].uv, expected[3])
            np.testing.assert_array_equal(fit.views[-1].origin, expected[1])

    def test_cannot_absorb_bad_edges_disagreement_or_arbitrary_motion(self):
        for change in (dict(bottom=5.), dict(peer=None), dict(peer=(14., 0.)),
                       dict(peer=(12., 1.2)), dict(dy=10.), dict(slant=-8.),
                       dict(slant=None)):
            with self.subTest(change=change):
                fit = GuidanceFit(_CAM)
                for i in range(8):
                    _feed(fit, i)
                with self.assertRaisesRegex(ValueError, "current_view_conflict"):
                    _feed(fit, 8, **{"dy": 6., **change})
                self.assertEqual(len(fit.views), 8)
                self.assertTrue(_feed(fit, 9)["precise"])

    def test_upright_requires_weak_short_edges_and_gravity_consistency(self):
        for size, roll, apply in [((155., 60.), 0., True), ((155., 60.), .12, False),
                                  ((180., 100.), 0., False), ((60., 155.), 0., False)]:
            with self.subTest(size=size, roll=roll):
                fit = GuidanceFit(_CAM)
                for i in range(12):
                    out = _feed(fit, i, size=size, roll=roll)
                self.assertEqual((fit.pose_review or {}).get("mode") == "upright", apply)
                if apply:
                    self.assertTrue(out["precise"])
                    np.testing.assert_allclose(out["normal"], [0., 0., -1.], atol=1.e-6)

    def test_conflict_rolls_back_measurement_history_and_allows_only_band_depth(self):
        n = "vb09.perception.window.guidance_image."
        image = np.zeros((540, 960, 3), np.uint8)
        t, p, rot, quad, ds = _sample(1)
        pose = dict(t=t, p=p, R=rot, pose_ok=True)
        box = np.r_[quad.min(0), quad.max(0)]
        for depth in (None, 4.5):
            model = GuidanceObserver(_CAM)
            old = (image[:, :, 0], _sample(0)[3])
            model.history.previous, model.history.stamp = old, 0.
            with patch(n + "_stereo_band", return_value=(depth, 5)), \
                    patch(n + "match_window", return_value=ds.tolist()), \
                    patch.object(model.fit, "add", side_effect=ValueError("current_view_conflict")):
                obs, detail = model.observe(image, image, pose, box, quad, corner_source="stereo_lines",
                                            right_quad=quad - [12., 0.], followed_edges=True)
            self.assertEqual(detail["fit_reason"], "current_view_conflict")
            self.assertEqual(obs["z"], depth)
            self.assertIs(model.history.previous, old)
            self.assertEqual(model.history.stamp, 0.)
            self.assertNotIn("center", obs)


if __name__ == "__main__":
    unittest.main()
