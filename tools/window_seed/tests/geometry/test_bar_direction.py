"""基于双目像素的同棂方向复测。覆盖四条边、真实开扇和弱证据的权限边界。"""
import unittest

import cv2
import numpy as np

from vb09.perception.window.guidance_fit import GuidanceFit
from vb09.perception.window.multiview import _direction_sigmas
from vb09.perception.window.pane_rim import RimReview
from vb09.perception.window.rim_edges import bar_candidates


_CAMERA = (960, 540, 800., 480., 270., .06)
_ROT = np.diag([1., -1., 1.])
_UNIT = .5*np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])


def _sequence(side, *, pitch=0., bad_peer=False, divider=False, slant_error=0., frames=9):
    """短窗有一根竖棂内侧倾斜。高窗有一条短横边的原始交点偏移。"""
    axis = side//2
    size = np.array([60., 155.] if axis else [155., 60.])
    ends = ([0, 3], [1, 2], [0, 1], [3, 2])[side]
    x, y = (_UNIT*size/200.).T
    z = 4.+np.sin(np.radians(pitch))*y
    fit = GuidanceFit(_CAMERA)
    rim = RimReview(_CAMERA, fit.cfg)
    for i in range(frames):
        p = np.array([.01*i, 0., 0.])
        angle = float(np.degrees(np.arctan(p[0]/4.))+slant_error)
        true = np.c_[x-p[0], np.cos(np.radians(pitch))*y]*800./z[:, None]+[480., 270.]
        disp = 48./z
        left = true.copy()
        if not pitch:
            left[ends, axis] += np.array([-1., 1.])*(.55 if axis else .86)
        right = left-np.c_[disp, np.zeros(4)]
        outer = _UNIT*(size+20.)+[480.-200.*p[0], 270.]
        gray = np.full((1080, 1920), 40, np.uint8)
        for q, level in ((outer, 150), (true if axis else left, 30)):
            cv2.fillConvexPoly(gray, np.int32(np.round(q*2)), level)
        if divider:
            row = int(2*true[3, 1])+10
            cv2.line(gray, (0, row), (1919, row), 15, 2)
        gray = cv2.resize(gray, (960, 540), interpolation=cv2.INTER_AREA)
        peer = np.roll(gray, -12, axis=1)
        if bad_peer:
            peer = 255-peer
        obs = dict(t=.2*i, angle=angle)
        out = fit.add(obs["t"], p, _ROT, left, disp, review_peer=right, review_slant_deg=angle)
        before = out.copy()
        images = [cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) for im in (gray, peer)]
        review = rim.add(*images, gray, peer, left, right, obs, p, _ROT, out, fit.views)
    return before, out, review, fit


class BarDirectionTest(unittest.TestCase):
    def test_each_side_preserves_original_geometry_and_braking_veto(self):
        for side, name in enumerate(("left", "right", "top", "bottom")):
            with self.subTest(edge=name):
                before, out, review, fit = _sequence(side)
                self.assertEqual((review["mode"], review["edge"]), ("bar_direction", name))
                self.assertGreater(review["free_angle_deg"], 4.)
                np.testing.assert_allclose(out["normal"], [0., 0., -1.], atol=1.e-5)
                self.assertTrue(out["coarse_only"])
                self.assertFalse(out["precise"] or out.get("recheck_eligible"))
                self.assertEqual(out["guard_plane"], [before["center"], before["normal"]])
                for key in ("center", "corners_world_m", "hits"):
                    self.assertEqual(out[key], before[key])
                for key in ("sigma_d", "sigma_a", "sigma_yaw", "sigma_pitch"):
                    self.assertGreaterEqual(out[key], before[key])
                self.assertLessEqual(out["parallax"], before["parallax"])
                self.assertEqual(before["sigma_pitch"] > before["sigma_yaw"], side < 2)
                # 四角原测量仍存放在主历史里。临时副本仅改斜率，边的中点和视差不变。
                (trial, _), = bar_candidates(fit.views, fit.cfg, vertical=side < 2)
                for v, alt in zip(fit.views, trial):
                    self.assertGreater(np.max(abs(v.uv-alt.uv)), .5)
                    np.testing.assert_allclose(alt.uv.mean(0), v.uv.mean(0))
                    np.testing.assert_array_equal(alt.disp, v.disp)

    def test_tilted_sash_cannot_borrow_fixed_outer_frame(self):
        for pitch in (-9., 9.):
            with self.subTest(pitch=pitch):
                before, out, review, _ = _sequence(1, pitch=pitch)
                self.assertIsNone(review)
                self.assertEqual(out, before)
                self.assertAlmostEqual(out["normal"][1], -np.sin(np.radians(pitch)), places=4)

    def test_conflicts_and_missing_history_keep_raw_solution(self):
        for kw in (dict(bad_peer=True), dict(divider=True), dict(slant_error=12.), dict(frames=4)):
            with self.subTest(kw=kw):
                before, out, review, _ = _sequence(3, **kw)
                self.assertIsNone(review)
                self.assertEqual(out, before)

    def test_orientation_uncertainties_follow_world_vertical(self):
        covariance = np.diag(np.radians([2., 3., 4.])**2)
        np.testing.assert_allclose(_direction_sigmas(np.array([0., 0., -1.]), covariance, 1), [3., 2.])
        np.testing.assert_allclose(_direction_sigmas(np.array([1., 0., 0.]), covariance, 2), [4., 3.])
        self.assertEqual(_direction_sigmas(np.array([0., 1., 0.]), covariance, 1), (180., 180.))


if __name__ == "__main__":
    unittest.main()
