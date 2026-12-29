"""四边同向误差复核。只用合成投影，不访问设备或 Unity 真值。"""
import unittest
from unittest.mock import patch

import numpy as np

from vb09.perception.window.guidance_fit import GuidanceFit
from vb09.perception.window.guidance_image import GuidanceObserver


_CAMERA = (960, 540, 800., 480., 270., .06)
_ROT = np.diag([1., -1., 1.])


def _frame(i, *, step=.02, dy=0., edge=0., disp=12.):
    # 在 4 m 处的固定矩形，像面垂直共同平移与只错下沿分别施加。
    pos = np.array([i * step, 0., 0.])
    q = np.array([[380., 120.], [580., 120.], [580., 420.], [380., 420.]])
    q += [-200 * pos[0], dy]
    q[2:, 1] += edge
    return .2 * i, pos, _ROT, q, np.full(4, disp)


def _history(step=.02):
    fit = GuidanceFit(_CAMERA)
    for i in range(8):
        fit.add(*_frame(i, step=step))
    return fit


class TranslationReviewTest(unittest.TestCase):

    def test_requires_opt_in_and_raw_success_takes_priority(self):
        fit = _history()
        self.assertTrue(fit.add(*_frame(8), review_slant_deg=0.)["precise"])
        self.assertIsNone(fit.pose_review)
        with self.assertRaisesRegex(ValueError, "current_view_conflict"):
            fit.add(*_frame(9, dy=4.))
        self.assertIsNone(fit.pose_review)

    def test_adjusts_only_a_temporary_copy_and_rechecks_original_limits(self):
        fit = _history()
        old = [v.origin.copy() for v in fit.views]
        sample = _frame(8, dy=4.)
        out = fit.add(*sample, review_slant_deg=0.)
        self.assertTrue(out["precise"])
        audit = fit.pose_review
        self.assertEqual(audit["status"], "accepted")
        self.assertGreater(audit["raw_last_px"], fit.cfg.max_reprojection_px)
        self.assertLessEqual(audit["strict_p95_px"], fit.cfg.max_reprojection_px)
        self.assertLessEqual(audit["correction_px"], 1.5)
        self.assertLess(audit["correction_m"], .008)
        np.testing.assert_array_equal([v.origin for v in fit.views[:-1]], old)
        np.testing.assert_array_equal(fit.views[-1].origin, sample[1])
        np.testing.assert_array_equal(fit.views[-1].uv, sample[3])
        np.testing.assert_array_equal(fit.views[-1].disp, sample[4])

    def test_does_not_create_parallax(self):
        fit = _history(step=0.)
        out = fit.add(*_frame(8, step=0., dy=4.), review_slant_deg=0.)
        self.assertEqual(fit.pose_review["status"], "accepted")
        self.assertLess(out["parallax"], 1.e-5)
        self.assertFalse(out["precise"])

    def test_edge_swap_disparity_conflict_and_excess_jitter_fail_closed(self):
        for error in [dict(edge=5.), dict(disp=13.4), dict(dy=6.), dict(dy=5.)]:
            with self.subTest(error=error):
                fit = _history()
                with self.assertRaisesRegex(ValueError, "current_view_conflict"):
                    fit.add(*_frame(8, **error), review_slant_deg=0.)
                self.assertNotEqual(fit.pose_review["status"], "accepted")
                self.assertEqual(len(fit.views), 8)
                self.assertTrue(fit.add(*_frame(9))["precise"])
                self.assertIsNone(fit.pose_review)

    def test_rejected_correction_keeps_original_outlier_decision_and_raw_history(self):
        old, new = _history(), _history()
        for fit, angle in ((old, None), (new, -6.)):
            with self.assertRaisesRegex(ValueError, "current_view_conflict"):
                fit.add(*_frame(8, dy=4.), review_slant_deg=angle)
        self.assertEqual(new.pose_review["status"], "geometry_conflict")
        np.testing.assert_equal([v.stamp for v in new.views], [v.stamp for v in old.views])
        np.testing.assert_array_equal([v.uv for v in new.views], [v.uv for v in old.views])
        self.assertEqual(old.add(*_frame(9)), new.add(*_frame(9)))

    def _observe(self, source, followed, angle=0., *, docked=False, edges=4, disparity=None):
        model = GuidanceObserver(_CAMERA)
        model.fit = _history()
        t, p, rot, quad, ds = _frame(8, dy=4.)
        if disparity is not None:
            ds = np.asarray(disparity)
        sensors = dict(t=t, dt=.2, p=p, pose_ok=True, R=rot)
        blank = np.zeros((540, 960, 3), np.uint8)
        box = np.r_[quad.min(0), quad.max(0)]
        module = "vb09.perception.window.guidance_image."
        with patch(module + "_slant", return_value=angle), \
                patch(module + "match_window", return_value=ds.tolist()), \
                patch.object(model.history, "measure", return_value=(quad, dict(refined_edges=edges))):
            return model.observe(blank, blank, sensors, box, quad, corner_source=source,
                                 followed_edges=followed, docked_plugin=docked, right_quad=quad - [12., 0.])

    def test_missing_or_inconsistent_slant_does_not_upgrade_an_ordinary_rejection(self):
        for angle in (None, -5., -15.):
            obs, detail = self._observe("stereo_lines", True, angle)
            self.assertFalse(obs["precise"])
            self.assertEqual(detail["fit_reason"], "current_view_conflict")
            self.assertNotIn("center", obs)
            if angle is not None:
                self.assertEqual(detail["pose_review"]["status"], "geometry_conflict")

    def test_docked_plugin_translation_requires_four_measured_edges_and_inlier_disparities(self):
        for source in ("plugin", None):
            obs, detail = self._observe(source, False, docked=True)
            self.assertTrue(obs["precise"])
            self.assertEqual(detail["pose_review"]["mode"], "translation")
            self.assertEqual(detail["pose_review"]["status"], "accepted")
        for fault in (dict(edges=3), dict(disparity=[None, 12., 12., 12.]),
                      dict(disparity=[14., 12., 12., 12.]), dict(angle=None), dict(angle=-6.)):
            with self.subTest(fault=fault):
                obs, detail = self._observe("plugin", False, docked=True, **fault)
                self.assertFalse(obs["precise"])
                self.assertNotEqual(detail.get("pose_review", {}).get("status"), "accepted")

    def test_before_docking_only_current_tracked_stereo_lines_enable_review_and_logging(self):
        for source, followed in [("stereo_lines", False), (None, True), ("plugin", False)]:
            with self.subTest(source=source, followed=followed):
                obs, detail = self._observe(source, followed)
                self.assertFalse(obs["precise"])
                self.assertEqual(detail["fit_reason"], "current_view_conflict")
                self.assertNotIn("pose_review", detail)
        obs, detail = self._observe("stereo_lines", True)
        self.assertTrue(obs["precise"])
        self.assertEqual(detail["pose_review"]["status"], "accepted")


if __name__ == "__main__":
    unittest.main()
