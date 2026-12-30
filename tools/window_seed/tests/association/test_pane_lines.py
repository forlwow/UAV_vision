"""仅用内存中的校正双目，核对局部补角、右目佐证和单帧权限边界。"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from vb09.perception.window.config import WindowConfig
from vb09.perception.window.guidance_image import GuidanceObserver, _line_disparities
from vb09.perception.window.pane_lines import stereo_pane


CAMERA = (480, 320, 500., 240., 160., .06)
CLICK = (230, 160)


def scene():
    image = np.full((320, 480, 3), 215, np.uint8)
    cv2.rectangle(image, (77, 57), (383, 263), (30, 30, 30), -1)
    boxes = []
    for x in (80, 180, 280):
        cv2.rectangle(image, (x+4, 64), (x+96, 256), (100, 125, 145), -1)
        boxes.append([x, 60, x+100, 260])
    boxes.append([80, 60, 380, 260])
    return image, dict(boxes=boxes, scores=[.8, .65, .8, .95], min_box_px=24, items=[])


class PaneLinesTest(unittest.TestCase):
    def setUp(self):
        self.left, self.det = scene()
        self.right = np.roll(self.left, -7, axis=1)

    def test_local_stereo_uses_measured_disparity_and_unfiltered_index(self):
        for disparity in (3, 7, 12):
            with self.subTest(disparity=disparity):
                right = np.roll(self.left, -disparity, axis=1)
                self.det["scores"][0] = 0.
                q = stereo_pane(self.left, right, CAMERA, self.det, click_px=CLICK)
                self.assertEqual(q["index"], 1)
                self.assertIsNone(q["track"])
                self.assertEqual(q["corner_source"], "stereo_lines")
                self.assertAlmostEqual(q["stereo_depth_m"], 30./disparity, delta=.1)
                np.testing.assert_allclose(q["box"], [184, 64, 276, 256], atol=2)
                delta = np.subtract(q["raw_quad"], q["right_quad"])
                np.testing.assert_allclose(delta[:, 0], disparity, atol=.7)
                np.testing.assert_allclose(delta[:, 1], 0., atol=.7)

    def test_missing_or_wrong_right_view_cannot_supply_a_pane(self):
        for right in (np.zeros_like(self.right), self.left, np.roll(self.right, 8, axis=0),
                      np.roll(self.left, 8, axis=1)):
            self.assertIsNone(stereo_pane(self.left, right, CAMERA, self.det, click_px=CLICK))

    def test_no_semantic_support_or_only_a_merged_row(self):
        for boxes in ([], self.det["boxes"][-1:]):
            det = dict(boxes=boxes, scores=[.9]*len(boxes))
            self.assertIsNone(stereo_pane(self.left, self.right, CAMERA, det, click_px=CLICK))
        for click in ((180, 160), (280, 160), (230, 61), (-1, 160)):
            self.assertIsNone(stereo_pane(self.left, self.right, CAMERA, self.det, click_px=click))

    def test_partial_reflection_cannot_replace_a_divider(self):
        cv2.rectangle(self.left, (184, 184), (276, 256), (175, 170, 166), -1)
        right = np.roll(self.left, -7, axis=1)
        self.det["boxes"].append([184, 184, 276, 256])
        self.det["scores"].append(.99)
        pane = stereo_pane(self.left, right, CAMERA, self.det, click_px=(230, 218))
        if pane is not None:
            self.assertLess(pane["box"][1], 70.)

    def test_projection_only_limits_the_search(self):
        ref = (187, 70, 279, 250)
        result = stereo_pane(self.left, self.right, CAMERA, self.det, projected_box=ref)
        self.assertFalse(np.allclose(result["box"], ref))
        np.testing.assert_allclose(result["box"], [184, 64, 276, 256], atol=2)
        blank = np.zeros_like(self.left)
        self.assertIsNone(stereo_pane(blank, blank, CAMERA, self.det, projected_box=ref))
        with self.assertRaisesRegex(ValueError, "invalid_selection"):
            stereo_pane(self.left, self.right, CAMERA, self.det, click_px=CLICK, projected_box=ref)

    def test_one_view_cannot_lock_and_right_conflict_does_not_refresh_history(self):
        observer = GuidanceObserver(CAMERA)
        pane = stereo_pane(self.left, self.right, CAMERA, self.det, click_px=CLICK)
        pose = dict(t=1., dt=.2, pose_ok=True, p=[0.]*3, v=[0.]*3, yaw=0.,
                    R=np.diag([1., -1., 1.]).tolist())

        def observe(peer):
            return observer.observe(self.left, self.right, pose, pane["box"], pane["raw_quad"],
                                    corner_source="stereo_lines", right_quad=peer)

        obs, detail = observe(pane["right_quad"])
        self.assertEqual(detail["corner_source"], "stereo_lines")
        self.assertEqual(obs["hits"], 1)
        self.assertFalse(obs["precise"])
        old = observer.history.previous
        for peer in (None, np.asarray(pane["right_quad"]) + [0., 5.], pane["raw_quad"]):
            pose["t"] += .2
            obs, detail = observe(peer)
            self.assertEqual(detail["fit_reason"], "stereo_line_conflict")
            self.assertFalse(obs["seen"])
            self.assertIsNone(obs["z"])
            self.assertEqual(len(observer.fit.views), 1)
            self.assertIs(observer.history.previous, old)
            self.assertEqual(observer.history.stamp, 1.)

    def test_explicit_ncc_conflicts_do_not_become_fillable_missing_points(self):
        pane = stereo_pane(self.left, self.right, CAMERA, self.det, click_px=CLICK)
        pose = dict(t=1., dt=.2, pose_ok=True, p=[0.]*3, v=[0.]*3, yaw=0.,
                    R=np.diag([1., -1., 1.]).tolist())
        observer = GuidanceObserver(CAMERA)
        with patch("vb09.perception.window.stereo._edge_disparity", return_value=14.):
            obs, report = observer.observe(self.left, self.right, pose, pane["box"], pane["raw_quad"],
                                           corner_source="stereo_lines", right_quad=pane["right_quad"])
        self.assertEqual(report["disputed_corners"], list(range(4)))
        self.assertEqual(report["fit_reason"], "stereo_line_conflict")
        self.assertFalse(obs["seen"])
        self.assertFalse(observer.fit.views)
        self.assertIsNone(observer.history.previous)

    def test_site_settings_limit_click_and_reacquisition(self):
        cfg = WindowConfig(min_disp_px=10.)
        for kwargs in (dict(click_px=CLICK), dict(projected_box=self.det["boxes"][1])):
            self.assertIsNone(stereo_pane(self.left, self.right, CAMERA, self.det, cfg=cfg, **kwargs))
        q = np.array([[184., 64.], [276., 64.], [276., 256.], [184., 256.]])
        with self.assertRaisesRegex(ValueError, "stereo_line_conflict"):
            _line_disparities(self.left, self.right, q, q-[7., .5], [7.]*4, WindowConfig(max_y_px=.1))

    def test_missing_measurement_and_disagreement_are_distinct(self):
        q = np.array([[184., 64.], [276., 64.], [276., 256.], [184., 256.]])
        with patch("vb09.perception.window.guidance_image._match", return_value=[7.]*4):
            def checked(disp):
                return _line_disparities(self.left, self.right, q, q-[7., 0.], disp, WindowConfig())

            np.testing.assert_allclose(checked([7., 7., None, None]), [7.]*4)
            self.assertEqual(checked([7., 7., 7., 12.]), [7., 7., 7., None])
            with self.assertRaisesRegex(ValueError, "stereo_line_conflict"):
                checked([7., 7., 12., 12.])


if __name__ == "__main__":
    unittest.main()
