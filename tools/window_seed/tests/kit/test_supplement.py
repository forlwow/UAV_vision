"""局部竖框缺失时的右目补匹配。只使用合成双目图。"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

if __package__:
    from tools.window_seed import run_session
else:
    import run_session
from vb09.perception.window import stereo
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.locate import estimate


class SupplementTest(unittest.TestCase):
    camera = (420, 320, 580., 210., 160., .08)
    cfg = WindowConfig()

    def setUp(self):
        self.q = np.float32([[95, 50], [325, 50], [325, 270], [95, 270]])
        self.left = np.full((320, 420, 3), 22, np.uint8)
        cv2.rectangle(self.left, (95, 50), (325, 270), (227,) * 3, 4)
        # 顶部两角仍清楚，往下两段竖框失去对比度，不足三处有效取样。
        self.left[70:148] = 22
        self.right = np.roll(self.left, -10, axis=1)

    def measure(self):
        return stereo.match_window(self.left, self.right, self.q, self.cfg, self.camera)

    def test_lost_strips_but_observed_corners(self):
        np.testing.assert_allclose(self.measure(), 10., atol=.03)
        self.right[:95, :210] = 22
        values = self.measure()
        self.assertIsNone(values[0])
        np.testing.assert_allclose(values[1:], 10., atol=.03)

    def test_three_edges_suffice_without_supplement(self):
        cv2.line(self.left, (325, 68), (325, 150), (227,) * 3, 4)
        self.right = np.roll(self.left, -10, axis=1)
        values = self.measure()
        self.assertIsNone(values[0])
        np.testing.assert_allclose(values[1:], 10., atol=.03)

    def test_no_edge_support_disallows_corner_only_estimate(self):
        self.left[161:251] = self.right[161:251] = 22
        self.assertEqual(self.measure(), [None] * 4)

    def test_clipped_patch_is_not_padded(self):
        self.left = np.roll(self.left, -41, axis=0)
        self.right = np.roll(self.right, -41, axis=0)
        self.q[:, 1] -= 41
        self.assertEqual(self.measure()[:2], [None, None])

    def test_duplicate_patch_in_either_eye_blocks_match(self):
        for side in ("left", "right"):
            with self.subTest(side=side):
                image = getattr(self, side)
                original = image.copy()
                # 重复峰在左图时，正向搜索仍然唯一，反向搜索必须能拒绝。
                dx, offset = (29, 0) if side == "left" else (-29, -10)
                for x in (95 + offset, 325 + offset):
                    image[:93, x - 16 + dx:x + 16 + dx] = original[:93, x - 16:x + 16]
                self.assertEqual(self.measure()[:2], [None, None])
                image[:] = original

    def test_no_lk_or_disagreement_never_fills(self):
        with patch.object(stereo, "_match", return_value=[None, 10.5, 10., 10.]):
            self.assertEqual(self.measure()[:2], [None, None])

    def test_conflicting_edge_measurement_is_not_replaced(self):
        with patch.object(stereo, "_edge_disparity", side_effect=[14., None, 10., 10.]):
            values = self.measure()
        self.assertIsNone(values[0])
        np.testing.assert_allclose(values[1:], 10., atol=.03)

    def test_wrong_plane_at_two_corners_blocks_geometry(self):
        # 两个新图块都错到旁边，独立图像检查可能一致，单帧几何仍须拒绝。
        self.right[:95] = np.roll(self.right[:95], -5, axis=1)
        candidate = dict(quad=self.q, disp=self.measure())
        np.testing.assert_allclose(candidate["disp"], [15., 15., 10., 10.], atol=.03)
        with self.assertRaisesRegex(ValueError, "disparity_conflict"):
            estimate(candidate, self.camera, self.cfg)


if __name__ == "__main__":
    unittest.main()
