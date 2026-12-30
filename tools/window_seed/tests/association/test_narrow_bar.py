"""低反差窄横档与后方纹理的双目关联回归。"""
import unittest

import cv2
import numpy as np

from tools.window_seed.tests.association import test_fragment_evidence as fragments
from vb09.perception.window.pane_competition import _blurred_bar


class NarrowBarTest(unittest.TestCase):
    def observe(self, width, blur=1.5):
        f = fragments.FragmentEvidenceTest()
        f.setUp()
        left = f.left.copy()
        right = np.roll(left, -6, axis=1)
        # 两格灰度相同。横档与外框视差 6 px，截断线下方的亮纹视差仅 4 px。
        for image, frame_dx, texture_dx in ((left, 0, 0), (right, -6, -4)):
            if width:
                cv2.rectangle(image, (180+frame_dx, 231-width), (300+frame_dx, 230), (34,)*3, -1)
            cv2.rectangle(image, (245+texture_dx, 231), (258+texture_dx, 295), (155,)*3, -1)
            image[:] = cv2.GaussianBlur(image, (13, 13), blur)
        result = f.observe(1.6, image=left, right=right, boxes=[f.box, [10, 10, 610, 410]],
                           scores=[.8, .8], items=[f.partial])
        return result, f

    def test_blurred_bar_cannot_renew_hidden_partial(self):
        for width in (6, 7, 8, 9, 10, 11, 21):
            with self.subTest(width=width):
                result, f = self.observe(width)
                self.assertEqual(result["via"], "ambiguous")
                self.assertIsNone(result["raw_quad"])
                self.assertFalse(f.a.review(1.6, "fit"))
                self.assertFalse(f.a.anchor(f.world, 1.6))
                self.assertEqual((f.a._last_supported, f.a.world_stamp), (1.4, 1.4))

    def test_same_background_without_bar_remains_eligible(self):
        result, _ = self.observe(0)
        self.assertEqual(result["via"], "yolo")
        self.assertTrue(result["background_cut"])

    def test_plateau_does_not_shift_with_focus(self):
        for blur in (1.15, 1.2, 1.25, 1.3, 1.65, 1.75):
            for width in (0, 6, 7):
                with self.subTest(blur=blur, width=width):
                    result, f = self.observe(width, blur)
                    if width:
                        self.assertEqual(result["via"], "ambiguous")
                        self.assertFalse(f.a.review(1.6, "fit"))
                        self.assertFalse(f.a.anchor(f.world, 1.6))
                    else:
                        self.assertTrue(result["background_cut"])

    def test_only_a_shared_plateau_can_veto(self):
        for sign in (-1., 1.):
            with self.subTest(sign=sign):
                profile = np.full((64, 100), 90.)
                profile[24] += sign*14.
                self.assertFalse(_blurred_bar(profile))
                profile[25:32] += sign*14.
                self.assertTrue(_blurred_bar(profile))
                # 两个反向过渡各有 85% 和 65% 支持，交集只有 50%。
                profile[:24, :15] += sign*14.
                profile[32:, 65:] += sign*14.
                self.assertFalse(_blurred_bar(profile))


if __name__ == "__main__":
    unittest.main()
