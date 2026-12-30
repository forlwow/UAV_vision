"""斜视单窗局部极线匹配回归，不读取室外测试标注或运行任何飞行入口。"""
import unittest

import cv2
import numpy as np

if __package__:
    from tools.window_seed import run_session
else:
    import run_session
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.plugin import _match
from vb09.perception.window.stereo import _peak, match_window, remeasure_sides


CAMERA = [720, 480, 580., 360., 240., .08]


def pair(yaw=30., pitch=12.):
    """对已知倾角、俯仰的矩形，分别投影至两个同步、已校正的相机。"""
    w, h, f, cx, cy, baseline = CAMERA
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    a, b = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
    rot = np.array([[c, 0, s], [0., 1., 0], [-s, 0, c]]) @ np.array([[1., 0, 0], [0., a, -b], [0., b, a]])
    corners = np.array([[-.7, -.91, 0], [.7, -.91, 0], [.7, .91, 0], [-.7, .91, 0]])
    xyz = corners @ rot.T + [0., 0., 4.6]

    def render(x):
        q = (xyz[:, :2] - [x, 0]) * f / xyz[:, 2:] + [cx, cy]
        img = np.full((h, w, 3), 32, np.uint8)
        cv2.fillConvexPoly(img, np.rint(q * 16).astype(np.int32), (241, 241, 241),
                           lineType=cv2.LINE_AA, shift=4)
        return q.astype(np.float32), img

    q, left = render(0)
    qr, right = render(baseline)
    return left, right, q, q[:, 0] - qr[:, 0]


class StereoTest(unittest.TestCase):
    def setUp(self):
        self.cfg = WindowConfig()

    def test_independent_depths_under_yaw_and_pitch(self):
        for yaw in (-35., 0., 35.):
            for pitch in (-15., 0., 15.):
                with self.subTest(yaw=yaw, pitch=pitch):
                    left, right, q, d = pair(yaw, pitch)
                    values = match_window(left, right, q, self.cfg, CAMERA)
                    np.testing.assert_allclose(values, d, atol=.15)

    def test_local_shift_near_one_corner(self):
        left, right, q, d = pair()
        end = round(q[0, 1]) + 20
        # 靠近交点的纹理向右错一像素，下方同侧框条仍有独立观测。
        right[:end, :360] = np.roll(right[:end, :360], 1, axis=1)
        old = _match(left, right, q, self.cfg)
        self.assertGreater(abs(old[0] - d[0]), .6)
        got = match_window(left, right, q, self.cfg, CAMERA)
        np.testing.assert_allclose(got, d, atol=.15)

    def test_missing_frame_strip_is_not_inferred(self):
        left, right, q, d = pair()
        right[:200, :360] = 32
        got = match_window(left, right, q, self.cfg, CAMERA)
        self.assertIsNone(got[0])
        np.testing.assert_allclose(got[1:], d[1:], atol=.15)
        right[:, :360] = 32
        got = match_window(left, right, q, self.cfg, CAMERA)
        self.assertIsNone(got[0])
        self.assertIsNone(got[3])

    def test_disputed_scale_requires_new_independent_image_evidence(self):
        for yaw in (-30., 30.):
            left, right, q, d = pair(yaw)
            other = q.copy()
            other[:, 0] -= d
            a, b = left[:, :, 0].copy(), right[:, :, 0].copy()
            def retry(values, peer=other, image=b):
                return remeasure_sides(a, image, q, peer, values, CAMERA, self.cfg)
            self.assertIsNone(retry(d))
            noisy = (d + [.78, -.78, .78, -.78]).tolist()
            np.testing.assert_allclose(retry(noisy), d, atol=.15)
            self.assertIsNone(retry(noisy, image=np.zeros_like(b)))
            self.assertIsNone(retry(noisy, peer=other + [3., 0.]))
            noisy[0] = None
            self.assertIsNone(retry(noisy)[0])
            noisy[1] = None
            self.assertIsNone(retry(noisy))

    def test_does_not_accept_vertical_shift_blank_or_zero_disparity(self):
        left, right, q, _ = pair()
        for other in (np.roll(right, 6, axis=0), np.zeros_like(right), left):
            got = match_window(left, other, q, self.cfg, CAMERA)
            self.assertEqual(got, [None] * 4)

    def test_repeated_edges_have_no_unique_peak(self):
        stripe = np.tile(np.uint8([20, 20, 20, 20, 230, 230, 230, 230]), (48, 20))
        also = np.roll(stripe, -5, axis=1)
        self.assertIsNone(_peak(stripe, also, 90, 24, 15, 8, 32))

    def test_duplicate_corners_cannot_generate_valid_disparity(self):
        left, right, q, _ = pair()
        q[1] = q[0]
        self.assertEqual(match_window(left, right, q, self.cfg, CAMERA), [None] * 4)


if __name__ == "__main__":
    unittest.main()
