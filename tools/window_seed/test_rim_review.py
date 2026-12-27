"""真实像素合成的短窗与斜视复测回归，不读取场景真值或连接飞行端。"""
import unittest

import cv2
import numpy as np

if __package__:
    from . import run_session
else:
    import run_session
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.guidance_image import GuidanceObserver
from vb09.perception.window.stereo import remeasure_sides


CAMERA = (960, 540, 800., 480., 270., .06)


def _short_pane(pitch=0., right_error=0., width=.70, height=.22, rim=.05):
    """横移中观察 4 m 外的小窗。允许窗扇相对固定外框绕横轴倾斜。"""
    observer = GuidanceObserver(CAMERA)
    w, h, f, cx, cy, baseline = CAMERA
    x = np.array([-.5, .5, .5, -.5])
    y = np.array([-.5, -.5, .5, .5])
    z = 4. + np.sin(np.radians(pitch))*height*y
    vertical = height*np.cos(np.radians(pitch))*y
    for i in range(16):
        p = np.array([.02*i, 0., 0.])
        quads, images = [], []
        for offset in (0., baseline):
            inner = np.c_[width*x-p[0]-offset, vertical] * f/z[:, None] + [cx, cy]
            outer = np.c_[(width+2*rim)*x-p[0]-offset, vertical+rim*(y+.5)] * f/4. + [cx, cy]
            image = np.full((4*h, 4*w), 50, np.uint8)
            for points, value in ((outer, 180), (inner, 65)):
                cv2.fillConvexPoly(image, np.int32(np.rint(points*4)), value)
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            images.append(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
            quads.append(inner)
        left, right = quads
        box = np.r_[left.min(0), left.max(0)]
        pose = dict(t=.2*i, p=p, R=np.diag([1., -1., 1.]), pose_ok=True)
        yield observer.observe(*images, pose, box, left, corner_source="stereo_lines",
                               right_quad=right + [right_error, 0.], followed_edges=True)


class RimReviewTest(unittest.TestCase):
    def test_aligned_frame_only_updates_orientation_of_selected_short_pane(self):
        refined = [(obs, dbg) for obs, dbg in _short_pane()
                   if dbg.get("pose_review", {}).get("mode") == "frame_rim"]
        self.assertTrue(refined)
        for obs, dbg in refined:
            self.assertTrue(obs["precise"])
            self.assertLessEqual(obs["sigma_a"], WindowConfig().max_normal_sigma_deg)
            np.testing.assert_allclose(obs["center"], [0., 0., 4.], atol=.005)
            np.testing.assert_allclose(obs["normal"], [0., 0., -1.], atol=.005)
            size = np.ptp(dbg["corners_world_m"], axis=0)
            np.testing.assert_allclose(size[:2], [.70, .22], atol=.005)

    def test_fixed_frame_cannot_override_tilted_sash(self):
        frames = list(_short_pane(pitch=10., width=.775, height=.30, rim=.06))
        self.assertGreater(abs(frames[-1][0]["normal"][1]), .12)
        self.assertFalse(any(obs["precise"] for obs, _ in frames))

    def test_frame_cannot_override_inconsistent_measured_peer(self):
        frames = list(_short_pane(right_error=1.2))
        self.assertIn("center", frames[-1][0])
        self.assertFalse(any(obs["precise"] for obs, _ in frames))

    def test_equal_luminance_frame_requires_chroma_peer_and_slant_agreement(self):
        q = np.array([[340., 150.], [520., 150.], [520., 390.], [340., 390.]])
        left = np.full((540, 960, 3), [165, 100, 85], np.uint8)
        cv2.fillConvexPoly(left, np.int32(q), (60, 100, 125))
        right = np.roll(left, -6, axis=1)
        gray, other = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (left, right)]
        self.assertEqual(np.ptp(gray), 0)
        noisy = [5.3, 6.7, 5.3, 6.7]

        def retry(pair=(left, right), angle=0.):
            return remeasure_sides(gray, other, q, q-[6., 0.], noisy, CAMERA, WindowConfig(),
                                   color_pair=pair, slant=angle)

        self.assertIsNone(retry(pair=None))
        self.assertIsNone(retry(pair=(left, np.zeros_like(right))))
        self.assertIsNone(retry(angle=None))
        self.assertIsNone(retry(angle=30.))
        np.testing.assert_allclose(retry(), 6., atol=.05)
        noisy[0] = None
        self.assertIsNone(retry()[0])
        noisy[1] = None
        self.assertIsNone(retry())


if __name__ == "__main__":
    unittest.main()
