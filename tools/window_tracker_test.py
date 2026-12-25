"""本地单窗跟踪离线回归。合成双目已校正，不连接图传、ROS 或飞机。"""
import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.locate import estimate
from vb09.perception.window.tracker import LocalWindowTracker
from vb09.perception.window.wire import WindowFrame, frame_from_msg, frame_to_msg


CAMERA = [800, 480, 600., 400., 240., .06]


def render(z=5., yaw=0., x=0., offsets=(0.,)):
    """米制 1.2 × 1 m 窗，透视投影到两眼，按像素亚采样画实心窗格。"""
    a = math.radians(yaw)
    c, s = math.cos(a), math.sin(a)
    w, h, f, cx, cy, baseline = CAMERA
    uv = np.array([[-.6, -.5], [.6, -.5], [.6, .5], [-.6, .5]])
    images = []
    for shift in (0., baseline):
        image = np.full((h, w, 3), 24, np.uint8)
        for k, offset in enumerate(offsets):
            xyz = (uv + [offset, 0.]) @ np.array([[c, 0., -s], [0., 1., 0.]])
            xyz += [x - shift, 0., z]
            q = f * xyz[:, :2] / xyz[:, 2:] + [cx, cy]
            if k == 0 and shift == 0:
                seed = dict(idx=7, boundary="frame_outer", quad=q.tolist(), score=.95)
            cv2.fillConvexPoly(image, np.rint(q * 16).astype(np.int32),
                               (195, 210, 225), lineType=cv2.LINE_AA, shift=4)
        images.append(image)
    return images[0], images[1], seed


class LocalWindowTrackerTest(unittest.TestCase):
    def setUp(self):
        self.cfg = WindowConfig()
        self.tracker = LocalWindowTracker(self.cfg)

    def test_continuous_stereo_oblique(self):
        for angle in (-32., 0., 30.):
            left, _, seed = render(5.1, angle)
            self.tracker.seed(left, seed)
            # 调用方复用缓存不应损坏种子。
            left[:] = 0
            seed["quad"][0][0] = 0
            a = math.radians(angle)
            normal = [-math.sin(a), 0., -math.cos(a)]
            for i in range(21):
                z, x = 5. - i * .1, .005 * i
                L, R, expected = render(z, angle, x)
                c = self.tracker.update(L, R)
                self.assertEqual((c["idx"], c["boundary"], c["score"]), (0, "frame_outer", None))
                self.assertNotIn("target", c)
                np.testing.assert_allclose(c["quad"], expected["quad"], atol=1.)
                fr = WindowFrame(camera=CAMERA, t=1. + i * .08, cands=[c])
                cand = frame_from_msg(frame_to_msg(fr)).cands[0]
                measured = estimate(cand, CAMERA, self.cfg)
                np.testing.assert_allclose(measured["center_rect_m"], [x, 0., z], atol=.12)
                self.assertGreater(np.dot(measured["normal_rect"], normal), math.cos(math.radians(4.)))

    def test_repeated_windows_and_occlusion(self):
        row = (-.8, .8)
        L, _, seed = render(offsets=row)
        self.tracker.seed(L, seed)
        L, R, expected = render(x=.05, offsets=row)
        c = self.tracker.update(L, R)
        np.testing.assert_allclose(c["quad"], expected["quad"], atol=.2)
        # 遮掉选中窗，另一扇外观完全相同。禁止全图重搜、自动改选或沿用旧状态。
        L2, R2, _ = render(x=.05, offsets=(.8,))
        with self.assertRaises(ValueError):
            self.tracker.update(L2, R2)
        with self.assertRaisesRegex(ValueError, "not_seeded"):
            self.tracker.update(L, R)

    def test_lost_or_wrong_stereo_never_reuses_old_disparity(self):
        L, R, seed = render()
        for bad in (np.zeros_like(R), L, L[:, :-2], R[:, :, 0], R.astype(float)):
            self.tracker.seed(L, seed)
            self.tracker.update(L, R)
            with self.assertRaises(ValueError):
                self.tracker.update(L, bad)
            with self.assertRaisesRegex(ValueError, "not_seeded"):
                self.tracker.update(L, R)

    def test_seed_validation_and_reset(self):
        L, R, seed = render()
        for bad in ({"bbox": [0, 1, 2, 4]}, dict(seed, boundary="box"),
                    dict(seed, quad=seed["quad"][::-1]), dict(seed, quad=[[np.nan, 0]] * 4),
                    dict(seed, quad=[[0, 17]] * 4), dict(seed, quad=[])):
            self.tracker.seed(L, seed)
            with self.assertRaises(ValueError):
                self.tracker.seed(L, bad)
            with self.assertRaisesRegex(ValueError, "not_seeded"):
                self.tracker.update(L, R)
        with self.assertRaisesRegex(ValueError, "weak_corner"):
            self.tracker.seed(np.zeros_like(L), seed)
        self.tracker.seed(L, seed)
        self.tracker.reset()
        with self.assertRaisesRegex(ValueError, "not_seeded"):
            self.tracker.update(L, R)

    def test_corner_lost_or_large_step(self):
        L, R, seed = render()
        self.tracker.seed(L, seed)
        moved, right, _ = render(x=.4)
        with self.assertRaises(ValueError):
            self.tracker.update(moved, right)
        self.tracker.seed(L, seed)
        L[:220, :370] = 24
        with self.assertRaises(ValueError):
            self.tracker.update(L, R)


if __name__ == "__main__":
    unittest.main(verbosity=2)
