"""仅用内存投影和图像的单窗引导回归。无设备、网络和外部数据集。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from .guidance_replay import replay
else:
    from guidance_replay import replay

from vb09.perception.window.guidance import WindowGuidance
from vb09.perception.window.guidance_fit import GuidanceFit
from vb09.perception.window.guidance_image import GuidanceObserver, _slant


CAMERA = (960, 540, 800., 480., 270., .06)
ROT = np.diag([1., -1., 1.])


def pose(i, x=None):
    return dict(t=.2 * i, dt=.2, pose_ok=True, p=[i*.02 if x is None else x, 0., 0.],
                yaw=0., v=[0., 0., 0.], R=ROT.tolist())


def observation(i, **changes):
    data = dict(pose(i, 0.), seen=True, ray=[0., 0., 1.], z=4., angle=0.,
                center=[0., 0., 4.], normal=[0., 0., -1.], hits=5, precise=True,
                parallax=1., sigma_d=.04, sigma_a=.7)
    return dict(data, **changes)


def add(fit, i, rate=5., shift=0., angle=0., x=None):
    t = i / rate
    origin = np.array([.25*t if x is None else x, .08, 0.])
    a = np.radians(angle)
    w = np.array([.5*np.cos(a), 0., -.5*np.sin(a)])
    h = np.array([0., .75, 0.])
    corners = np.array([-w+h, w+h, w-h, -w-h]) + [0., .18, 4.]
    projected = (corners - origin) @ ROT
    uv = projected[:, :2] * 800 / projected[:, 2:] + [480.+shift, 270.]
    return fit.add(t, origin, ROT, uv, 48. / projected[:, 2])


class FitTest(unittest.TestCase):

    def test_two_slants_and_height_sign_at_camera_rates(self):
        for rate in (5, 30, 60):
            for angle in (-25., 25.):
                with self.subTest(rate=rate, angle=angle):
                    fit = GuidanceFit(CAMERA)
                    results = [add(fit, i, rate, angle=angle) for i in range(rate+1)]
                    self.assertTrue(results[-1]["precise"])
                    self.assertLessEqual(len(fit.views), 12)
                    np.testing.assert_allclose(results[-1]["center"], [0., .18, 4.], atol=1.e-6)
                    a = np.radians(angle)
                    np.testing.assert_allclose(results[-1]["normal"], [-np.sin(a), 0., -np.cos(a)],
                                               atol=1.e-6)

    def test_hold_when_stationary_expire_after_gap(self):
        fit = GuidanceFit(CAMERA)
        for i in range(8):
            result = add(fit, i, x=0.)
        self.assertFalse(result["precise"])
        self.assertAlmostEqual(result["parallax"], 0., delta=1.e-5)
        with self.assertRaisesRegex(ValueError, "stale"):
            add(fit, 7)
        self.assertEqual(add(fit, 20), dict(precise=False, hits=1))

    def test_current_outlier_does_not_poison_history(self):
        fit = GuidanceFit(CAMERA)
        for i in range(8):
            add(fit, i)
        with self.assertRaisesRegex(ValueError, "current_view_conflict"):
            add(fit, 8, shift=22.)
        self.assertTrue(add(fit, 9)["precise"])
        self.assertNotIn(8/5, [v.stamp for v in fit.views])

    def test_bad_old_view_removed_on_recovery(self):
        fit = GuidanceFit(CAMERA)
        for i in range(6):
            result = add(fit, i, shift=19. if i == 1 else 0.)
        self.assertTrue(result["precise"])
        self.assertEqual(result["hits"], 5)
        with self.assertRaisesRegex(ValueError, "bad_pose"):
            fit.add(2., [0.]*3, np.eye(3), None, None)


class ImageLoopTest(unittest.TestCase):

    def test_off_axis_slant_from_projected_window_edges(self):
        # 直接投影三维上下边，隔离线段检测误差，覆盖两侧斜视与偏心目标。
        image = np.zeros((540, 960), np.uint8)
        for x, yaw in [(-3., -50.), (3., 50.), (2., -22.), (-2., 22.)]:
            with self.subTest(offset=x, yaw=yaw), patch("cv2.createLineSegmentDetector") as lsd:
                angle = np.radians(yaw)
                along = .6 * np.array([np.cos(angle), 0., -np.sin(angle)])
                ends = np.array([[-along, along], [-along, along]]) + [x, 0., 8.]
                ends[:, :, 1] = np.array([[-.8], [.8]])
                uv = ends[:, :, :2] / ends[:, :, 2:] * 800. + [480., 270.]
                box = np.r_[uv.min((0, 1)), uv.max((0, 1))]
                center = (box[:2] + box[2:]) / 2
                roi = np.maximum(0, (center - [.7, .79] * (box[2:] - box[:2])).astype(int))
                lsd.return_value.detect.return_value = ((uv - roi).reshape(2, 1, 4),)
                expected = yaw - np.degrees(np.arctan2(center[0]-480., 800.))
                self.assertAlmostEqual(_slant(image, box, 800., 480.), expected, places=6)

    @staticmethod
    def pair(i):
        import cv2
        x = 480 - 4*i
        box = [x-100, 120, x+100, 420]
        quad = [[x-100, 120], [x+100, 120], [x+100, 420], [x-100, 420]]
        left = np.full((540, 960, 3), 207, np.uint8)
        cv2.rectangle(left, tuple(quad[0]), tuple(quad[2]), (18, 18, 18), -1)
        cv2.rectangle(left, (x-90, 130), (x+90, 410), (124, 132, 140), -1)
        return left, np.roll(left, -12, axis=1), pose(i), box, quad

    def initialized(self):
        model = GuidanceObserver(CAMERA)
        for i in range(7):
            obs, detail = model.observe(*self.pair(i))
        self.assertTrue(obs["precise"], detail)
        return model, obs, detail

    def test_image_only_end_to_end(self):
        model, obs, detail = self.initialized()
        left, right, _, box, _ = self.pair(6)
        np.testing.assert_allclose(detail["corners_world_m"],
                                   [[-.5, .75, 4.], [.5, .75, 4.], [.5, -.75, 4.], [-.5, -.75, 4.]],
                                   atol=.02)
        self.assertAlmostEqual(obs["z"], 4., delta=.03)
        self.assertAlmostEqual(obs["angle"], 1.72, delta=.4)
        np.testing.assert_allclose(obs["center"], [0., 0., 4.], atol=.02)
        self.assertAlmostEqual(detail["center_cam"][0], -.12, delta=.01)
        coarse, meta = model.observe(left, right, pose(7), box)
        self.assertFalse(coarse["precise"])
        self.assertIsNone(meta["center_cam"])
        self.assertAlmostEqual(coarse["z"], 4., delta=.03)
        missing, _ = model.observe(left, right, pose(8), None)
        self.assertEqual(WindowGuidance().step(missing)["stage"], "hold")

    def test_current_edges_and_stereo_can_recover_without_renewing_anchor(self):
        model, _, _ = self.initialized()
        stamp = model.history.stamp
        for i in (7, 8):
            obs, detail = model.observe(*self.pair(i)[:4], remeasure=True)
            self.assertTrue(obs["precise"], detail)
            self.assertEqual(detail["corner_source"], "tracked_edges")
            self.assertEqual(detail["edges"], 4)
            self.assertNotIn("corners_world_m", detail)
            self.assertAlmostEqual(obs["z"], 4., delta=.03)
            self.assertEqual(model.history.stamp, stamp)
        self.assertFalse(model.observe(*self.pair(10)[:4], remeasure=True)[0]["precise"])

    def test_projection_cannot_replace_edges_stereo_or_matching_box(self):
        model, _, _ = self.initialized()
        left, right, sensor, box, _ = self.pair(7)
        blank = np.full_like(left, 207)
        for a, b, rect in ((blank, blank, box), (left, blank, box),
                           (left, right, [560, 120, 760, 420])):
            obs, detail = model.observe(a, b, sensor, rect, remeasure=True)
            self.assertFalse(obs["precise"])
            self.assertNotIn("center", obs)
            self.assertNotIn("corners_world_m", detail)
            self.assertEqual(model.history.stamp, pose(6)["t"])

    def test_mirror_normal_veto_applies_to_plugin_and_remeasured_edges(self):
        for measured in (True, False):
            model, _, _ = self.initialized()
            previous = [v.stamp for v in model.fit.views]
            sample = self.pair(7)
            with patch("vb09.perception.window.guidance_image._slant", return_value=-13.):
                obs, detail = model.observe(*sample[:4], sample[4] if measured else None,
                                            remeasure=not measured)
            self.assertEqual(detail["fit_reason"], "slant_conflict")
            self.assertGreater(detail["slant_gap_deg"], 10.)
            self.assertNotIn("corners_world_m", detail)
            self.assertNotIn("normal", obs)
            self.assertFalse(obs["precise"])
            self.assertEqual(previous, [v.stamp for v in model.fit.views])
            self.assertTrue(model.observe(*self.pair(8))[0]["precise"])

    def test_identity_and_ray_are_independent_of_fit(self):
        for change, reason in [
                (dict(center=[0., 0., 6.], z=6.), "lock_conflict"),
                (dict(normal=[.1, 0., -.995]), "lock_conflict"),
                (dict(box_ray=[.22, 0., 1.]), "fit_direction_conflict"),
                (dict(center=[0., 0., 6.]), "fit_depth_conflict")]:
            g = WindowGuidance()
            for i in range(3):
                cmd = g.step(observation(i))
            self.assertTrue(cmd["arrived"])
            previous = g.lock
            cmd = g.step(observation(3, **change))
            self.assertEqual(cmd["reason"], reason)
            self.assertEqual(cmd["v"], [0., 0., 0.])
            self.assertIs(g.lock, previous)

    def test_off_axis_depth_to_range_includes_pitch(self):
        g = WindowGuidance()
        g.step(observation(0, center=None, normal=None, ray=[0., .6, .8],
                           optical=[0., 0., 1.], z=6.))
        np.testing.assert_allclose(g.ranges[-1][1], [0., 4.5, 6.])

    def test_replay_dry_run_and_origin_reset(self):
        import cv2
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "input.json"
            image = np.full((540, 960, 3), 96, np.uint8)
            self.assertTrue(cv2.imwrite(str(src.parent / "im.png"), image))
            camera = dict(size=[960, 540], fx=800., cx=480., cy=270., baseline=.06)
            row = dict(t_cap=0., pose=pose(0), box=None, left="im.png", right="im.png")
            data = dict(camera=camera, period_s=.2, frames=[row])
            src.write_text(json.dumps(data))
            cmd = [sys.executable, str(Path(__file__).with_name("guidance_replay.py")),
                   "--manifest", str(src)]
            bad = subprocess.run(cmd, capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn(b"--dry-run", bad.stderr)
            result = json.loads(subprocess.check_output(cmd + ["--dry-run"]))
            self.assertFalse(result["published"])
            self.assertEqual(result["guidance"]["stage"], "hold")
            for second, error in [(row, "invalid_time"), (dict(row, t_cap=.2, reset=True), "restart")]:
                data["frames"] = [row, second]
                src.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, error):
                    list(replay(src))

    def test_invalid_box_or_pose_must_not_generate_commands(self):
        image = np.zeros((540, 960, 3), np.uint8)
        model = GuidanceObserver(CAMERA)
        with self.assertRaisesRegex(ValueError, "bad_box"):
            model.observe(image, image, pose(0), [0, 0, 40, 550])
        with self.assertRaisesRegex(ValueError, "bad_pose"):
            model.observe(image, image, dict(pose(0), R=np.eye(3)), [10, 10, 80, 100])


if __name__ == "__main__":
    unittest.main()
