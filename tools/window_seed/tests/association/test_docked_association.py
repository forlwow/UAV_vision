"""离线验证到位后按秒保留检索范围，旧画面和单独的检测框不能续锁。"""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.window_seed.tests.mission import test_pane_recheck as recheck
from tools.window_seed.fpv import WindowTrial
from tools.window_seed.tests.association.test_pane_identity import BOX, CAMERA, corners, detected, pane
from vb09.perception.window.association import Association
from vb09.perception.window.guidance_image import GuidanceObserver
from vb09.perception.window.settings import WindowSettings


def pose(t):
    return dict(t=t, dt=.2, p=[0., 0., 4.], v=[0.]*3, yaw=0.,
                R=np.diag([1., -1., 1.]).tolist(), pose_ok=True)


class DockedAssociationTest(unittest.TestCase):
    def setUp(self):
        self.img = np.zeros((CAMERA[1], CAMERA[0], 3), np.uint8)
        self.found = detected([BOX], [pane()])
        self.cfg = WindowSettings().geometry()

    def confirmed(self, stamp):
        a = Association(CAMERA)
        a.bind(BOX, pose(stamp-.2), corners(BOX), outline_image=self.img[:, :, 0])
        a.match(self.img, self.found, pose(stamp))
        self.assertTrue(a.review(stamp, "fit"))
        a.depth(4.)
        return a

    def test_only_fresh_confirmed_pane_survives_long_gap(self):
        for hz in (5., 30.):
            with self.subTest(hz=hz):
                a = self.confirmed(1.)
                for i in range(1, 16):
                    a.match(self.img, detected([]), pose(1.+i/hz))
                # 30 Hz 时上次可信图像距当前还不到 0.6 s，也不能拿它跟边。
                opts = dict(allow_stereo_follow=True, right=self.img, cfg=self.cfg, docked_until=5.)
                with patch.object(a, "_follow", side_effect=AssertionError("old image")):
                    box = a.match(self.img, detected([BOX]), pose(1.+16/hz), **opts)
                    self.assertIsNone(box["raw_quad"])
                    self.assertEqual((a.stamp, a.misses), (1., 16))
                    adjacent = [221., 70., 321., 230.]
                    other = detected([adjacent], [pane(adjacent)])
                    self.assertIsNone(a.match(self.img, other, pose(1.+17/hz), **opts)["raw_quad"])
                    self.assertEqual(a.stamp, 1.)
                    fresh = a.match(self.img, self.found, pose(1.+18/hz), **opts)
                    self.assertEqual(fresh["raw_quad"], corners(BOX))
                    self.assertTrue(a.review(1.+18/hz, "fit"))

    def test_no_extension_outside_docked_or_for_reset_expired_or_old_image(self):
        for deadline, sensor in [(None, pose(2.)), (5., pose(5.001)), (5., pose(1.)),
                                 (5., dict(pose(2.), reset_id=1))]:
            with self.subTest(deadline=deadline, sensor=sensor):
                a = self.confirmed(1.)
                a.misses = 15
                item = a.match(self.img, self.found, sensor,
                               allow_stereo_follow=True, docked_until=deadline)
                self.assertEqual(item["via"], "lost")
                self.assertIsNone(a.box)

    def test_fpv_reacquires_pixels_but_cannot_authorize_motion_or_extend_deadline(self):
        h = recheck.PaneRecheckTest()
        h.dock(hover_recovery_s=4.)
        plugin = SimpleNamespace(reset=lambda *_: None, detect=lambda *_: data)
        with tempfile.TemporaryDirectory() as tmp, WindowTrial(
                CAMERA, plugin, h.host.cfg, Path(tmp)/"trial", dry_run=True) as trial:
            trial.mission = h.host
            trial.observer = GuidanceObserver(CAMERA, trial.settings.geometry())
            stamp = h.host.last_seen
            trial.association = self.confirmed(stamp)
            for i in range(1, 22):
                data = detected([]) if i <= 15 else self.found
                state = trial.step(self.img, self.img, pose(stamp+.2*i), h.i+i)
                h.stopped(state["command"])
                if i <= 20:
                    self.assertEqual(state["stage"], "DOCKED")
                    self.assertEqual(h.host.last_seen, stamp)
                    self.assertEqual(trial.association.stamp, stamp)
                if 16 <= i <= 20:
                    self.assertEqual(state["via"], "yolo")
                    self.assertFalse(state["obs"]["precise"])  # 空白双目，复核必须失败。
            self.assertEqual((state["stage"], state["reason"]), ("HOLD", "recheck_timeout"))
            self.assertIsNone(trial.association.box)
