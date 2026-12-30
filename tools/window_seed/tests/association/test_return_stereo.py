"""交接前短缺一拍后的独立双目复测，合成图像，不用飞行或仿真接口。"""
import unittest

import numpy as np

from tools.window_seed.tests.association.test_pane_identity import BOX, CAMERA, corners, detected, pane
from vb09.perception.window.association import Association
from vb09.perception.window.settings import WindowSettings


class ReturnStereoTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((300, 400, 3), np.uint8)
        self.pose = dict(p=[0., 0., 0.], R=np.diag([1., -1., 1.]), pose_ok=True)
        self.cfg = WindowSettings()
        self.obj = Association(CAMERA)
        self.obj.bind(BOX, dict(self.pose, t=1.), raw_quad=corners(BOX))
        self.plugin = pane()
        self.plugin["polygon"][2][1] -= 8.
        self.estimate = dict(box=BOX, raw_quad=corners(BOX), index=0,
                             right_quad=(np.asarray(corners(BOX)) - [3., 0.]).tolist(),
                             stereo_depth_m=4., corner_source="stereo_lines")

    def observe(self, t, data, **kwargs):
        return self.obj.match(self.frame, data, dict(self.pose, t=t), cfg=self.cfg, **kwargs)

    def prime(self, hits=2, depth=True):
        for t in (1.2, 1.4)[-hits:]:
            self.observe(t, detected([BOX], [pane()]))
            self.assertTrue(self.obj.review(t, "fit"))
            if depth:
                self.obj.depth(4.)
        self.observe(1.6, detected([]))

    def revisit(self, t=1.8, **kwargs):
        return self.observe(t, detected([BOX], [self.plugin]),
                            local_pane=lambda _: self.estimate, **kwargs)

    def test_full_remeasurement_stays_provisional_until_review(self):
        self.prime()
        out = self.revisit()
        self.assertEqual(out["raw_quad"], corners(BOX))
        self.assertEqual(out["right_quad"], self.estimate["right_quad"])
        self.assertEqual(out["corner_source"], "stereo_lines")
        self.assertFalse(self.obj.review(1.8, "disparity_conflict"))
        self.obj.depth(8.)
        self.assertEqual((self.obj.stamp, self.obj.z, self.obj.without_quad), (1.4, 4., 1))

    def test_different_support_or_depth_does_not_override_plugin(self):
        self.prime()
        for change in (dict(index=1), dict(stereo_depth_m=6.), dict(right_quad=None),
                       dict(box=[105., 70., 205., 230.])):
            with self.subTest(change=change):
                initial = self.estimate
                self.estimate = dict(initial, **change)
                self.assertEqual(self.revisit()["raw_quad"], self.plugin["polygon"])
                self.obj.review(1.8, "current_view_conflict")
                self.estimate = initial

    def test_two_diagonally_agreeing_corners_do_not_confirm_an_edge(self):
        self.prime()
        self.plugin["polygon"][0][1] += 8.
        self.assertEqual(self.revisit()["raw_quad"], self.plugin["polygon"])

    def test_ambiguous_competitor_and_approach_do_not_use_return_path(self):
        self.prime()
        data = detected([BOX, BOX], [self.plugin, pane(BOX, "W2")])
        out = self.observe(1.8, data, local_pane=lambda _: self.fail("竞争框不能复测"))
        self.assertEqual(out["via"], "ambiguous")
        self.assertIsNone(out["raw_quad"])

    def test_history_depth_age_and_phase_are_mandatory(self):
        for name in ("one_hit", "no_depth", "stale", "two_missing", "in_approach"):
            with self.subTest(name=name):
                self.setUp()
                self.prime(hits=1 if name == "one_hit" else 2, depth=name != "no_depth")
                if name == "two_missing":
                    self.observe(1.7, detected([]))
                out = self.revisit(2.1 if name == "stale" else 1.8,
                                   allow_stereo_follow=name == "in_approach")
                self.assertNotIn("right_quad", out)


if __name__ == "__main__":
    unittest.main()
