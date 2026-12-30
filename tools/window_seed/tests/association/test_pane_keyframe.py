"""已核验关键帧只提供搜索初值，所有量距仍来自本次合成双目。"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.window_seed.tests.association.test_pane_follow import pose
from vb09.perception.window.association import Association
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.pane_follow import follow_pane


class PaneKeyframeTest(unittest.TestCase):
    def prepare(self, scale=1):
        self.cfg = WindowConfig()
        self.scale = scale
        w, h, f = 960*scale, 540*scale, 800.*scale
        self.a = Association((w, h, f, w/2., h/2., .06))
        self.left = np.full((h, w, 3), 205, np.uint8)
        self.q = np.float32([[360, 120], [520, 120], [520, 396], [360, 396]])*scale
        self.box = np.r_[self.q[0], self.q[2]].tolist()
        cv2.fillConvexPoly(self.left, self.q.astype(np.int32), (20, 20, 20))
        self.world = np.column_stack(((self.q-[w/2., h/2.])/f, np.ones(4))) * [4., -4., 4.]
        self.a.bind(self.box, pose(1.), self.q, outline_image=cv2.cvtColor(self.left, cv2.COLOR_BGR2GRAY))
        for t in (1.2, 1.4):
            self.assertEqual(self.measure(t, boxes=[self.box])["via"], "yolo")
            self.assertTrue(self.a.review(t, "fit"))
            self.a.depth(4.)
        self.assertTrue(self.a.anchor(self.world, 1.4))

    def measure(self, t, *, shift=0, disp=12, boxes=(), guiding=True):
        left = np.roll(self.left, shift*self.scale, axis=1)
        right = np.roll(left, -disp*self.scale, axis=1)
        detections = dict(boxes=boxes, scores=[.9]*len(boxes), items=[], size=self.a.size)
        return self.a.match(left, detections, pose(t), right=right, cfg=self.cfg,
                            allow_stereo_follow=guiding)

    def test_remeasure_both_images_at_each_resolution(self):
        # 0.8 s 已超过逐帧光流期限。位姿仍静止，只有实际图像横移。
        for scale in (1, 2):
            with self.subTest(scale=scale):
                self.prepare(scale)
                r = self.measure(2.2, shift=3, boxes=[self.box])
                self.assertAlmostEqual(r["keyframe_age_s"], .8)
                self.assertEqual(r["via"], "yolo")
                np.testing.assert_allclose(r["raw_quad"], self.q+[3*scale, 0], atol=.6)
                np.testing.assert_allclose(r["right_quad"], self.q-[9*scale, 0], atol=.6)
                self.assertAlmostEqual(r["stereo_depth_m"], 4., delta=.05)

    def test_no_switch_on_competition_or_depth_jump(self):
        rivals = [[350, 120, 465, 396], [415, 120, 530, 396]]
        self.prepare()
        self.assertEqual(self.measure(2.1, boxes=rivals)["via"], "ambiguous")
        self.assertIsNone(self.measure(2.2, disp=18, boxes=[self.box])["raw_quad"])
        self.assertIsNone(self.measure(2.3, disp=0, boxes=[self.box])["raw_quad"])

    def test_second_keyframe_uses_its_own_projection_only_after_a_miss(self):
        self.prepare()
        self.measure(1.6, shift=2, boxes=[self.box])
        self.assertTrue(self.a.review(1.6, "fit"))
        self.assertTrue(self.a.anchor(self.world+[.01, 0., 0.], 1.6))
        projections = []

        def miss_latest(*args):
            projections.append(args[4])
            return None if len(projections) == 1 else follow_pane(*args)

        with patch("vb09.perception.window.pane_follow.follow_pane", side_effect=miss_latest):
            r = self.measure(2.4, shift=3, boxes=[self.box])
        np.testing.assert_allclose(projections, [self.q+[2., 0.], self.q], atol=.001)
        self.assertAlmostEqual(r["keyframe_age_s"], 1.)
        np.testing.assert_allclose(r["raw_quad"], self.q+[3, 0], atol=.6)

    def test_first_depth_conflict_vetoes_the_other_keyframe(self):
        self.prepare()
        self.measure(1.6, boxes=[self.box])
        self.assertTrue(self.a.review(1.6, "fit"))
        self.assertTrue(self.a.anchor(self.world, 1.6))
        with patch("vb09.perception.window.pane_follow.follow_pane", wraps=follow_pane) as follow:
            self.assertEqual(self.measure(2.4, disp=18, boxes=[self.box])["via"], "ambiguous")
            self.assertEqual(follow.call_count, 1)

    def test_only_a_recent_supported_anchor_can_bridge_a_gap(self):
        self.prepare()
        self.assertIsNone(self.measure(2.1, guiding=False, boxes=[self.box])["raw_quad"])
        self.assertEqual(self.measure(2.2)["via"], "stereo")
        self.assertTrue(self.a.review(2.2, "fit"))
        self.assertFalse(self.a.anchor(self.world, 2.2))
        self.assertEqual(self.a.world_stamp, 1.4)
        self.assertIsNone(self.measure(2.5)["raw_quad"])

    def test_reselect_clears_the_previous_keyframe(self):
        self.prepare()
        self.a.bind(self.box, pose(1.5), self.q, outline_image=cv2.cvtColor(self.left, cv2.COLOR_BGR2GRAY))
        self.assertIsNone(self.measure(2.2, boxes=[self.box])["raw_quad"])
        self.assertIsNone(self.a.world_stamp)
