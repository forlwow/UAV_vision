"""到位后同格边界复查。合成双目里内外沿相距 14 px，已知投影与实测有偏移。"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.window_seed.tests.association.test_pane_follow import pose
from vb09.perception.window.association import Association
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.guidance_image import GuidanceObserver
from vb09.perception.window.pane_edges import review_rim


class PaneRimLockTest(unittest.TestCase):
    def setUp(self):
        self.cfg = WindowConfig()
        self.camera = (640, 420, 480., 320., 210., .10)
        self.q = np.float32([[179.5, 84.5], [300.5, 84.5], [300.5, 295.5], [179.5, 295.5]])
        self.box = np.r_[self.q[0], self.q[2]].tolist()
        left = np.full((420, 640, 3), 215, np.uint8)
        cv2.rectangle(left, (180, 85), (300, 295), (20,)*3, -1)
        cv2.rectangle(left, (194, 99), (286, 281), (145,)*3, -1)
        left = cv2.GaussianBlur(left, (5, 5), 1.2)
        self.a = Association(self.camera)
        self.a.bind(self.box, pose(1.), self.q, outline_image=cv2.cvtColor(left, cv2.COLOR_BGR2GRAY))
        self.det = dict(boxes=[self.box], scores=[.85], items=[], size=self.camera[:2])
        for t in (1.2, 1.4):
            item = self.a.match(left, self.det, pose(t), right=np.roll(left, -12, axis=1), cfg=self.cfg)
            self.assertTrue(item["followed_edges"] and self.a.review(t, "fit"))
            self.a.depth(4.)
        self.world = np.column_stack(((self.q-self.camera[3:5])/480., np.ones(4))) * [4., -4., 4.]
        self.assertTrue(self.a.anchor(self.world, 1.4))
        self.left = np.roll(left, (2, -3), axis=(0, 1))
        self.right = np.roll(self.left, -12, axis=1)

    def observe(self, *, t=1.6, lk=(None, None, 12., 12.), **options):
        # 两个角丢失常规 LK。同行双向 NCC 仍必须独立测到至少三个角，并与另两角互检。
        kwargs = dict(right=self.right, allow_stereo_follow=True, docked_until=4.,
                      stable_pane=True, trusted_corners=self.world)
        kwargs.update(options)
        with patch("vb09.perception.window.pane_follow._match", return_value=lk) as match, \
                patch("vb09.perception.window.stereo._match", match):
            return self.a.match(self.left, self.det, pose(t), cfg=self.cfg, **kwargs)

    def test_measures_same_physical_rim_in_both_eyes(self):
        r = self.observe()
        self.assertTrue(r["edge_recovered"] and r["followed_edges"])
        self.assertEqual(r["via"], "yolo")
        np.testing.assert_allclose(r["raw_quad"], self.q+[-3., 2.], atol=.1)
        np.testing.assert_allclose(r["right_quad"], self.q+[-15., 2.], atol=.1)
        self.assertAlmostEqual(r["stereo_depth_m"], 4., delta=.01)

    def test_requires_live_anchor_and_two_recent_signed_edges_per_side(self):
        for defect in (dict(docked_until=None), dict(docked_until=1.5), dict(t=2.1),
                       dict(stable_pane=False), dict(trusted_corners=None),
                       dict(trusted_corners=self.world+[1., 0., 0.]),
                       dict(trusted_corners=self.world*1.25)):
            with self.subTest(case=list(defect)):
                self.setUp()
                self.assertIsNone(self.observe(**defect)["raw_quad"])
        for i in range(4):
            self.setUp()
            self.a._edge_history[1][1][i] *= -1.
            self.assertIsNone(self.observe()["raw_quad"])

    def test_missing_or_disagreeing_current_evidence_cannot_be_borrowed(self):
        for defect in (dict(right=np.zeros_like(self.right)), dict(right=255-self.right),
                       dict(lk=(None, None, 12., None)), dict(lk=(6., 6., 12., 12.))):
            with self.subTest(case=list(defect)):
                self.setUp()
                self.assertIsNone(self.observe(**defect)["raw_quad"])
        self.setUp()
        self.right[285:] = 145  # 右目下边消失，另三边和历史投影仍在。
        self.assertIsNone(self.observe()["raw_quad"])
        self.assertEqual(self.a.stamp, 1.4)

    def test_competing_panes_still_veto_recovery(self):
        self.det.update(boxes=[[155, 85, 275, 295], [205, 85, 325, 295]], scores=[.8, .8])
        r = self.observe()
        self.assertEqual(r["via"], "ambiguous")
        self.assertIsNone(r["raw_quad"])

    def test_changed_rim_and_current_partition_still_veto_recovery(self):
        for side in (1, 2):
            with self.subTest(side=side):
                self.setUp()
                world = self.world.copy()
                # 历史投影落在相距 14 px 的另一条实边。不得把新边强行匹配成旧边。
                world[[side, (side+1) % 4], side-1] += (-1. if side == 1 else 1.) * 14.*4./480.
                self.assertIsNone(self.observe(trusted_corners=world)["raw_quad"])
        self.setUp()
        for dx, image in ((0, self.left), (-12, self.right)):
            for x in (217, 257):
                cv2.line(image, (x+dx, 87), (x+dx, 297), (20,)*3, 8)
        children = [[x, 87, x+40, 297] for x in (177, 217, 257)]
        self.det.update(boxes=[self.box]+children, scores=[.85, .7, .65, .55])
        self.assertIsNone(self.observe()["raw_quad"])

    def test_one_disputed_corner_stays_unavailable_in_geometry_and_history(self):
        item = self.observe(lk=(4., None, 12., 12.))
        self.assertEqual(item["disputed_index"], 0)
        observer = GuidanceObserver(self.camera, self.cfg)
        _, detail = observer.observe(self.left, self.right, pose(1.6), item["box"], item["raw_quad"],
                                     locked=True, docked_plugin=True, corner_source=item["corner_source"],
                                     right_quad=item["right_quad"], followed_edges=True,
                                     disputed_index=item["disputed_index"])
        self.assertEqual(detail["disputed_corners"], [0])
        self.assertIsNone(detail["disp"][0])
        self.assertTrue(self.a.review(1.6, detail["fit_reason"]))
        self.assertIsNone(self.a._edge_prior(1.8, self.cfg))

    def test_review_one_slanted_vertical_and_veto_wrong_polarity_or_depth(self):
        a, b = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (self.left, self.right))
        uv = self.q + [-3., 2.]
        original = uv - [12., 0.]
        peer = original.copy()
        peer[[1, 2], 0] += [1., -1.]
        d = np.full(4, 12.)
        prior = -np.ones(4)
        revised, support = review_rim(a, b, uv, peer, d, d, prior, self.cfg)
        np.testing.assert_allclose(revised, original, atol=.08)
        self.assertGreaterEqual(min(-support), .70)
        for depth, signs in ((d, -prior), (d+2., prior)):
            self.assertIsNone(review_rim(a, b, uv, peer, d, depth, signs, self.cfg))
        peer[[0, 3], 0] += 1.
        self.assertIsNone(review_rim(a, b, uv, peer, d, d, prior, self.cfg))


if __name__ == "__main__":
    unittest.main()
