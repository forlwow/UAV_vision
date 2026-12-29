"""抵近中的局部外轮廓只能触发短时的同格双目复测。"""
import unittest

import cv2
import numpy as np

from tools.window_seed.tests.association.test_pane_follow import pose
from vb09.perception.window.association import Association
from vb09.perception.window.config import WindowConfig


def outer(x, y, w, h):
    return dict(boundary="frame_outer", polygon=[[x, y], [x+w, y], [x+w, y+h], [x, y+h]])


class PartialPaneTest(unittest.TestCase):
    def setUp(self):
        self.camera = (640, 420, 480., 320., 210., .10)
        self.cfg = WindowConfig()
        self.box = [180, 85, 300, 295]
        self.q = np.float32(outer(180, 85, 120, 210)["polygon"])
        self.part = outer(180, 85, 120, 145)
        self.left = np.full((420, 640, 3), 215, np.uint8)
        cv2.rectangle(self.left, (180, 85), (300, 295), (20, 20, 20), -1)
        self.bind()

    def bind(self):
        self.a = Association(self.camera)
        self.a.bind(self.box, pose(1.), self.q, outline_image=cv2.cvtColor(self.left, cv2.COLOR_BGR2GRAY))

    def frame(self, t, *, items=None, boxes=None, scores=None, image=None, right=None, **kw):
        boxes = [self.box] if boxes is None else boxes
        d = dict(boxes=boxes, scores=scores or [.8]*len(boxes), size=self.camera[:2],
                 items=[self.part] if items is None else items)
        image = self.left if image is None else image
        right = np.roll(image, -6, 1) if right is None else right
        kw.setdefault("allow_stereo_follow", True)
        return self.a.match(image, d, pose(t), right=right, cfg=self.cfg, **kw)

    def confirm(self):
        for t in (1.2, 1.4):
            self.assertEqual(self.frame(t, items=[], allow_stereo_follow=False)["via"], "yolo")
            self.assertTrue(self.a.review(t, "fit"))
            self.a.depth(8.)

    def veto(self, t=1.6, **kw):
        result = self.frame(t, **kw)
        self.assertEqual(result["via"], "ambiguous")
        self.assertIsNone(result["raw_quad"])
        self.assertFalse(result.get("partial_review"))

    def test_needs_identity_and_approach(self):
        self.veto(1.1)
        self.confirm()
        self.veto(allow_stereo_follow=False)
        self.veto(docked_until=3.)
        self.veto(2.1)

    def test_actual_stereo_corner_and_short_history_only(self):
        self.confirm()
        seed = self.a.seed
        age = self.a.seed_age
        for t in (1.6, 1.8, 2.):
            result = self.frame(t, image=np.roll(self.left, 2, 1))
            self.assertTrue(result["partial_review"])
            self.assertEqual(result["via"], "yolo")
            self.assertTrue(result["followed_edges"])
            np.testing.assert_allclose(result["raw_quad"], self.q+[2., 0.], atol=.6)
            np.testing.assert_allclose(result["right_quad"], self.q-[4., 0.], atol=.6)
            self.assertTrue(self.a.review(t, "fit"))
            self.a.depth(8.4)
            self.assertEqual(self.a.stamp, t)
            self.assertEqual((self.a.z, self.a.seed_age, self.a._last_supported), (8., age, 1.4))
            self.assertIs(self.a.seed, seed)
            xyz = np.column_stack(((self.a.quad-self.camera[3:5])/480., np.ones(4)))
            self.assertFalse(self.a.anchor(8.*xyz@self.a.rot.T, t))
        self.veto(2.2)

    def test_rejected_pair_does_not_replace_origin(self):
        self.confirm()
        self.assertTrue(self.frame(1.6)["partial_review"])
        self.assertFalse(self.a.review(1.6, "disparity_conflict"))
        self.assertEqual(self.a.stamp, 1.4)
        self.assertIsNone(self.a._hint)
        self.veto(right=np.zeros_like(self.left))
        self.veto(right=np.roll(self.left, -10, 1))

    def test_any_single_cut_edge_can_request_review(self):
        for q in (self.part, outer(180, 150, 120, 145), outer(180, 85, 82, 210), outer(218, 85, 82, 210)):
            with self.subTest(q=q):
                self.bind()
                self.confirm()
                self.assertTrue(self.frame(1.6, items=[q])["partial_review"])

    def test_limited_evidence_cannot_establish_identity_or_update_keyframes(self):
        for reason in ("collect", "fit"):
            with self.subTest(reason=reason):
                self.bind()
                for t in (1.2, 1.4):
                    self.assertEqual(self.frame(t, items=[])["via"], "yolo")
                    self.assertTrue(self.a.review(t, reason, limited=True))
                    self.a.depth(8.5)
                self.assertIsNone(self.a._last_supported)
                self.assertEqual((self.a._identity_hits, self.a.seed_age, self.a.z), (0, 0, 8.))
                self.veto()
                self.bind()
                self.confirm()
                xyz = np.column_stack(((self.a.quad-self.camera[3:5])/480., np.ones(4)))
                self.assertTrue(self.a.anchor(8.*xyz@self.a.rot.T, 1.4))
                self.assertEqual(self.frame(1.6, items=[])["via"], "yolo")
                self.assertTrue(self.a.review(1.6, reason, limited=True))
                self.assertEqual((self.a.stamp, self.a.seed_age, self.a._last_supported), (1.6, 2, 1.4))
                self.assertFalse(self.a.anchor(8.*xyz@self.a.rot.T, 1.6))
                self.assertEqual([key[0] for key in self.a._keyframes], [1.4])
                self.veto(2.2)

    def test_real_dividers_and_other_panes_veto(self):
        split = self.left.copy()
        cv2.line(split, (180, 230), (300, 230), (205, 205, 205), 5)
        skewed = outer(180, 85, 120, 145)
        skewed["polygon"][2][0] -= 35
        for kw in (dict(image=split), dict(right=np.roll(split, -6, 1)),
                   dict(items=[skewed]),
                   dict(items=[self.part, outer(180, 230, 120, 65)]),
                   dict(boxes=[self.box, [180, 230, 300, 295]]),
                   dict(boxes=[self.box, [200, 85, 320, 295]]),
                   dict(boxes=[[180, 85, 300, 230]]), dict(boxes=[[60, 85, 300, 295]]),
                   dict(items=[outer(180, 85, 120, 105)]),
                   dict(items=[outer(180, 112, 120, 145)])):
            with self.subTest(case={k: v if isinstance(v, list) else k for k, v in kw.items()}):
                self.bind()
                self.confirm()
                self.veto(**kw)
