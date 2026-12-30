"""已交接原格的当拍双目证据，不能由弱内框、旧图或真实分格替代。"""
import unittest

import cv2
import numpy as np

from tools.window_seed.tests.association.test_pane_follow import pose
from tools.window_seed.tests.association.test_partial_pane import outer
from vb09.perception.window.association import Association
from vb09.perception.window.config import WindowConfig


class FragmentEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.camera = (640, 420, 480., 320., 210., .10)
        self.box = [180, 85, 300, 295]
        self.quad = np.float32(outer(180, 85, 120, 210)["polygon"])
        self.strips = [[x, 85, x+40, 295] for x in (180, 220, 260)]
        self.partial = outer(180, 85, 120, 145)
        self.left = np.full((420, 640, 3), 215, np.uint8)
        cv2.rectangle(self.left, (180, 85), (300, 295), (20, 20, 20), -1)
        self.a = Association(self.camera)
        self.a.bind(self.box, pose(1.), self.quad, outline_image=cv2.cvtColor(self.left, cv2.COLOR_BGR2GRAY))
        for t in (1.2, 1.4):
            r = self.observe(t, boxes=[self.box], scores=[.8], allow_stereo_follow=False)
            self.assertEqual(r["via"], "yolo")
            self.assertTrue(self.a.review(t, "fit"))
            self.a.depth(8.)
        self.world = np.column_stack(((self.quad - self.camera[3:5])/480., np.ones(4))) * [8., -8., 8.]
        self.assertTrue(self.a.anchor(self.world, 1.4))

    def observe(self, t=1.6, *, boxes=None, scores=None, items=(), image=None, right=None, box_iou=.30, **opts):
        left = self.left if image is None else image
        if right is None:
            right = np.roll(left, -6, axis=1)
        d = dict(boxes=boxes or [self.box]+self.strips, scores=scores or [.12, .11, .04, .02],
                 items=items, size=self.camera[:2], box_iou=box_iou)
        opts.setdefault("allow_stereo_follow", True)
        return self.a.match(left, d, pose(t), right=right, cfg=WindowConfig(), **opts)

    def veto(self, **kwargs):
        r = self.observe(**kwargs)
        self.assertEqual(r["via"], "ambiguous")
        self.assertIsNone(r["raw_quad"])
        self.assertFalse(self.a.review(1.6, "fit"))
        self.assertEqual(self.a.stamp, 1.4)

    def test_row_uses_current_stereo_without_renewing_identity(self):
        for t in (1.6, 1.8, 2.):
            r = self.observe(t, image=np.roll(self.left, 2, axis=1))
            self.assertEqual(r["via"], "stereo")
            self.assertTrue(r["stereo_only"] and r["followed_edges"])
            np.testing.assert_allclose(r["raw_quad"], self.quad+[2, 0], atol=.6)
            np.testing.assert_allclose(r["right_quad"], self.quad-[4, 0], atol=.6)
            self.assertTrue(self.a.review(t, "fit"))
            self.a.depth(8.4)
            self.assertFalse(self.a.anchor(self.world, t))
            self.assertEqual((self.a.z, self.a._last_supported, self.a.world_stamp), (8., 1.4, 1.4))
        self.assertEqual(self.observe(2.2)["via"], "ambiguous")

    def test_row_requires_projection_and_current_unique_full_detection(self):
        for defect in (dict(allow_stereo_follow=False), dict(docked_until=3.),
                       dict(boxes=self.strips, scores=[.06, .04, .02]),
                       dict(box_iou=.999), dict(right=np.zeros_like(self.left)),
                       dict(right=np.roll(self.left, -8, axis=1)),
                       dict(boxes=[self.box, [193, 85, 313, 295]]+self.strips, scores=[.15]+[.04]*4),
                       dict(scores=[.8, .25, .03, .04]), dict(scores=[.8, .11, .14, .03]),
                       dict(items=[outer(180, 85, 40, 210)])):
            with self.subTest(case=list(defect)):
                self.setUp()
                self.veto(**defect)
        self.setUp()
        self.a.world_quad = self.a.world_stamp = None
        self.veto()
        self.setUp()
        self.a.world_quad *= 1.3
        self.veto()

    def test_real_dividers_in_either_eye_still_veto_weak_strips(self):
        for a, b in (((220, 85), (220, 295)), ((180, 190), (300, 190))):
            split = self.left.copy()
            cv2.line(split, a, b, (205, 205, 205), 4)
            self.veto(image=split, right=np.roll(self.left, -6, axis=1))
            self.veto(right=np.roll(split, -6, axis=1))

    def test_sloped_dividers_in_either_eye_veto_weak_strips(self):
        # 贯穿 210 像素的竖框只偏 8 像素时，逐列统计也可能漏掉两条边。
        for delta in (-4, 4):
            for across in (False, True):
                with self.subTest(delta=delta, across=across):
                    split = self.left.copy()
                    for center in (220, 260):
                        a, b = (center-delta, 85), (center+delta, 295)
                        if across:
                            a, b = (180, center-delta), (300, center+delta)
                        cv2.line(split, a, b, (205,)*3, 6)
                    self.setUp()
                    self.veto(image=split)
                    self.veto(image=split, right=np.roll(self.left, -6, axis=1))
                    self.veto(right=np.roll(split, -6, axis=1))

    def cut(self, disparity, *, border=False, complete=True):
        # 窗框视差 6 px，内部纹理的视差单独指定。只有后方纹理可提供反证。
        left = self.left.copy()
        right = np.roll(self.left, -6, axis=1)
        for im, dx in ((left, 0), (right, -disparity)):
            cv2.rectangle(im, (196+dx, 230), (283+dx, 270), (95, 95, 95), -1)
            cv2.rectangle(im, (245+dx, 230), (258+dx, 270), (45, 45, 45), -1)
        if border:
            cv2.line(right, (174, 230), (294, 230), (205, 205, 205), 5)
        box = self.box if complete else [180, 85, 300, 238]
        return self.observe(boxes=[box], scores=[.8], items=[self.partial], image=left, right=right)

    def test_background_cut_needs_disparity_separation(self):
        r = self.cut(4)
        self.assertEqual(r["via"], "yolo")
        self.assertTrue(r.get("background_cut"))
        self.assertFalse(r.get("partial_review"))
        np.testing.assert_allclose(r["raw_quad"], self.quad, atol=.6)
        np.testing.assert_allclose(r["right_quad"], self.quad-[6, 0], atol=.6)
        for d in (6, 8):
            with self.subTest(disparity=d):
                self.setUp()
                r = self.cut(d)
                self.assertFalse(r.get("background_cut"))
                self.assertTrue(r.get("partial_review"))

    def test_background_cannot_override_real_bar_or_incomplete_box(self):
        for case in (dict(border=True), dict(complete=False)):
            with self.subTest(**case):
                self.setUp()
                r = self.cut(4, **case)
                self.assertFalse(r.get("background_cut"))
                self.assertEqual(r["via"], "ambiguous")
                self.assertIsNone(r["raw_quad"])

    def test_wide_crossbar_cannot_renew_detector_or_anchor(self):
        # 切边上方的物体视差为 4，真实横档视差为 6。另一条边可能落在
        # ±16 px 局部搜索带外。反向放置横档时，还要排除下方纹理的错误支持。
        for width in (16, 22, 26, 38):
            for sign, bar_eyes in ((1, "LR"), (-1, "LR"), (-1, "L"), (-1, "R")):
                with self.subTest(width=width, sign=sign, bar_eyes=bar_eyes):
                    self.setUp()
                    left = self.left.copy()
                    right = np.roll(self.left, -6, axis=1)
                    for eye, im, dx, bar_dx in (("L", left, 0, 0), ("R", right, -4, -6)):
                        for a, b, brightness in ((196, 283, 95), (245, 258, 45)):
                            cv2.rectangle(im, (a+dx, 230-sign*48), (b+dx, 230), (brightness,)*3, -1)
                        if eye in bar_eyes:
                            cv2.rectangle(im, (180+bar_dx, 230), (300+bar_dx, 230+sign*width), (170,)*3, -1)
                    r = self.observe(boxes=[self.box], scores=[.8], items=[self.partial],
                                     image=left, right=right)
                    self.assertFalse(r.get("background_cut"))
                    self.assertTrue(r.get("partial_review") or r["via"] == "ambiguous")
                    self.a.review(1.6, "fit")
                    self.a.depth(8.4)
                    self.assertFalse(self.a.anchor(self.world, 1.6))
                    self.assertEqual((self.a.z, self.a._last_supported, self.a.world_stamp), (8., 1.4, 1.4))

    def test_one_sided_texture_cannot_vote_for_missing_strip(self):
        left = self.left.copy()
        right = np.roll(self.left, -6, axis=1)
        for im, dx in ((left, 0), (right, -4)):
            cv2.rectangle(im, (196+dx, 182), (283+dx, 230), (95,)*3, -1)
            cv2.rectangle(im, (245+dx, 182), (258+dx, 230), (45,)*3, -1)
        r = self.observe(boxes=[self.box], scores=[.8], items=[self.partial], image=left, right=right)
        self.assertFalse(r.get("background_cut"))
        self.assertTrue(r.get("partial_review"))

    def test_same_polarity_crossbar_cannot_renew_window(self):
        # 后方纹理确在截断线下方，但两条贯穿的暗到亮横边属于实体横档。
        for eyes in ("LR", "L", "R"):
            with self.subTest(eyes=eyes):
                self.setUp()
                left = self.left.copy()
                right = np.roll(left, -6, axis=1)
                for eye, im, dx, fx in (("L", left, 0, 0), ("R", right, -4, -6)):
                    if eye in eyes:
                        cv2.rectangle(im, (180+fx, 210), (300+fx, 230), (55,)*3, -1)
                    cv2.rectangle(im, (180+fx, 231), (300+fx, 295), (95,)*3, -1)
                    cv2.rectangle(im, (245+dx, 231), (258+dx, 295), (155,)*3, -1)
                r = self.observe(boxes=[self.box], scores=[.8], items=[self.partial],
                                 image=left, right=right)
                self.assertFalse(r.get("background_cut"))
                self.assertTrue(r.get("partial_review") or r["via"] == "ambiguous")
                self.a.review(1.6, "fit")
                self.a.depth(8.4)
                self.assertFalse(self.a.anchor(self.world, 1.6))
                self.assertEqual((self.a.z, self.a._last_supported, self.a.world_stamp), (8., 1.4, 1.4))

    def test_hidden_outline_weak_or_occluded_crossbar_vetoes_background(self):
        # 大合框遮掉初选候选，整格检测仍在。横档和窗框视差为 6，
        # 下方纹理视差为 4。即使弱边被虚化或两端被挡，仍不能据此更新身份。
        for kind in ("blurred", "faint", "dark", "one_end", "both_ends"):
            with self.subTest(kind=kind):
                self.setUp()
                left = self.left.copy()
                right = np.roll(left, -6, axis=1)
                for im, dx, fx in ((left, 0, 0), (right, -4, -6)):
                    if kind == "both_ends":
                        cv2.rectangle(im, (196+dx, 230), (283+dx, 270), (95,)*3, -1)
                        cv2.rectangle(im, (245+dx, 230), (258+dx, 270), (45,)*3, -1)
                        cv2.rectangle(im, (196+fx, 205), (283+fx, 229), (180,)*3, -1)
                        continue
                    level = {"blurred": 42, "faint": 34, "dark": 34, "one_end": 170}[kind]
                    cv2.rectangle(im, (180+fx, 210), (300+fx, 230), (level,)*3, -1)
                    lower = 20 if kind == "dark" else 95
                    cv2.rectangle(im, (180+fx, 231), (300+fx, 295), (lower,)*3, -1)
                    cv2.rectangle(im, (245+dx, 231), (258+dx, 295), (155,)*3, -1)
                    if kind == "one_end":
                        cv2.rectangle(im, (180+fx, 206), (217+fx, 214), (level,)*3, -1)
                    if kind in ("blurred", "dark"):
                        im[:] = cv2.GaussianBlur(im, (13, 13), 1.5 if kind == "dark" else 1.)
                self.veto(image=left, right=right, boxes=[self.box, [10, 10, 610, 410]],
                          scores=[.8, .8], items=[self.partial])
                self.assertFalse(self.a.anchor(self.world, 1.6))
                self.assertEqual((self.a._last_supported, self.a.world_stamp), (1.4, 1.4))


if __name__ == "__main__":
    unittest.main()
