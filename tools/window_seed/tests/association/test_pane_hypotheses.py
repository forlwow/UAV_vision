"""同格多候选只允许在两次独立的左右实测后改变点选边。"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.window_seed.tests.association.test_pane_follow import pose
from vb09.perception.window.association import Association
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.pane_competition import partial_outline
from vb09.perception.window.pane_follow import recover_chroma
from vb09.perception.window.pane_lines import stereo_pane
from vb09.perception.window.pane_hypotheses import inner_margin, nearby_rims, same_hypothesis


def rim(end):
    q = np.float32([[180, 85], [end, 85], [end, 295], [180, 295]])
    return dict(raw_quad=q, right_quad=q-[6., 0.], index=0, stereo_depth_m=8.,
                box=np.r_[q.min(0), q.max(0)], edge_confidence=[1.]*4, edge_polarity=[-1., 1., 1., -1.],
                followed_edges=True, track=None, corner_source="stereo_lines")


class PaneHypothesesTest(unittest.TestCase):
    def setUp(self):
        self.camera = (640, 420, 480., 320., 210., .10)
        self.cfg = WindowConfig()
        self.left = np.full((420, 640, 3), 212, np.uint8)
        cv2.rectangle(self.left, (180, 85), (280, 295), (15, 15, 15), -1)
        cv2.rectangle(self.left, (281, 85), (292, 295), (60, 110, 140), -1)
        self.right = np.roll(self.left, -6, axis=1)
        self.old, self.new = rim(280), rim(292)
        self.d = dict(boxes=[self.new["box"]], scores=[.9], size=self.camera[:2], items=[])

    def candidates(self, *, right=None, click=(230, 185), other=None):
        other = self.new if other is None else other
        ranked = [(1., self.old["box"], self.old), (.9, other["box"], other)]
        return nearby_rims(self.left, self.right if right is None else right, ranked, self.d["boxes"], click, self.camera[2])

    def repeats(self, **kw):
        return same_hypothesis(self.left, self.right, self.old, dict(self.new, **kw), self.old["raw_quad"],
                               self.new["raw_quad"], self.new["raw_quad"], self.d, self.cfg, self.camera[2])

    def test_chroma_only_recovers_missing_corners(self):
        gray = cv2.cvtColor(self.left, cv2.COLOR_BGR2GRAY)
        a = Association(self.camera)
        a.bind(self.new["box"], pose(1.), self.new["raw_quad"], (230, 185), outline_image=gray)
        a._last_supported = 1.

        def missing(seed, frame, left, right, projected, camera, cfg, allow, diagnostics, prior):
            diagnostics.update(measured_stereo=True, tracked_quad=self.new["raw_quad"])

        for via in ("yolo", "tentative", "lost", "ambiguous"):
            with self.subTest(via=via), patch.object(a, "_trusted", return_value=True), \
                    patch("vb09.perception.window.pane_follow.follow_pane", side_effect=missing), \
                    patch("vb09.perception.window.pane_follow.recover_chroma", return_value=None) as chroma:
                a._follow(self.left, self.right, gray, self.d, self.new["box"], np.zeros(3),
                          np.asarray(pose(1.2)["R"]), 1.2, via, self.cfg, True, allow_partial=True)
                self.assertEqual(chroma.call_count, int(via in ("lost", "tentative")))

    def test_identity_and_both_views_are_required(self):
        self.assertEqual(len(self.candidates()), 1)
        self.assertFalse(self.candidates(right=np.zeros_like(self.right)))
        self.assertFalse(self.candidates(click=(295, 195)))
        self.assertFalse(self.candidates(other=dict(self.new, index=1)))
        self.assertFalse(self.candidates(other=dict(self.new, right_quad=self.old["right_quad"])))
        self.assertFalse(self.candidates(other=rim(335)))
        self.assertTrue(self.repeats())
        self.assertFalse(self.repeats(disputed_index=2))
        self.assertFalse(self.repeats(stereo_depth_m=10.))
        self.assertFalse(self.repeats(right_quad=self.old["right_quad"]))
        self.assertFalse(self.repeats(edge_confidence=[1., 1., .1, 1.]))
        self.d.update(boxes=[], scores=[])
        self.assertFalse(self.repeats())

    def test_narrow_pane_veto_on_either_exposure(self):
        self.d.update(boxes=[self.new["box"], [280, 85, 292, 295]], scores=[.8, .97])
        self.assertFalse(self.candidates())
        self.assertFalse(self.repeats())
        left = np.full_like(self.left, 120)
        cv2.rectangle(left, (170, 75), (348, 305), (190,)*3, -1)
        cv2.rectangle(left, (180, 85), (312, 295), (15,)*3, -1)
        cv2.rectangle(left, (314, 85), (338, 295), (65,)*3, -1)
        right = np.roll(left, -6, axis=1)
        self.d.update(boxes=[[180, 85, 338, 295], [312, 85, 338, 295]], min_box_px=24)
        xy = (240, 185)
        pane = stereo_pane(left, right, self.camera, self.d, click_px=xy)
        self.assertLess(pane["box"][2], 315.)
        self.assertFalse(pane.get("boundary_candidates"))
        # 缺少独立窄框时，两片暗玻璃间的贯穿亮棂也有否决权。
        merged = dict(self.d, boxes=self.d["boxes"][:1], scores=[.8])
        direct = stereo_pane(left, right, self.camera, merged, click_px=xy)
        self.assertLess(direct["box"][2], 315.)
        self.assertFalse(direct.get("boundary_candidates"))
        # 首拍未检出窄格时，第二拍独立否决先前留存的候选。
        a = Association(self.camera)
        a.bind(pane["box"], pose(1.), pane["raw_quad"], xy, outline_image=cv2.cvtColor(left, cv2.COLOR_BGR2GRAY),
               boundary_candidates=[rim(338)["raw_quad"]])
        out = a.match(left, self.d, pose(1.2), right=right, cfg=self.cfg)
        self.assertFalse(out.get("boundary_reselected"))
        if out.get("box") is not None:
            self.assertLess(out["box"][2], 315.)

    def test_weak_divider_or_large_shift_veto_a_single_merged_box(self):
        from vb09.perception.window.pane_hypotheses import _divider
        merged = dict(self.d, boxes=[[180, 85, 338, 295]], scores=[.8], min_box_px=24)
        for width, level in ((1, 90), (3, 75), (1, 65)):
            with self.subTest(width=width, level=level):
                left = np.full_like(self.left, 120)
                cv2.rectangle(left, (170, 75), (348, 305), (190,)*3, -1)
                cv2.rectangle(left, (180, 85), (312, 295), (15,)*3, -1)
                cv2.rectangle(left, (313, 85), (338, 295), (65,)*3, -1)
                left[85:296, 313:313+width] = level
                right = np.roll(left, -6, axis=1)
                out = stereo_pane(left, right, self.camera, merged, click_px=(240, 185))
                self.assertLess(out["box"][2], 315.)
                self.assertEqual(_divider(left, out["raw_quad"], 1), level > 65)
                self.assertFalse(out.get("boundary_candidates"))
        # 换边本身的图像证据完全相同，更远处造成过大的窗心位移，复测也必须拒绝。
        self.old["stereo_depth_m"] = 14.
        self.assertFalse(self.repeats(stereo_depth_m=14.))

    def test_cropped_inner_lip_requires_known_side_and_no_divider(self):
        q = np.float32([[180, 85], [275, 85], [275, 215], [180, 239]])
        self.d["items"] = [dict(boundary="frame_outer", polygon=q)]
        panel = np.full_like(self.left, 215)
        cv2.rectangle(panel, (180, 85), (292, 295), (15, 15, 15), -1)
        margin = inner_margin(self.old["raw_quad"], self.new["raw_quad"])
        self.assertEqual(margin[0], 2)
        self.assertIsNone(inner_margin(self.new["raw_quad"], self.old["raw_quad"]))

        def review(m):
            return partial_outline(self.d, self.new["box"], cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY),
                                   np.roll(panel, -6, axis=1), self.new, inner_margin=m)

        self.assertIsNone(review(None))
        self.assertIsNone(review((0, margin[1])))
        self.assertEqual(review(margin), (0, False))
        cv2.line(panel, (180, 215), (292, 215), (210, 210, 210), 5)
        self.assertIsNone(review(margin))

    def test_colored_rails_still_require_both_views_and_three_independent_lk_matches(self):
        panel = np.full_like(self.left, 215)
        cv2.rectangle(panel, (180, 85), (292, 295), (145, 80, 30), -1)
        gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
        q = self.new["raw_quad"]
        peer = np.roll(panel, -6, axis=1)

        def measure(right):
            return recover_chroma(gray, panel, right, q, q, self.camera, self.cfg)

        result = measure(peer)
        np.testing.assert_allclose(result["raw_quad"], q, atol=.6)
        self.assertTrue(result["edge_recovered"])
        reverse = np.full_like(panel, 215)
        cv2.rectangle(reverse, (174, 85), (286, 295), (79, 79, 79), -1)
        cv2.rectangle(reverse, (175, 85), (286, 295), (30, 45, 165), -1)
        self.assertIsNone(measure(reverse))
        self.assertIsNone(measure(np.zeros_like(peer)))
        self.assertIsNone(measure(np.roll(peer, 3, axis=0)))
        with patch("vb09.perception.window.pane_follow._match", return_value=[6., 6., np.nan, np.nan]):
            self.assertIsNone(measure(peer))
        with patch("vb09.perception.window.pane_follow._match", return_value=[6., 6., 8., 8.]):
            self.assertIsNone(measure(peer))

    def test_reselection_is_provisional_until_range_review(self):
        a = Association(self.camera)
        a.bind(self.old["box"], pose(1.), self.old["raw_quad"], (230, 185),
               outline_image=cv2.cvtColor(self.left, cv2.COLOR_BGR2GRAY), boundary_candidates=self.candidates())
        seed = a.seed
        with patch("vb09.perception.window.pane_follow.follow_pane",
                   side_effect=[self.old, self.new, self.old, self.new, rim(292)]) as follow:
            for t, reason in ((1.2, "disparity_conflict"), (1.4, "fit")):
                output = a.match(self.left, self.d, pose(t), right=self.right, cfg=self.cfg)
                self.assertTrue(output["boundary_reselected"])
                self.assertIsNot(a.seed, seed)
                np.testing.assert_allclose(a.quad, self.new["raw_quad"])
                if not a.review(t, reason):
                    self.assertIs(a.seed, seed)
                    self.assertIsNone(a._inner_margin)
                    np.testing.assert_allclose(a.quad, self.old["raw_quad"])
            self.assertEqual(a._inner_margin[0], 2)
            a.depth(8.)
            again = a.match(self.left, self.d, pose(1.6), right=self.right, cfg=self.cfg)
            self.assertFalse(again.get("boundary_reselected"))
            self.assertEqual(follow.call_count, 5)
