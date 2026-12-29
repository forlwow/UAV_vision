"""同一整格内的偶发低分子框。合成双目，只有独立的原格观测能作证。"""
import unittest

import cv2
import numpy as np

from tools.window_seed.tests.association.test_pane_follow import pose
from vb09.perception.window.association import Association
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.guidance_boxes import pick_pane, spans_row
from vb09.perception.window.pane_competition import _clear_interior, _divider


class ContinuousRowTest(unittest.TestCase):
    def setUp(self):
        self.camera = (640, 420, 480., 320., 210., .10)
        self.box = [180, 85, 324, 157]
        self.q = np.float32([[180, 85], [324, 85], [324, 157], [180, 157]])
        self.world = np.column_stack(((self.q-self.camera[3:5])/480., np.ones(4))) * [4., -4., 4.]
        self.left = np.full((420, 640, 3), 215, np.uint8)
        cv2.rectangle(self.left, (180, 85), (324, 157), (20,)*3, -1)
        self.strips = [[x, 85, x+48, 157] for x in (180, 228, 276)]
        self.a = Association(self.camera)
        self.a.bind(self.box, pose(1.), self.q, outline_image=cv2.cvtColor(self.left, cv2.COLOR_BGR2GRAY))

    def observe(self, t=2.2, *, boxes=None, scores=None, items=(), left=None, right=None,
                box_iou=.30, cfg=None, **options):
        left = self.left if left is None else left
        right = np.roll(left, -12, 1) if right is None else right
        d = dict(boxes=boxes or [self.box]+self.strips, scores=scores or [.08, .09, .02, .04],
                 items=items, box_iou=box_iou, size=self.camera[:2])
        options.setdefault("allow_stereo_follow", True)
        return self.a.match(left, d, pose(t), right=right, cfg=cfg or WindowConfig(), **options)

    def confirm(self, times=(1.2, 1.4, 1.6, 1.8, 2.)):
        for t in times:
            r = self.observe(t, boxes=[self.box], scores=[.8])
            self.assertEqual(r["via"], "yolo")
            self.assertTrue(self.a.review(t, "fit"))
            self.a.depth(4.)

    def veto(self, **options):
        stamp = self.a.stamp
        r = self.observe(**options)
        self.assertEqual(r["via"], "ambiguous")
        self.assertIsNone(r["raw_quad"])
        self.assertFalse(r.get("weak_ambiguity"))
        self.assertEqual(self.a.stamp, stamp)

    def test_only_one_weak_pair_cannot_change_depth_anchor_or_detector_history(self):
        self.confirm()
        r = self.observe(left=np.roll(self.left, 2, 1))
        self.assertEqual(r["via"], "stereo")
        self.assertTrue(r["weak_ambiguity"] and r["stereo_only"] and r["followed_edges"])
        self.assertEqual(r["weak_ambiguity_reason"], "continuous_row")
        np.testing.assert_allclose(r["raw_quad"], self.q+[2, 0], atol=.6)
        np.testing.assert_allclose(r["right_quad"], self.q-[10, 0], atol=.6)
        self.assertTrue(self.a.review(2.2, "fit", limited=True))
        self.a.depth(5.)
        self.assertFalse(self.a.anchor(self.world, 2.2))
        self.assertEqual((self.a.z, self.a._last_supported, self.a._edge_history[0][0]), (4., 2., 2.))
        self.veto(t=2.4)

    def anchored_weak_pair(self):
        self.confirm()
        self.assertTrue(self.a.anchor(self.world, 2.))
        self.assertEqual(self.observe()["weak_ambiguity_reason"], "continuous_row")
        self.assertTrue(self.a.review(2.2, "fit", limited=True))

    def test_follow_after_weak_pair_remeasures_against_original_anchor_and_expires(self):
        self.anchored_weak_pair()
        for t, shift in ((2.4, 1), (2.6, 2)):
            r = self.observe(t, left=np.roll(self.left, shift, 1))
            self.assertEqual(r["via"], "stereo")
            self.assertTrue(r["stereo_only"] and r["followed_edges"])
            self.assertFalse(r.get("weak_ambiguity"))
            np.testing.assert_allclose(r["raw_quad"], self.q+[shift, 0], atol=.6)
            np.testing.assert_allclose(r["right_quad"], self.q+[shift-12, 0], atol=.6)
            self.assertTrue(self.a.review(t, "fit"))
            self.a.depth(5.)
            self.assertFalse(self.a.anchor(self.world, t))
            self.assertEqual((self.a.z, self.a._last_supported, self.a.world_stamp), (4., 2., 2.))
        self.veto(t=2.8)

    def test_weak_pair_cannot_override_next_world_stereo_or_identity_conflict(self):
        split = self.left.copy()
        cv2.line(split, (228, 85), (228, 157), (180,)*3, 4)
        for options in (dict(left=split), dict(right=np.zeros_like(self.left)),
                        dict(right=np.roll(self.left, -15, 1)),
                        dict(boxes=[self.box, [193, 85, 337, 157]]+self.strips, scores=[.04]*5)):
            with self.subTest(options=list(options)):
                self.setUp()
                self.anchored_weak_pair()
                self.veto(t=2.4, **options)
        self.setUp()
        self.anchored_weak_pair()
        self.a.world_quad *= 1.3
        self.veto(t=2.4)

    def test_click_and_unconfirmed_or_stale_rows_remain_blocked(self):
        boxes = [self.box]+self.strips
        self.assertTrue(spans_row(boxes, self.q[0], self.q[2], confirmed=True))
        self.assertIsNone(pick_pane(dict(boxes=boxes, scores=[.9, .04, .04, .04],
                                         items=[], size=self.camera[:2]), [250, 120]))
        for options in (dict(allow_stereo_follow=False), dict(t=2.6), dict(cfg=WindowConfig(min_hits=6)),
                        dict(cfg=WindowConfig(min_fit_span_s=1.)), dict(docked_until=3.)):
            with self.subTest(options=options):
                self.setUp()
                self.confirm()
                self.veto(**options)
        self.setUp()
        self.confirm((1.6, 1.7, 1.8, 1.9))
        self.veto(t=2.)

    def test_missing_or_reversed_edges_and_conflicting_depth_do_not_vote(self):
        for side in range(4):
            with self.subTest(side=side):
                self.setUp()
                self.confirm()
                self.a._edge_history[1][1][side] *= -1.
                self.veto()
        for options in (dict(right=np.zeros_like(self.left)), dict(right=np.roll(self.left, -15, 1)),
                        dict(left=np.roll(self.left, 6, 1)), dict(box_iou=.999),
                        dict(docked_until=3., stable_pane=True, trusted_corners=1.3*self.world)):
            with self.subTest(options=list(options)):
                self.setUp()
                self.confirm()
                self.veto(**options)

    def test_competing_whole_box_strong_or_measured_child_and_grid_veto(self):
        grid = [[x, y, x+72, y+36] for x in (180, 252) for y in (85, 121)]
        rival = [193, 85, 337, 157]
        child = dict(boundary="frame_outer", polygon=[[180, 85], [228, 85], [228, 157], [180, 157]])
        for options in (dict(boxes=self.strips, scores=[.03]*3), dict(items=[child]),
                        dict(scores=[.96, .15, .04, .05]),
                        dict(boxes=[self.box, rival]+self.strips, scores=[.04]*5),
                        dict(boxes=[self.box]+self.strips+grid, scores=[.03]*8)):
            with self.subTest(options=options):
                self.setUp()
                self.confirm()
                self.veto(**options)

    def test_true_or_one_eye_dividers_cannot_be_hidden_by_a_confident_outer_box(self):
        for a, b in (((228, 85), (228, 157)), ((180, 112), (324, 112)), ((274, 85), (278, 157))):
            for eyes in ("L", "R", "LR"):
                with self.subTest(a=a, eyes=eyes):
                    self.setUp()
                    self.confirm()
                    line = self.left.copy()
                    cv2.line(line, a, b, (160,)*3, 3)
                    self.veto(left=line if "L" in eyes else self.left, scores=[.99, .02, .04, .03],
                              right=np.roll(line if "R" in eyes else self.left, -12, 1))

    def test_single_background_stripe_requires_matching_disparity_in_all_three_sections(self):
        # 窗平面视差 12 px。玻璃后的竖纹在两幅原图中位置相同，右眼
        # 对应处恰在内侧检查带之外。只有一眼有纹理或有另一根实档时仍须否决。
        m = dict(raw_quad=self.q, right_quad=self.q-[12, 0])
        left = cv2.cvtColor(self.left, cv2.COLOR_BGR2GRAY)
        other = np.roll(left, -12, 1)
        left[85:158, 302:305] = 65
        far = other.copy()
        far[85:158, 302:305] = 65
        self.assertTrue(_divider(left, self.q))
        self.assertFalse(_divider(far, m["right_quad"]))
        self.assertTrue(_clear_interior(left, far, m))
        for image in (other, np.roll(left, -12, 1), np.roll(left, -16, 1)):
            self.assertFalse(_clear_interior(left, image, m))
        for section in (slice(85, 110), slice(110, 133), slice(133, 158)):
            missing = far.copy()
            missing[section, 302:305] = 20
            self.assertFalse(_clear_interior(left, missing, m))
        left[85:158, 225:230] = 180
        self.assertFalse(_clear_interior(left, far, m))


if __name__ == "__main__":
    unittest.main()
