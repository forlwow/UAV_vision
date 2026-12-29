"""已到位原格遇到低分截断框和合框时，仍须在两幅图上重新量出四边。"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.window_seed.tests.association.test_pane_follow import pose
from vb09.perception.window.association import Association
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.guidance_boxes import projected_match
from vb09.perception.window.pane_follow import follow_pane


class WeakPaneTest(unittest.TestCase):
    def setUp(self):
        self.camera = (960, 540, 800., 480., 270., .06)
        self.cfg = WindowConfig()
        self.box = [352, 115, 513, 391]
        self.q = np.float32([[352, 115], [513, 115], [513, 391], [352, 391]])
        self.left = np.full((540, 960, 3), 205, np.uint8)
        cv2.fillConvexPoly(self.left, self.q.astype(np.int32), (20, 20, 20))
        self.world = np.column_stack(((self.q-[480., 270.])/800., np.ones(4))) * [4., -4., 4.]
        self.a = Association(self.camera)
        self.a.bind(self.box, pose(1.), self.q, outline_image=cv2.cvtColor(self.left, cv2.COLOR_BGR2GRAY))
        # J6 #259 的两种竞争形状。另有一块完全位于窗内的小反光轮廓。
        self.boxes = [[349, 26, 503, 383], [406, 112, 516, 390]]
        self.scores = [.027, .106]
        small = [[477, 195], [503, 197], [501, 286], [476, 284]]
        self.items = [dict(boundary="frame_outer", polygon=small)]
        for t in (1.2, 1.4):
            self.confirm(t)
        self.assertTrue(self.a.anchor(self.world, 1.4))

    def confirm(self, t):
        r = self.observe(t, boxes=[self.box], scores=[.8], stable_pane=False)
        self.assertEqual(r["via"], "yolo")
        self.assertTrue(self.a.review(t, "fit"))
        self.a.depth(4.)

    def observe(self, t=1.6, *, shift=0, disp=12, right=None, box_iou=.30, boxes=None,
                scores=None, **options):
        left = np.roll(self.left, shift, 1)
        if right is None:
            right = np.roll(left, -disp, 1)
        det = dict(boxes=self.boxes if boxes is None else boxes,
                   scores=self.scores if scores is None else scores,
                   items=self.items, size=self.camera[:2], box_iou=box_iou)
        opts = dict(allow_stereo_follow=True, docked_until=4., stable_pane=True,
                    trusted_corners=self.world)
        opts.update(options)
        return self.a.match(left, det, pose(t), right=right, cfg=self.cfg, **opts)

    def assert_veto(self, **kwargs):
        result = self.observe(**kwargs)
        self.assertEqual(result["via"], "ambiguous")
        self.assertNotIn("weak_ambiguity", result)
        self.assertIsNone(result["raw_quad"])
        self.assertFalse(self.a.review(1.6, "fit"))

    def test_local_measurement_not_prediction_and_no_vote(self):
        r = self.observe(shift=3)
        self.assertEqual(r["via"], "stereo")
        self.assertTrue(r["weak_ambiguity"] and r["stereo_only"] and r["followed_edges"])
        self.assertEqual(r["weak_ambiguity_reason"], "fragment_stereo")
        np.testing.assert_allclose(r["raw_quad"], self.q+[3, 0], atol=.6)
        np.testing.assert_allclose(r["right_quad"], self.q-[9, 0], atol=.6)
        self.assertTrue(self.a.review(1.6, "fit"))
        self.a.depth(5.)
        self.assertEqual((self.a._last_supported, self.a.z), (1.4, 4.))
        self.assertFalse(self.a.anchor(self.world, 1.6))
        self.assertEqual(self.a.world_stamp, 1.4)

    def test_missing_right_cannot_flow_or_rebind(self):
        with patch("vb09.perception.window.association._flow") as flow:
            r = self.observe(right=np.zeros_like(self.left), local_pane=self.fail)
        flow.assert_not_called()
        self.assertEqual(r["via"], "lost")
        self.assertTrue(r["weak_ambiguity"])
        self.assertEqual(r["weak_ambiguity_reason"], "fragment_no_measurement")
        self.assertIsNone(r["box"])
        self.assertIsNone(r["raw_quad"])
        self.assertFalse(self.a.review(1.6, "fit"))
        self.assertEqual(self.a.stamp, 1.4)
        self.confirm(1.8)

    def test_needs_authorization_and_recent_support(self):
        for kwargs in (dict(stable_pane=False), dict(docked_until=None),
                       dict(docked_until=1.59), dict(allow_stereo_follow=False),
                       dict(t=2.6)):
            with self.subTest(**kwargs):
                self.setUp()
                self.assert_veto(**kwargs)

    def test_missing_right_does_not_override_iou_or_depth_conflict(self):
        # 改变同一射线上的距离不会改变二维投影。没有可用双目时也不能
        # 降级此类矛盾，且不可将操作者收紧的关联门限当作普通漏测。
        for kwargs in (dict(box_iou=.85), dict(trusted_corners=self.world*1.25),
                       dict(trusted_corners=self.world*.75)):
            with self.subTest(**kwargs):
                self.setUp()
                self.assert_veto(right=np.zeros_like(self.left), **kwargs)
                self.assertEqual((self.a.stamp, self.a.world_stamp), (1.4, 1.4))

    def test_world_and_stereo_conflicts_remain_hard(self):
        for kwargs in (dict(trusted_corners=self.world+[.8, 0., 0.]),
                       dict(trusted_corners=self.world*1.10), dict(disp=18),
                       dict(trusted_corners=np.full((4, 3), np.nan)), dict(box_iou=.85)):
            with self.subTest(**kwargs):
                self.setUp()
                self.assert_veto(**kwargs)

    def test_no_automatic_choice_between_real_rivals(self):
        rivals = [[322, 115, 483, 391], [382, 115, 543, 391]]
        split = [[340, 115, 455, 391], [410, 115, 525, 391]]
        row = [[x, 115, x+53, 391] for x in (352, 405, 458)]
        for boxes, scores in ((self.boxes, [.80, .82]), (rivals, [.04, .04]),
                              (split, [.04, .04]), (self.boxes+row, self.scores+[.04]*3)):
            with self.subTest(boxes=boxes):
                self.setUp()
                self.assertEqual(projected_match(np.array(boxes), scores, np.array(self.box))[1],
                                 "ambiguous")
                self.assert_veto(boxes=boxes, scores=scores)

    def test_measured_divider_vetoes_weak_competition(self):
        for x in (390, 458):
            with self.subTest(x=x):
                self.setUp()
                self.items.append(dict(boundary="frame_outer",
                                       polygon=[[352, 115], [x, 115], [x, 391], [352, 391]]))
                self.assert_veto()

    def test_two_strong_subpanes_cannot_have_their_union_promoted(self):
        for boxes, a, b in (([[352, 115, 419, 391], [446, 115, 513, 391]], (419, 115), (446, 391)),
                            ([[352, 115, 513, 225], [352, 281, 513, 391]], (352, 225), (513, 281))):
            with self.subTest(children=boxes):
                self.setUp()
                self.boxes.extend(boxes)
                self.scores.extend([.94, .93])
                cv2.rectangle(self.left, a, b, (200, 200, 200), -1)
                self.assert_veto()

    def test_incompatible_disparities_cannot_become_a_weak_gap(self):
        q = self.q.copy()
        q[[0, 3], 0] -= 16
        q[[1, 2], 0] -= 21
        right = np.full_like(self.left, 205)
        cv2.fillConvexPoly(right, q.astype(np.int32), (20, 20, 20))
        self.assert_veto(right=right)

    def test_supported_subdivision_cannot_be_overridden_by_ordinary_tracking(self):
        for mode in ({}, dict(stable_pane=False, docked_until=None, allow_stereo_follow=False)):
            for measured in (True, False):
                with self.subTest(mode=mode, measured=measured):
                    self.setUp()
                    self.truncated()
                    if measured:
                        child = [[357, 117], [404, 117], [404, 265], [357, 265]]
                        self.items = [dict(boundary="frame_outer", polygon=child)]
                    else:
                        self.scores[-1] = .9
                    self.assert_veto(**mode)

    def test_long_term_reference_can_outlast_recent_anchor_but_not_the_detector(self):
        for t in (1.6, 1.8, 2.):
            self.confirm(t)
        self.assert_veto(t=2.2, trusted_corners=None)
        for t in (2.4, 2.6, 2.8, 3.):
            self.assertEqual(self.observe(t)["via"], "stereo")
            self.assertTrue(self.a.review(t, "fit"))
        self.assertEqual(self.a._last_supported, 2.)
        self.assert_veto(t=3.2)

    def truncated(self):
        # 截短的候选会把三个短条误认为贯穿的格栅，完整原格内则没有这种证据。
        self.boxes = [[356, 114, 510, 318]] + [[x, 116, x+50, 260] for x in (356, 407, 458)]
        self.scores = [.06, .018, .015, .013]
        self.items = []
        return dict(near_locked=True, stable_pane=False, docked_until=None)

    def test_near_truncated_row_can_use_a_second_recent_keyframe(self):
        self.confirm(1.6)
        self.assertTrue(self.a.anchor(self.world, 1.6))
        options = self.truncated()
        latest = self.a.outline_image

        def only_earlier(previous, *args):
            return None if previous[0] is latest else follow_pane(previous, *args)

        with patch("vb09.perception.window.pane_follow.follow_pane", side_effect=only_earlier):
            result = self.observe(1.8, shift=3, **options)
        self.assertEqual(result["via"], "stereo")
        self.assertEqual(result["weak_ambiguity_reason"], "fragment_keyframe")
        self.assertTrue(result["weak_ambiguity"] and result["stereo_only"] and result["followed_edges"])
        self.assertAlmostEqual(result["keyframe_age_s"], .4)
        np.testing.assert_allclose(result["raw_quad"], self.q+[3, 0], atol=.6)
        np.testing.assert_allclose(result["right_quad"], self.q-[9, 0], atol=.6)
        self.assertTrue(self.a.review(1.8, "fit"))
        self.assertEqual((self.a.world_stamp, self.a._last_supported), (1.6, 1.6))

    def test_near_truncated_row_needs_a_valid_independent_measurement(self):
        for kwargs in (dict(trusted_corners=None), dict(trusted_corners=self.world+[.12, 0., 0.]),
                       dict(right=np.zeros_like(self.left)), dict(disp=17), dict(shift=165),
                       dict(box_iou=.90)):
            with self.subTest(**kwargs):
                self.setUp()
                self.assert_veto(**self.truncated(), **kwargs)
        self.setUp()
        for t in (1.6, 1.8, 2., 2.2, 2.4):
            self.confirm(t)
        self.assert_veto(t=2.6, **self.truncated())  # 检测仍新，但原精锁关键帧已经过期。

    def test_near_truncated_row_rejects_grids_competitors_and_measured_children(self):
        for case in ("grid", "second", "strong_child", "measured", "moving_box"):
            with self.subTest(case=case):
                self.setUp()
                options = self.truncated()
                if case == "grid":
                    self.boxes[1:] = [[x, 116, x+50, 386] for x in (356, 407, 458)]
                elif case == "second":
                    self.boxes.append([351, 114, 513, 325])
                    self.scores.append(.03)
                elif case == "strong_child":
                    self.scores[-1] = .4
                elif case == "measured":
                    child = [[357, 117], [404, 117], [404, 265], [357, 265]]
                    self.items = [dict(boundary="frame_outer", polygon=child)]
                else:
                    self.boxes[0][1] -= 36
                    for child in self.boxes[1:]:
                        child[3] += 22
                self.assert_veto(**options)

    def test_near_first_bad_keyframe_cannot_be_replaced_by_a_good_one(self):
        self.confirm(1.6)
        self.assertTrue(self.a.anchor(self.world, 1.6))
        options = self.truncated()
        with patch("vb09.perception.window.pane_follow.follow_pane", wraps=follow_pane) as follow:
            self.assert_veto(t=1.8, disp=17, **options)
        self.assertEqual(follow.call_count, 1)

    def test_unrelated_real_edges_do_not_enter_the_near_recovery_path(self):
        # 子框未贯穿候选，原有逐帧跟边可在两目重测原格。近停靠授权不应改变结果。
        for options in (dict(near_locked=True, docked_until=None, stable_pane=False),
                        dict(near_locked=False, docked_until=None, stable_pane=False),
                        dict(near_locked=False, docked_until=4., stable_pane=True)):
            with self.subTest(**options):
                self.setUp()
                self.truncated()
                self.boxes[0][1] -= 36
                result = self.observe(**options)
                self.assertEqual(result["via"], "yolo")
                self.assertNotIn("weak_ambiguity", result)
                self.assertAlmostEqual(result["stereo_depth_m"], 4., delta=.05)
                np.testing.assert_allclose(result["raw_quad"], self.q, atol=.6)


if __name__ == "__main__":
    unittest.main()
