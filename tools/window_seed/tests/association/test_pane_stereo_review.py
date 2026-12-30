"""锁定后的双目独立复测。使用合成双目对，不接收飞控或外部输入。"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.window_seed.tests.association.test_pane_follow import pose
from vb09.perception.window.association import Association
from vb09.perception.window.config import WindowConfig


class PaneStereoReviewTest(unittest.TestCase):
    def setUp(self):
        self.camera = (640, 420, 480., 320., 210., .10)
        self.cfg = WindowConfig()
        self.left = np.full((420, 640, 3), 215, np.uint8)
        cv2.rectangle(self.left, (180, 85), (300, 295), (20, 20, 20), -1)
        self.right = np.roll(self.left, -6, 1)
        self.q = np.float32([[180, 85], [300, 85], [300, 295], [180, 295]])
        self.box = [180, 85, 300, 295]
        self.a = Association(self.camera)
        self.a.bind(self.box, pose(1.), self.q, outline_image=cv2.cvtColor(self.left, cv2.COLOR_BGR2GRAY))

    def observe(self, t, boxes=(), *, allow=True, shift=0, right=None, items=(), scores=None):
        det = dict(boxes=boxes, scores=scores or [.85]*len(boxes), items=items, size=self.camera[:2])
        peer = self.right if right is None else right
        return self.a.match(np.roll(self.left, shift, 1), det, pose(t),
                            right=np.roll(peer, shift, 1), cfg=self.cfg, allow_stereo_follow=allow)

    def confirm(self):
        for t in (1.2, 1.4):
            self.assertEqual(self.observe(t, [self.box], allow=False)["via"], "yolo")
            self.assertTrue(self.a.review(t, "collect"))
            self.a.depth(8.)

    def test_stereo_needs_confirmation_and_guidance(self):
        self.assertIsNone(self.observe(1.1)["raw_quad"])
        self.confirm()
        self.assertIsNone(self.observe(1.5, allow=False)["raw_quad"])
        obs = self.observe(1.6, shift=3)
        self.assertEqual(obs["via"], "stereo")
        self.assertTrue(obs["stereo_only"] and obs["followed_edges"])
        np.testing.assert_allclose(obs["raw_quad"], self.q+[3., 0.], atol=.6)
        np.testing.assert_allclose(obs["right_quad"], self.q-[3., 0.], atol=.6)

    def test_stereo_cannot_renew_detector_age_or_change_anchor(self):
        self.confirm()
        for t in (1.6, 1.8, 2., 2.2, 2.4):
            self.assertEqual(self.observe(t)["via"], "stereo")
            self.assertTrue(self.a.review(t, "fit"))
            self.a.depth(9.)
            self.assertEqual(self.a.z, 8.)
            xyz = np.column_stack(((self.a.quad - self.camera[3:5])/480., np.ones(4)))
            self.assertFalse(self.a.anchor(8.*xyz@self.a.rot.T, t))
        self.assertIsNone(self.observe(2.6)["raw_quad"])
        self.assertEqual(self.observe(2.8, [self.box])["via"], "yolo")
        self.assertTrue(self.a.review(2.8, "fit"))
        self.assertEqual(self.observe(3.)["via"], "stereo")

    def test_explicit_competition_and_split_row_block_stereo(self):
        self.confirm()
        competitors = [[x, 85, x+120, 295] for x in (155, 205)]
        children = [[x, 85, x+40, 295] for x in (180, 220, 260)]
        for bs in (competitors, children):
            m = self.observe(1.6, bs)
            self.assertEqual(m["via"], "ambiguous")
            self.assertIsNone(m["raw_quad"])

    def test_bad_pair_or_new_depth_cannot_replace_missing_detection(self):
        self.confirm()
        for right in (np.zeros_like(self.left), np.roll(self.left, -10, 1)):
            self.assertIsNone(self.observe(1.6, right=right)["raw_quad"])

    def test_refreshing_projection_does_not_revoke_identity_but_binding_does(self):
        self.confirm()
        self.a._save_rays(8.)
        self.assertEqual(self.a.seed_age, 0)
        self.assertEqual(self.observe(1.6)["via"], "stereo")
        self.a.bind(self.box, pose(1.8), self.q, outline_image=self.a.outline_image)
        self.observe(2., [self.box])
        self.a.review(2., "fit")
        self.a.depth(8.)
        self.assertIsNone(self.observe(2.2)["raw_quad"])

    def test_weak_partial_strip_is_review_only_and_cannot_renew_itself(self):
        self.confirm()
        strips = [[180, 85, 220, 295], [220, 85, 260, 295], [260, 85, 300, 230]]
        scores = [.03, .04, .02]
        self.assertIsNone(self.observe(1.5, strips, scores=scores, allow=False)["raw_quad"])
        for t in (1.6, 1.8, 2., 2.2, 2.4):
            self.assertEqual(self.observe(t, strips, scores=scores)["via"], "stereo")
            self.assertTrue(self.a.review(t, "fit"))
        self.assertEqual(self.observe(2.6, strips, scores=scores)["via"], "ambiguous")

    def test_weak_strip_does_not_override_full_dividers_or_competitors(self):
        for extra, scores, height in (([], [.04]*3, 295), ([], [.04, .05, .80], 230),
                                      ([[180, 25, 300, 235]], [.02]*3+[.80], 230),
                                      ([[180, 25, 300, 235], self.box], [.02]*5, 230)):
            with self.subTest(extra=extra, scores=scores, height=height):
                self.setUp()
                self.confirm()
                strips = [[180, 85, 220, 295], [220, 85, 260, 295], [260, 85, 300, height]]
                self.assertEqual(self.observe(1.6, strips+extra, scores=scores)["via"], "ambiguous")

    def test_weak_strip_with_measured_child_cannot_be_discarded(self):
        strips = [[180, 85, 220, 295], [220, 85, 260, 295], [260, 85, 300, 250]]
        for height, count in ((295, 3), (250, 3), (250, 1)):
            with self.subTest(height=height, count=count):
                self.setUp()
                self.confirm()
                items = [dict(boundary="frame_outer",
                              polygon=[[a, b], [c, b], [c, h], [a, h]])
                         for (a, b, c, _), h in zip(strips, (295, 295, height))]
                result = self.observe(1.6, strips, scores=[.8, .8, .05], items=items[-count:])
                self.assertEqual(result["via"], "ambiguous")
                self.assertIsNone(result["raw_quad"])
                self.assertFalse(self.a.review(1.6, "fit"))
                self.assertEqual(self.a.stamp, 1.4)

    def test_projected_competitors_always_veto_independent_follow(self):
        rivals = [[170, 85, 255, 295], [225, 85, 310, 295]]
        strips = [[180, 85, 220, 295], [220, 85, 260, 295], [260, 85, 300, 250]]
        for boxes, scores in ((rivals, [.9, .9]), (strips + rivals, [.8, .8, .05, .9, .9])):
            with self.subTest(boxes=boxes):
                self.setUp()
                self.confirm()
                result = self.observe(1.6, boxes, scores=scores)
                self.assertEqual(result["via"], "ambiguous")
                self.assertIsNone(result["raw_quad"])
                self.assertEqual(self.a.stamp, 1.4)

    def test_unrelated_measured_window_does_not_vote_on_weak_strip(self):
        for a, b in ((380, 420), (270, 360)):
            with self.subTest(left=a):
                self.setUp()
                self.confirm()
                boxes = [[180, 85, 220, 295], [220, 85, 260, 295], [260, 85, 300, 250],
                         [a, 85, b, 250]]
                item = dict(boundary="frame_outer", polygon=[[a, 85], [b, 85], [b, 250], [a, 250]])
                result = self.observe(1.6, boxes, scores=[.8, .8, .05, .02], items=[item])
                self.assertEqual(result["via"], "stereo")
                self.assertTrue(result["stereo_only"])

    def test_single_measured_partial_competitor_keeps_identity_veto(self):
        strips = [[180, 85, 220, 295], [220, 85, 260, 295], [260, 85, 300, 250]]
        for x in (255, 265, 270):
            with self.subTest(right=x):
                self.setUp()
                self.confirm()
                item = dict(boundary="frame_outer", polygon=[[180, 85], [x, 85], [x, 295], [180, 295]])
                result = self.observe(1.6, strips+[[180, 85, x, 295]], scores=[.8, .8, .05, .9],
                                      items=[item])
                self.assertEqual(result["via"], "ambiguous")
                self.assertIsNone(result["raw_quad"])

    def test_three_consistent_offsets_only_reseed_real_edge_search(self):
        from vb09.perception.window.pane_follow import _track
        gray = cv2.cvtColor(self.left, cv2.COLOR_BGR2GRAY)
        cur = self.q + np.float32([3., 0.])
        cur[2, 0] += 6.
        valid = np.ones((4, 1), np.uint8)

        def flow(old, new, q, guess, **kw):
            return (cur.copy() if old is gray else self.q.copy()), valid, None

        with patch.object(cv2, "calcOpticalFlowPyrLK", side_effect=flow), \
                patch("vb09.perception.window.pane_follow._patches", return_value=np.ones((4, 1))):
            current = np.roll(gray, 3, 1)
            self.assertIsNone(_track(gray, self.q, current, self.q, self.cfg))
            measured = _track(gray, self.q, current, self.q, self.cfg, True)
            np.testing.assert_allclose(measured, self.q + [3., 0.], atol=.6)
            self.assertIsNone(_track(gray, self.q, np.zeros_like(gray), self.q, self.cfg, True))
            cur[3, 0] += 6.
            self.assertIsNone(_track(gray, self.q, current, self.q, self.cfg, True))

    def test_conflict_does_not_replace_the_last_accepted_reference(self):
        self.confirm()
        old = self.a.quad, self.a.outline_image, self.a.seed, self.a.seed_age
        for i, reason in enumerate(("current_view_conflict", "disparity_conflict", "slant_conflict")):
            t = 1.6 + .1 * i
            self.assertIsNotNone(self.observe(t, [self.box], shift=2)["raw_quad"])
            self.assertFalse(self.a.review(t, reason))
            self.a.depth(5.)
            self.assertEqual((self.a.stamp, self.a.z), (1.4, 8.))
            self.assertIs(self.a.quad, old[0])
            self.assertIs(self.a.outline_image, old[1])
            self.assertIs(self.a.seed, old[2])
            self.assertEqual(self.a.seed_age, old[3])
            self.assertFalse(self.a.review(t, "fit"))

    def test_fine_lk_retry_requires_independent_edges(self):
        self.confirm()
        flow = cv2.calcOpticalFlowPyrLK

        def coarse_error(*args, **kw):
            q, valid, err = flow(*args, **kw)
            if kw.get("winSize") == (25, 25):
                valid[:] = 0
            return q, valid, err

        with patch.object(cv2, "calcOpticalFlowPyrLK", side_effect=coarse_error):
            self.assertEqual(self.observe(1.6, shift=2)["via"], "stereo")
            self.a.review(1.6, "fit")
            self.assertIsNone(self.observe(1.8, right=np.zeros_like(self.right))["raw_quad"])

    def test_temporary_flow_seed_alone_never_confirms_a_target(self):
        self.confirm()
        self.assertTrue(self.observe(1.6, [self.box])["followed_edges"])
        self.assertFalse(self.a.review(1.6, "disparity_conflict"))
        self.assertEqual(self.a.stamp, 1.4)
        from vb09.perception.window.pane_follow import follow_pane
        original = self.a.outline_image

        def only_temporary(previous, *args):
            return None if previous[0] is original else follow_pane(previous, *args)

        with patch("vb09.perception.window.pane_follow.follow_pane", side_effect=only_temporary):
            self.assertIsNone(self.observe(1.7)["raw_quad"])
            fresh = self.observe(1.8, [self.box])
            self.assertTrue(fresh["temporary_seed"])
            self.assertEqual(fresh["via"], "yolo")
            self.a.review(1.8, "current_view_conflict")
            self.assertEqual(self.a.stamp, 1.4)
            self.assertIsNone(self.observe(2.5, [self.box])["raw_quad"])

    def test_only_one_small_stereo_disagreement_can_be_marked(self):
        self.confirm()
        for offsets in ([0., 1.8, 0., 0.], [0., 1.8, 1.8, 0.], [0., 2.2, 0., 0.]):
            right = self.q - [6., 0.]
            right[:, 0] -= offsets
            with patch("vb09.perception.window.pane_follow._track", return_value=self.q), \
                    patch("vb09.perception.window.pane_follow._corners", return_value=right), \
                    patch("vb09.perception.window.pane_follow._match", return_value=[6.]*4):
                m = self.observe(1.6, [self.box])
            if offsets[1] == 1.8 and not offsets[2]:
                self.assertEqual(m["disputed_index"], 1)
                self.a.review(1.6, "disparity_conflict")
            else:
                self.assertIsNone(m["raw_quad"])

    def test_only_short_reflections_next_to_a_continuous_rail_are_ignored(self):
        from vb09.perception.window.pane_lines import _quads

        def sills(span, offset=63., rail=(-100., 100.)):
            groups = [[(0., x, -75., 75.)] for x in (-45., 45.)]
            groups.append([(0., -75., -45., 45.)])
            groups.append([(0., y, -span, span) for y in (offset, offset+5.)]
                          + [(0., 75., *rail)])
            return [quad[2, 1] for _, quad in _quads(groups, np.zeros(2), 20.)]

        self.assertIn(75., sills(36.))
        self.assertNotIn(75., sills(45.))  # 两条完整横档仍是分格。
        self.assertNotIn(75., sills(36., offset=30.))
        self.assertNotIn(75., sills(36., rail=(-45., 45.)))
