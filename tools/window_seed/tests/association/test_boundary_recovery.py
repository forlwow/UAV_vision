"""离线双目合成窗。原边、短时搜索图和插件提示不能彼此续期或解除分格冲突。"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.window_seed.tests.association import test_pane_stereo_review as stereo
from tools.window_seed.tests.association.test_pane_follow import pose
from vb09.perception.window.association_edges import same_box_alternatives
from vb09.perception.window.pane_follow import _track
from vb09.perception.window.pane_lines import stereo_pane


class BoundaryRecoveryTest(unittest.TestCase):
    def setUp(self):
        f = self.f = stereo.PaneStereoReviewTest()
        f.setUp()
        f.confirm()
        self.a = f.a
        self.det = dict(boxes=[f.box], scores=[.9], items=[], size=self.a.size, hint_quad=f.q+[1., 1.])

    def test_stereo_bias_retains_only_a_search_image_before_handoff(self):
        a, f = self.a, self.f
        q, image, seed = a.quad, a.outline_image, a.seed
        world = np.column_stack(((q-f.camera[3:5])/480., np.ones(4)))*[8., -8., 8.]
        self.assertTrue(a.anchor(world, 1.4))
        for t in (1.6, 1.8, 2., 2.2, 2.4):
            measured = f.observe(t, [f.box], allow=False, shift=2)
            self.assertTrue(measured["followed_edges"])
            self.assertEqual(bool(measured.get("temporary_seed")), t > 2.)
            self.assertFalse(a.review(t, "stereo_bias", limited=True))
            self.assertEqual(a._hint[0], min(t, 2.))
            a.depth(4.)
            self.assertFalse(a.anchor(world, t))
            self.assertEqual((a.world_stamp, a.stamp, a.z, a._last_supported), (1.4, 1.4, 8., 1.4))
            self.assertIs(a.quad, q)
            self.assertIs(a.outline_image, image)
            self.assertIs(a.seed, seed)
        self.assertIsNone(f.observe(2.41, [f.box], allow=False)["raw_quad"])

    def test_search_image_needs_new_detection_and_cannot_renew_a_coarse_result(self):
        f = self.f
        f.observe(2., [f.box], allow=False)
        self.assertFalse(self.a.review(2., "stereo_bias", limited=True))
        self.assertIsNone(f.observe(2.1, allow=False)["raw_quad"])
        self.assertTrue(f.observe(2.2, [f.box], allow=False)["temporary_seed"])
        self.assertFalse(self.a.review(2.2, "collect", limited=True))
        self.assertEqual((self.a.stamp, self.a._hint[0]), (1.4, 2.))
        rivals = [[155, 85, 275, 295], [205, 85, 325, 295]]
        self.assertEqual(f.observe(2.3, rivals, allow=False)["via"], "ambiguous")
        self.a.bind(f.box, pose(2.4), f.q, outline_image=self.a.outline_image)
        self.assertIsNone(self.a._hint)
        self.assertIsNone(self.a.boundary_check(pose(2.6), f.cfg))

    def test_strong_stereo_can_move_the_search_start_but_never_its_deadline(self):
        f, a = self.f, self.a
        f.observe(2., [f.box], shift=1)
        self.assertFalse(a.review(2., "current_view_conflict"))
        seed = a._hint
        self.assertTrue(f.observe(2.2, [f.box], shift=2)["temporary_seed"])
        self.assertFalse(a.review(2.2, "disparity_conflict"))
        self.assertIsNot(a._hint[1], seed[1])
        self.assertEqual((a.stamp, a._last_supported, a._hint[0]), (1.4, 1.4, 2.))
        self.assertTrue(f.observe(2.4, [f.box], shift=3)["temporary_seed"])
        self.assertTrue(a.review(2.4, "fit", limited=True))
        a.depth(5.)
        self.assertIsNone(a._hint)
        self.assertEqual((a.stamp, a._last_supported, a.z, a._edge_history[0][0]), (2.4, 1.4, 8., 1.4))
        self.assertIsNone(f.observe(2.6)["raw_quad"])

    def test_precise_anchor_keeps_its_own_current_view_review(self):
        a, f = self.a, self.f
        world = np.column_stack(((a.quad-f.camera[3:5])/480., np.ones(4)))*[8., -8., 8.]
        self.assertIsNotNone(a.boundary_check(pose(1.6), f.cfg))
        self.assertTrue(a.anchor(world, 1.4))
        self.assertIsNone(a.boundary_check(pose(1.6), f.cfg))

    def test_native_retry_needs_a_gap_and_current_stereo(self):
        f = self.f

        def only_native(*args, **kw):
            return _track(*args, **kw) if kw.get("native") else None

        with patch("vb09.perception.window.pane_follow._track", side_effect=only_native):
            self.assertIsNone(f.observe(1.5, [f.box])["raw_quad"])
            self.assertIsNone(f.observe(1.6, [f.box], right=np.zeros_like(f.left))["raw_quad"])
            result = f.observe(1.8, [f.box], shift=2)
            self.assertTrue(result["native_retry"])
            np.testing.assert_allclose(result["raw_quad"], f.q+[2., 0.], atol=.6)
            np.testing.assert_allclose(result["right_quad"], f.q-[4., 0.], atol=.6)
            self.assertFalse(self.a.review(1.8, "disparity_conflict"))
            self.assertIsNone(self.a._hint)
            self.assertEqual(self.a.stamp, 1.4)

    def test_only_the_opposite_side_of_the_same_rail_can_restore_the_old_edge(self):
        f = self.f
        left = f.left.copy()
        cv2.rectangle(left, (270, 96), (289, 284), (205,)*3, -1)
        right = np.roll(left, -6, axis=1)
        check = self.a.boundary_check(pose(1.6), f.cfg)

        def candidate(x, index=0):
            q = np.array([[179.5, 84.5], [x, 84.5], [x, 295.5], [179.5, 295.5]])
            return dict(raw_quad=q.tolist(), right_quad=(q-[6., 0.]).tolist(), index=index,
                        box=np.r_[q.min(0), q.max(0)].tolist(), stereo_depth_m=8.)

        best, same = candidate(289.5), candidate(300.5)

        def choose(other, det=None):
            ranked = [(2.5, np.array(best["box"]), best), (2.3, np.array(other["box"]), other)]
            options = same_box_alternatives(ranked, det or self.det, self.a.box, self.a.size)
            return check(left, right, best, options)

        restored = choose(same)
        self.assertTrue(restored["boundary_restored"])
        self.assertEqual(restored["raw_quad"], same["raw_quad"])
        self.assertEqual(restored["right_quad"], same["right_quad"])
        self.assertIsNone(choose(dict(same, index=1)))
        self.assertIsNone(choose(dict(same, right_quad=best["right_quad"])))
        self.assertIsNone(choose(dict(same, stereo_depth_m=6.)))
        self.assertIsNone(choose(same, dict(self.det, boxes=[f.box, [265, 85, 300, 295]], scores=[.9, .8])))
        self.assertIsNone(check(left, right, best, []))
        self.assertIsNone(self.a.boundary_check(pose(2.6), f.cfg)(left, right, best, [same]))
        for eyes in ((True, False), (False, True)):
            with patch("vb09.perception.window.association_edges._divider", side_effect=eyes):
                self.assertIsNone(choose(same))
        self.assertEqual(self.a.stamp, 1.4)

    def local(self, *, left=None, right=None, t=1.6, det=None):
        f = self.f
        return stereo_pane(f.left if left is None else left, f.right if right is None else right,
                           f.camera, det or self.det, projected_box=self.a.box, cfg=f.cfg,
                           boundary_check=self.a.boundary_check(pose(t), f.cfg))

    def test_hint_is_only_a_seed_for_real_left_and_right_lines(self):
        f = self.f
        with patch("vb09.perception.window.pane_lines._left_candidates", return_value=[]):
            result = self.local()
            self.assertTrue(result["hint_remeasured"])
            self.assertFalse(np.allclose(result["raw_quad"], self.det["hint_quad"]))
            np.testing.assert_allclose(result["raw_quad"], f.q, atol=.6)
            np.testing.assert_allclose(result["right_quad"], f.q-[6., 0.], atol=.7)
            self.assertIsNone(self.local(left=np.zeros_like(f.left)))
            self.assertIsNone(self.local(right=np.zeros_like(f.right)))
            self.assertIsNone(self.local(det=dict(self.det, hint_quad=f.q+[10., 0.])))
            self.assertIsNone(self.local(det=dict(self.det, hint_quad=[[1., 2.]])))
            self.assertIsNone(stereo_pane(f.left, f.right, f.camera, self.det, click_px=(230, 190)))
            self.assertIsNone(stereo_pane(f.left, f.right, f.camera, self.det, projected_box=f.box))
            self.assertNotIn("raw_quad", self.local(t=2.1) or {})
            self.assertIsNone(self.local(det=dict(self.det, boxes=[f.box, [250, 85, 300, 295]],
                                                   scores=[.9, .9])))
        self.assertEqual(self.a.stamp, 1.4)

    def test_existing_left_measurement_keeps_its_right_eye_veto(self):
        with patch("vb09.perception.window.pane_lines._hint_candidate", side_effect=AssertionError):
            self.assertIsNone(self.local(right=np.zeros_like(self.f.right)))
        result = self.a.match(self.f.left, self.det, pose(1.6),
                              local_pane=lambda _: dict(boundary_veto=True), cfg=self.f.cfg)
        self.assertEqual(result["via"], "ambiguous")
        self.assertIsNone(result["raw_quad"])
        self.assertFalse(self.a.review(1.6, "collect"))
        self.assertEqual(self.a.stamp, 1.4)

    def test_hint_cannot_bridge_an_interior_divider_visible_in_one_eye(self):
        for eye, x in (("left", 220), ("right", 214)):
            with self.subTest(eye=eye), patch("vb09.perception.window.pane_lines._left_candidates", return_value=[]):
                image = getattr(self.f, eye).copy()
                cv2.rectangle(image, (x, 85), (x+6, 295), (205,)*3, -1)
                self.assertNotIn("raw_quad", self.local(**{eye: image}) or {})
