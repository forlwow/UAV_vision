"""长边双目复测和局部轮廓初选被过滤时的原格保护。"""
import unittest

import cv2
import numpy as np

from tools.window_seed.tests.association import test_fragment_evidence as fragments
from tools.window_seed.tests.association.test_pane_follow import pose
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.guidance_boxes import pane_candidates
from vb09.perception.window.pane_edges import measure_edges


class PaneEdgeConfidenceTest(unittest.TestCase):
    def setUp(self):
        gray = np.full((420, 640), 200, np.uint8)
        cv2.rectangle(gray, (180, 85), (300, 295), 20, -1)
        self.left = cv2.GaussianBlur(gray, (5, 5), 1.2)
        self.right = np.roll(self.left, -6, axis=1)
        self.q = np.float32([[179.5, 84.5], [300.5, 84.5], [300.5, 295.5], [179.5, 295.5]])
        self.peer = self.q - [6., 0.]
        self.rough = self.peer.copy()
        self.rough[[1, 2], 0] -= 1.

    def measure(self, prior=None, d=None, right=None, peer=None):
        return measure_edges(self.left, self.right if right is None else right,
                             self.q, self.rough if peer is None else peer,
                             np.full(4, 6.) if d is None else np.array(d), WindowConfig(), prior)

    def test_supported_long_edge_measured_at_the_same_gray_level(self):
        # 两目原边线的梯度峰相差 1 px，按两目同一过渡重测右边。其他三边保持不变。
        confidence, revised = self.measure(-np.ones(4))
        np.testing.assert_allclose(confidence, -np.ones(4))
        np.testing.assert_allclose(revised, self.peer, atol=.05)
        for prior in (None, np.zeros(4), np.array([-1., 1., -1., -1.])):
            self.assertIsNone(self.measure(prior)[1])

    def test_opposite_missing_segments_cannot_support_each_other(self):
        cv2.rectangle(self.left, (199, 74), (230, 95), 20, -1)
        cv2.rectangle(self.right, (242, 74), (273, 95), 20, -1)
        confidence, revised = self.measure(peer=self.peer)
        self.assertLess(abs(confidence[0]), .5)
        self.assertIsNone(revised)

    def test_each_edge_needs_its_own_current_stereo_support(self):
        for side, region in enumerate(((slice(70, 100), slice(180, 285)),
                                       (slice(90, 290), slice(280, 310)),
                                       (slice(280, 310), slice(180, 285)),
                                       (slice(90, 290), slice(160, 190)))):
            with self.subTest(side=side):
                right = self.right.copy()
                right[region] = 20
                signed, _ = self.measure(right=right)
                self.assertLess(abs(signed[side]), .20)
                self.assertGreater(min(np.delete(abs(signed), side)), .80)
        self.assertIsNone(self.measure(-np.ones(4), right=255-self.right)[1])

    def test_invalid_missing_or_conflicting_data_cannot_be_averaged(self):
        two_bad = self.rough.copy()
        two_bad[[0, 3], 0] += 1.
        for kw in (dict(d=[6., np.nan, 6., 6.]), dict(d=[6., 6., 4., 6.]),
                   dict(peer=two_bad), dict(right=np.roll(self.right, -4, axis=1))):
            with self.subTest(kw=list(kw)):
                self.assertIsNone(self.measure(-np.ones(4), **kw)[1])


class HiddenPartialTest(unittest.TestCase):
    def setUp(self):
        fixture = fragments.FragmentEvidenceTest()
        fixture.setUp()
        self.fixture = fixture

    def observe(self, *, bar=False, far=True, rival=False, t=1.6):
        f = self.fixture
        left = f.left.copy()
        right = np.roll(left, -6, axis=1)
        for image, dx in ((left, 0), (right, -4 if far else -6)):
            cv2.rectangle(image, (196+dx, 230), (283+dx, 270), (95,)*3, -1)
            cv2.rectangle(image, (245+dx, 230), (258+dx, 270), (45,)*3, -1)
        if bar:
            cv2.line(right, (174, 230), (294, 230), (205,)*3, 5)
        boxes = [f.box, [10, 10, 610, 410]] + ([[200, 85, 320, 295]] if rival else [])
        detections = dict(boxes=boxes, scores=[.8]*len(boxes), items=[f.partial])
        # 多行外圈使局部轮廓不可选。后续不能把这一拍误当成只有框而没有冲突。
        self.assertEqual(pane_candidates(dict(detections, size=f.camera[:2])), [])
        return f.observe(t, image=left, right=right, **detections)

    def test_independent_box_two_recent_pairs_and_measured_background_required(self):
        r = self.observe()
        self.assertTrue(r["background_cut"] and r["followed_edges"])
        self.assertGreaterEqual(min(r["edge_confidence"]), .70)
        np.testing.assert_allclose(r["raw_quad"], self.fixture.quad, atol=.6)
        for opts in (dict(bar=True), dict(far=False), dict(rival=True), dict(t=2.1)):
            with self.subTest(opts=opts):
                self.setUp()
                r = self.observe(**opts)
                self.assertEqual(r["via"], "ambiguous")
                self.assertIsNone(r["raw_quad"])
                self.assertEqual(self.fixture.a._last_supported, 1.4)

    def test_weaker_views_cannot_extend_edge_history(self):
        f = self.fixture
        for t, reason, limited in ((1.6, "fit", True), (1.8, "current_view_conflict", False)):
            f.observe(t, boxes=[f.box], scores=[.8])
            f.a.review(t, reason, limited=limited)
        self.assertEqual([t for t, _ in f.a._edge_history], [1.4, 1.2])
        self.assertIsNone(f.a._edge_prior(2.2, WindowConfig()))
        f.a.bind(f.box, pose(2.), f.quad, outline_image=f.a.outline_image)
        self.assertFalse(f.a._edge_history)
        self.assertEqual(self.observe(t=2.2)["via"], "ambiguous")

    def test_one_missing_historical_edge_vetoes_recovery(self):
        self.fixture.a._edge_history[0][1][2] = 0.
        self.assertEqual(self.observe()["via"], "ambiguous")
        self.assertEqual(self.fixture.a._last_supported, 1.4)


if __name__ == "__main__":
    unittest.main()
