"""同格横档复核。左右独立成像，几何先验不提供替代角点。"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

if __package__:
    from .test_session import SyncWorker, command
else:
    from test_session import SyncWorker, command
from vb09.perception.window import edge_review
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.guidance_image import GuidanceObserver
from vb09.perception.window.session import WindowSession


class CrossbarTest(unittest.TestCase):
    def setUp(self):
        self.camera = (640, 480, 600., 320., 240., .06)
        self.cfg = WindowConfig()
        self.down = np.array([0., 1., 0.])
        self.corners = np.array([[220., 140.], [380., 135.], [380., 345.], [220., 340.]])
        self.disp = np.array([10., 10.5, 10.5, 10.])
        self.detected = self.corners.copy()
        self.detected[2, 1] -= 11.

    def pair(self, *, parallel=True, right_y=0., bottom_shift=0.):
        images = []
        for side in (0, 1):
            image = np.full((480, 640, 3), 180, np.uint8)
            q = self.corners.copy()
            q[:, 0] -= side * self.disp
            q[2:, 1] += bottom_shift + side * right_y
            cv2.fillConvexPoly(image, np.int32(np.rint(q * 16)), (55,)*3, cv2.LINE_AA, 4)
            if parallel:
                # 内侧窄亮条有两条对比度更高的平行边。
                a, b = q[2:] + [0., -7.]
                cv2.line(image, tuple(map(int, a)), tuple(map(int, b)), (255,)*3, 2, cv2.LINE_AA)
            images.append(image)
        return images

    def strip_pair(self, gaps, *, behind=False):
        # 窗框的实际底边更低。中间亮条与竖框相交与否由每目、每端的缺口独立控制。
        images = self.pair(parallel=False, bottom_shift=35.)
        for side, (image, (left, right)) in enumerate(zip(images, gaps)):
            ends = self.corners[[3, 2]].copy()
            ends[:, 0] -= side * (4. if behind else self.disp[[3, 2]])
            a, b = ends
            span = b[0] - a[0]
            line = np.array([a + (b - a) * left / span, b - (b - a) * right / span])
            strip = np.vstack((line, line[::-1] + [0., 12.]))
            cv2.fillConvexPoly(image, np.int32(np.rint(strip * 16)), (190,)*3, cv2.LINE_AA, 4)
        return images

    def review(self, pair, *, raw=None, q=None, disp=None):
        return edge_review.review_crossbar(
            *pair, self.detected if raw is None else raw, self.detected if q is None else q,
            self.disp if disp is None else disp, self.down, self.camera, self.cfg)

    def test_distractor_is_stronger_on_both_sides(self):
        original = self.detected.copy()
        q, ds, report = self.review(self.pair())
        self.assertEqual((report["edge"], report["moved_corner"]), ("bottom", 2))
        self.assertGreaterEqual(min(report["left_lines"], report["right_lines"]), 3)
        np.testing.assert_allclose(q, self.corners, atol=.8)
        np.testing.assert_allclose(ds, self.disp, atol=.15)
        np.testing.assert_array_equal(self.detected, original)

    def test_top_crossbar(self):
        def flip(q):
            result = q[[3, 2, 1, 0]].copy()
            result[:, 1] = 479. - result[:, 1]
            return result
        top = flip(self.detected)
        q, _, report = self.review([im[::-1].copy() for im in self.pair()], raw=top, q=top)
        self.assertEqual((report["edge"], report["moved_corner"]), ("top", 1))
        np.testing.assert_allclose(q, flip(self.corners), atol=.8)

    def test_no_search_without_opposing_trends(self):
        pair = self.pair()
        with patch.object(edge_review, "_lines", side_effect=AssertionError("unexpected search")):
            self.assertIsNone(self.review(pair, q=self.corners, raw=self.corners))
            self.assertIsNone(self.review(pair, disp=[10.] * 4))
            self.assertIsNone(self.review(pair, disp=[10., 10.5, 9.5, 10.]))
            self.assertIsNone(self.review(pair, disp=[10., 10.5, None, None]))
            tilted = self.detected.copy()
            tilted[3, 0] += 5.
            self.assertIsNone(self.review(pair, q=tilted))

    def test_missing_peer_conflicting_row_or_absent_side(self):
        left, right = self.pair()
        self.assertIsNone(self.review((left, np.zeros_like(right))))
        self.assertIsNone(self.review(self.pair(right_y=3.)))
        left[165:320, 200:240] = 180
        self.assertIsNone(self.review((left, right)))

    def test_floating_strip_cannot_supply_corners_on_vertical_edges(self):
        pair = self.strip_pair([(30., 30.)] * 2, behind=True)
        self.assertIsNone(self.review(pair))
        sensors = dict(t=1., dt=.2, pose_ok=True, p=[0.]*3, v=[0.]*3, yaw=0., R=np.diag([1., -1., 1.]))
        q = self.detected
        box = np.r_[q.min(0), q.max(0)]
        observer = GuidanceObserver(self.camera, self.cfg)
        _, detail = observer.observe(*pair, sensors, box, q, corner_source="plugin")
        self.assertNotIn("edge_review", detail)
        self.assertEqual(detail["edges"], 3)
        self.assertAlmostEqual(detail["quad"][2][1], q[2, 1], delta=1.)

    def test_gap_at_either_end_in_either_eye_blocks_intersection(self):
        self.assertIsNotNone(self.review(self.strip_pair([(0., 0.)] * 2)))
        for eye in (0, 1):
            for end in (0, 1):
                with self.subTest(eye=eye, end=end):
                    gaps = np.zeros((2, 2))
                    gaps[eye, end] = 12.
                    self.assertIsNone(self.review(self.strip_pair(gaps)))

    def test_disconnected_vertical_sides_cannot_supply_corners(self):
        def broken(sides):
            pair = self.pair(parallel=False)
            for eye, i in sides:
                sign = 1 if i == 2 else -1
                x, y = np.rint(self.corners[i] - [eye * self.disp[i], 0.]).astype(int)
                # 保留横档，单独抹掉竖框末端 18 行，中间贴线和横档两端仍有支持。
                cv2.rectangle(pair[eye], (x-sign, y-18), (x+14*sign, y-1), (55,)*3, -1)
            return pair

        sides = [(eye, i) for eye in (0, 1) for i in (2, 3)]
        for side in sides:
            with self.subTest(side=side):
                self.assertIsNone(self.review(broken([side])))
        pair = broken(sides)
        self.assertIsNone(self.review(pair))
        q = self.detected
        sensors = dict(t=1., dt=.2, pose_ok=True, p=[0.]*3, v=[0.]*3, yaw=0., R=np.diag([1., -1., 1.]))
        observer = GuidanceObserver(self.camera, self.cfg)
        _, detail = observer.observe(*pair, sensors, np.r_[q.min(0), q.max(0)], q, corner_source="plugin")
        self.assertNotIn("edge_review", detail)
        self.assertEqual(detail["edges"], 3)
        self.assertAlmostEqual(detail["quad"][2][1], q[2, 1], delta=1.)

    def test_raw_detection_cannot_change_two_corners(self):
        raw = self.detected.copy()
        raw[3, 1] -= 3.
        self.assertIsNone(self.review(self.pair(), raw=raw))

    def test_ambiguous_pair_rejects_both_orders(self):
        pair = self.pair()
        find_lines = edge_review._lines

        def alternatives(*args):
            lines = find_lines(*args)
            # 注入另一条各自可行的边线，验证歧义处理不依赖候选顺序。
            extra = [(sign, fit + [0., .7]) for sign, fit in lines]
            groups = (lines, extra)
            return [line for index in order for line in groups[index]]

        with patch.object(edge_review, "_lines", side_effect=alternatives):
            for order in ((1,), (1, 0), (0, 1)):
                with self.subTest(order=order):
                    self.assertEqual(self.review(pair) is None, len(order) == 2)

    def test_explicit_stereo_conflict_cannot_be_repaired(self):
        def conflict(*args, conflicts):
            conflicts.add(2)
            return self.disp.tolist()
        with patch.object(edge_review, "match_window", side_effect=conflict) as check:
            self.assertIsNone(self.review(self.pair()))
            check.assert_called()

    def test_guidance_plugin_and_independent_stereo_follow(self):
        pair = self.pair(parallel=False)
        sensors = dict(t=1., dt=.2, pose_ok=True, p=[0.]*3, v=[0.]*3, yaw=0., R=np.diag([1., -1., 1.]))
        q = self.detected
        box = np.r_[q.min(0), q.max(0)]
        observer = GuidanceObserver(self.camera, self.cfg)
        _, detail = observer.observe(*pair, sensors, box, q, corner_source="plugin")
        self.assertEqual(detail["edge_review"]["moved_corner"], 2)
        np.testing.assert_allclose(detail["quad"], self.corners, atol=.8)
        np.testing.assert_allclose(observer.history.previous[1], detail["quad"])

        peer = q.copy()
        peer[:, 0] -= self.disp
        follow = GuidanceObserver(self.camera, self.cfg)
        with patch("vb09.perception.window.guidance_image.review_crossbar") as review:
            _, detail = follow.observe(*pair, sensors, box, q, corner_source="stereo_lines",
                                       right_quad=peer, followed_edges=True)
            review.assert_not_called()
        np.testing.assert_allclose(detail["quad"], q)
        self.assertNotIn("edge_review", detail)

    def test_positioning_preserves_plugin_contour_and_requires_id(self):
        pair = self.pair(parallel=False)
        w, h, f, cx, cy, baseline = self.camera
        rig = SimpleNamespace(size=(w, h), f=f, cx=cx, cy=cy, B=baseline, R1=np.eye(3))
        pose = np.eye(4)
        pose[:3, :3] = [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
        for identified in (True, False):
            item = dict(polygon=self.detected.tolist(), boundary="frame_outer", score=.9)
            if identified:
                item["track_id"] = 1
            worker = SyncWorker()
            worker.post = lambda items: [item]
            session = WindowSession(rig, self.cfg, worker, recording=True, clock=lambda: 1., localize_only=True)
            self.addCleanup(session.close)
            session.push(*pair, 1, 10., T_WC=pose)
            session.poll_recording()
            session.action(command(session.snapshot(), "select", idx=0))
            with patch.object(edge_review, "review_crossbar", wraps=edge_review.review_crossbar) as review:
                frame = session.push(*pair, 2, 10.1, T_WC=pose)
            self.assertFalse(frame.target.valid)
            self.assertFalse(session.snapshot()["approach_allowed"])
            if not identified:
                review.assert_not_called()
                continue
            review.assert_called_once()
            current = frame.cands[0]
            np.testing.assert_array_equal(current["polygon"], self.detected)
            self.assertEqual(current["edge_review"]["moved_corner"], 2)
            np.testing.assert_allclose(current["quad"], self.corners, atol=.8)
            np.testing.assert_allclose(session.history.previous[1], current["quad"])


if __name__ == "__main__":
    unittest.main()
