"""合成错位亮条和有序曝光，核对单角复测、原始反证及分段票的隔离。"""
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from vb09.perception.window import guidance_image, stereo
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.fit_evidence import fit_evidence
from vb09.perception.window.guidance_fit import GuidanceFit


_CAMERA = (420, 320, 600., 210., 160., .08)
_ROT = np.diag([1., -1., 1.])
_QUAD = np.float32([[95, 50], [325, 50], [325, 270], [95, 270]])


def _reflected_pair():
    # 窗框视差 6 px。竖边外 11 px 的强亮条视差 4.625 px，只干扰左下宽条。
    images = []
    for dx, stripe in ((0, 0.), (6, 4.625)):
        gray = np.full((320, 420), 30, np.uint8)
        cv2.rectangle(gray, (95-dx, 50), (325-dx, 270), 110, -1)
        x = round((84-stripe)*16)
        cv2.line(gray, (x, 180*16), (x, 249*16), 235, 3, cv2.LINE_AA, 4)
        images.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    return images


class CornerImageTest(unittest.TestCase):
    def observe(self, *, top=False, followed=True, **kwargs):
        images = _reflected_pair()
        q = _QUAD.copy()
        if top:
            images = [np.flipud(im).copy() for im in images]
            q[:, 1] -= 1
        observer = guidance_image.GuidanceObserver(_CAMERA)
        pose = dict(t=0., pose_ok=True, p=np.zeros(3), R=_ROT)
        obs, detail = observer.observe(*images, pose, np.r_[q.min(0), q.max(0)], q,
                                       corner_source="stereo_lines", right_quad=q-[6., 0.],
                                       followed_edges=followed, **kwargs)
        self.assertEqual(detail["fit_reason"], "collect")
        self.assertEqual(obs["hits"], 1)
        return observer.fit.views[-1], detail

    def test_reflection_is_checked_locally_but_never_enters_fit(self):
        for i in (0, 3):
            view, detail = self.observe(top=i == 0)
            check = detail["corner_review"]
            self.assertEqual(check["corner"], i)
            self.assertAlmostEqual(check["wide_px"], 4.7, delta=.15)
            for key in ("lk_px", "peer_px", "narrow_px"):
                self.assertAlmostEqual(check[key], 6., delta=.05)
            self.assertEqual(view.corner_review, (i, check["narrow_px"]))
            self.assertEqual(detail["disp"][i], view.rejected_disp[i])
            self.assertEqual(detail["disp"][i], check["wide_px"])
            self.assertTrue(np.isnan(view.disp[i]))
            self.assertEqual(np.isfinite(view.disp).sum(), 3)
            json.dumps(check, allow_nan=False)

    def test_locks_disputes_and_lk_supplements_cannot_use_this_path(self):
        for kwargs in (dict(locked=True), dict(docked_plugin=True), dict(followed=False), dict(disputed_index=3)):
            with self.subTest(kwargs=kwargs):
                view, detail = self.observe(**kwargs)
                self.assertNotIn("corner_review", detail)
                self.assertIsNone(view.corner_review)
        with patch.object(stereo, "_edge_disparity", return_value=None), \
                patch.object(guidance_image, "review_single_corner") as review:
            view, _ = self.observe()
            review.assert_not_called()
            self.assertTrue(np.isfinite(view.disp).all())

    def test_narrow_match_needs_independent_support_and_all_four_on_one_plane(self):
        gray, peer = [im[:, :, 0].copy() for im in _reflected_pair()]

        def attempt(d=4.75, lk=6., dx=6., dy=0., first=6.):
            right = _QUAD - [6., 0.]
            right[3] = _QUAD[3] - [dx, dy]
            return stereo.review_single_corner(gray, peer, _QUAD, right, [first, 6., 6., d],
                                               [6., 6., 6., lk], _CAMERA, WindowConfig())

        for kw in (dict(d=None), dict(lk=None), dict(d=4.), dict(dy=1.2), dict(lk=4.75, dx=4.75),
                   dict(dx=5.4), dict(first=4.75), dict(d=5.4)):
            with self.subTest(kw=kw):
                self.assertIsNone(attempt(**kw))
        with patch.object(stereo, "_edge_disparity", return_value=None):
            self.assertIsNone(attempt())
        # 共同错到相邻框条，LK、交点和窄条即使吻合也不能单独解除反证。
        with patch.object(stereo, "_edge_disparity", return_value=5.5):
            self.assertIsNone(attempt(d=4.25, lk=5.5, dx=5.5))


def _add(model, i, *, fourth=4.75, recheck=False, segments=None, peer=6.):
    p = np.array([.04*i, 0., 0.])
    q = _QUAD - [3.*i, 0.]
    right = q - np.array([[peer, 0.]]*3 + [[6., 0.]])
    return model.add(.2*i, p, _ROT, q, [6., 6., 6., fourth],
                     review_peer=right, review_corner=(3, 6.) if recheck else None,
                     review_segments=segments)


class CornerHistoryTest(unittest.TestCase):
    def test_two_exposures_only_resolve_their_own_rejections(self):
        for count in (0, 1, 2):
            model = GuidanceFit(_CAMERA)
            for i in range(5):
                result = _add(model, i, fourth=4.75 if i < 3 else None, recheck=i < count)
            evidence = result["fit_evidence"]
            self.assertEqual(evidence["conflict"], count < 2)
            if count == 2:
                self.assertEqual(evidence["corner_review"], dict(corner=3, stamps=[0., .2], remaining=1))
            self.assertFalse(result["precise"])
            self.assertEqual(result["hits"], 5)
            self.assertTrue(all(np.isnan(v.disp[3]) for v in model.views))
            self.assertTrue(all(v.rejected_disp[3] == 4.75 for v in model.views[:3]))
            json.dumps(result, allow_nan=False)

    def test_remaining_votes_cannot_be_cleared_by_overlapping_segments(self):
        model = GuidanceFit(_CAMERA)
        for i in range(5):
            result = _add(model, i, recheck=i < 2, segments=[6.]*4)
        evidence = result["fit_evidence"]
        self.assertEqual(evidence["reason"], "repeated_corner_conflict")
        self.assertEqual(evidence["disputed"], 3)
        self.assertIsNone(evidence["segment_offset_m"])
        for i in (5, 6):
            result = _add(model, i, fourth=None, segments=[6.]*4)
        self.assertFalse(result["fit_evidence"]["conflict"])

    def test_resolved_negative_offsets_cannot_dilute_positive_rejections(self):
        model = GuidanceFit(_CAMERA)
        for i in range(5):
            result = _add(model, i, fourth=4.75 if i < 2 else 7.25, recheck=i < 2)
        evidence = result["fit_evidence"]
        self.assertEqual(evidence["reason"], "repeated_corner_conflict")
        self.assertEqual(evidence["disputed"], 3)
        self.assertGreater(evidence["median_offset_px"], 1.)

    def test_peer_bias_and_conflicting_segments_still_veto(self):
        for kwargs, reason in ((dict(peer=6.2), "peer_disagreement"),
                               (dict(segments=[6., 6., 6., 5.5]), "repeated_corner_conflict")):
            model = GuidanceFit(_CAMERA)
            for i in range(5):
                result = _add(model, i, recheck=True, **kwargs)
            self.assertEqual(result["fit_evidence"]["reason"], reason)
            self.assertFalse(result["precise"])

    def test_new_fit_must_still_agree_with_each_narrow_measurement(self):
        model = GuidanceFit(_CAMERA)
        for i in range(5):
            result = _add(model, i, recheck=True)
        self.assertFalse(result["fit_evidence"]["conflict"])
        corners = np.asarray(result["corners_world_m"]) @ _ROT
        shifted = dict(center_world_m=corners.mean(0), corners_world_m=corners + [0., 0., .5])
        evidence = fit_evidence(model.views, shifted, _CAMERA, model.cfg)
        self.assertEqual(evidence["reason"], "repeated_corner_conflict")
        self.assertEqual(evidence["disputed"], 5)
