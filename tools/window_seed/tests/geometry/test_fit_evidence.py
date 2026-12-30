"""多视点更新和双目分歧的纯离线回归。"""
import json
import unittest

import numpy as np

from tools.window_seed.tests.geometry.test_landmark import frame, plane, pose
from vb09.perception.window.guidance_fit import GuidanceFit
from vb09.perception.window.landmark import WindowLandmark
from vb09.perception.window.settings import WindowSettings


_CAM = (960, 540, 800., 480., 270., .06)
_ROT = np.diag([1., -1., 1.])


def _feed(model, i, *, fourth=6., x=None, peer=None, segments=None):
    p = np.array([.04*i if x is None else x, 0., 0.])
    q = np.array([[370., 110.], [590., 110.], [590., 430.], [370., 430.]]) - [100.*p[0], 0.]
    right = None if peer is None else q - np.column_stack((peer, np.zeros(4)))
    return model.add(i*.2, p, _ROT, q, [6., 6., 6., fourth], review_peer=right, review_segments=segments)


class FitEvidenceTest(unittest.TestCase):
    def test_missing_is_not_repeated_disagreement(self):
        for values in ([None]*12, [5., 5.] + [None]*10, [5., 7.]*6):
            model = GuidanceFit(_CAM)
            for i, d in enumerate(values):
                result = _feed(model, i, fourth=d)
            self.assertTrue(result["precise"])
            self.assertFalse(result["fit_evidence"]["conflict"])
            self.assertTrue(np.isnan(model.views[-1].disp[3]))
            json.dumps(result, allow_nan=False)

    def test_repeated_disputed_corner_and_recovery(self):
        model = GuidanceFit(_CAM)
        for i in range(10):
            result = _feed(model, i, fourth=5. if i < 4 else None)
        self.assertEqual(result["fit_evidence"]["reason"], "repeated_corner_conflict")
        self.assertEqual(result["fit_evidence"]["disputed"], 4)
        self.assertFalse(result["precise"])
        self.assertTrue(result["coarse_only"])
        self.assertNotIn("corners_world_m", result)
        self.assertNotIn("recheck_eligible", result)
        self.assertAlmostEqual(result["center"][2], 8.)
        self.assertFalse(_feed(model, 10)["precise"])
        self.assertTrue(_feed(model, 11)["precise"])

    def test_segment_recheck_requires_fresh_disputed_corner_and_entire_support(self):
        for values, accepted in [([6.01]*4, True), ([6., 6., 6., None], False),
                                 ([6., 6., 6., 5.5], False), ([6.2]*4, False),
                                 ([5.8, 6.2, 6.2, 5.8], False)]:
            model = GuidanceFit(_CAM)
            for i in range(10):
                result = _feed(model, i, fourth=5., segments=values)
            self.assertEqual(result["precise"], accepted)
            self.assertEqual(result["fit_evidence"]["conflict"], not accepted)
            self.assertTrue(np.isnan(model.views[-1].disp[3]))
        model = GuidanceFit(_CAM)
        for i in range(10):
            result = _feed(model, i, fourth=5., segments=[6.]*4 if i < 7 else None)
        self.assertTrue(result["fit_evidence"]["conflict"])

    def test_common_shift_requires_both_sides_and_multiple_exposures(self):
        for peer, expected in [([6.3]*4, True), ([5.7]*4, True), ([6.3, 5.7, 5.7, 6.3], False),
                               ([6.3, 6., 6., 6.3], False), ([6.02]*4, False)]:
            model = GuidanceFit(_CAM)
            for i in range(10):
                result = _feed(model, i, peer=peer)
            self.assertEqual(result["fit_evidence"]["conflict"], expected)
            self.assertEqual(result["precise"], not expected)
            if expected:
                self.assertEqual(result["fit_evidence"]["reason"], "peer_disagreement")
        for i in range(10, 12):
            self.assertTrue(_feed(model, i, peer=[6.3]*4)["precise"])

    def test_stronger_peer_disagreement_cannot_disappear_outside_fit_gate(self):
        for delta in (.7, .81, .95, 1.45, -1.45):
            model = GuidanceFit(_CAM)
            for i in range(10):
                result = _feed(model, i, peer=[6.+delta]*4)
            self.assertEqual(result["fit_evidence"]["reason"], "peer_disagreement")
            self.assertFalse(result["precise"])
            if abs(delta) > .8:
                self.assertIsNone(model.views[-1].peer_dx)
                self.assertIsNone(model.views[-1].peer_y)

    def test_viewpoint_uses_world_ray_and_active_history(self):
        model = GuidanceFit(_CAM)
        for i in range(8):
            result = _feed(model, i)
        self.assertTrue(result["fit_evidence"]["new_view"])
        revisit = _feed(model, 8, x=.04)
        self.assertTrue(revisit["precise"])
        self.assertFalse(revisit["fit_evidence"]["new_view"])
        self.assertEqual(revisit["fit_evidence"]["stamps"], [i*.2 for i in range(9)])

    def test_overlapping_windows_only_credit_new_exposures(self):
        lm = WindowLandmark(WindowSettings())
        for i in range(1, 6):
            t = (i+10) / 5.
            self.assertTrue(lm.tick(pose(t)))
            f = frame(i, t)
            times = [(j+5+i)/5. for j in range(6)]
            f["obs"]["fit_evidence"] = dict(stamps=times, new_view=False, conflict=False)
            self.assertTrue(lm.accept(f, plane(t)))
        self.assertAlmostEqual(lm.identity_confidence, (1.+4./6.)/5.)
        self.assertFalse(lm.trusted())
        t = 3.2
        lm.tick(pose(t))
        f = frame(6, t)
        current = [j/5. for j in range(11, 17)]
        for stamps in ([], current[:-1], current + [t], current[:-1] + [float("nan")]):
            f["obs"]["fit_evidence"] = dict(stamps=stamps, new_view=True, conflict=False)
            self.assertFalse(lm.accept(f, plane(t)))
        f["obs"]["fit_evidence"] = dict(stamps=current, new_view=True, conflict=True)
        self.assertFalse(lm.accept(f, plane(t)))
        self.assertEqual(lm.source_seq, 5)
        f["obs"]["fit_evidence"]["conflict"] = False
        self.assertTrue(lm.accept(f, plane(t)))
        self.assertTrue(lm.trusted())
