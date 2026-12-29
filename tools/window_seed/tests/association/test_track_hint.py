"""检索提示只发给巡检插件，不修改候选、几何或飞行状态。"""
from copy import deepcopy
import unittest

import numpy as np

from tools.window_seed.tests.association.test_pane_follow import pose
from tools.window_seed.tests.association.test_pane_identity import BOX, CAMERA, corners, pane
from tools.window_seed.track_hint import TrackHint
from vb09.perception.window.association import Association


class TrackHintTest(unittest.TestCase):
    def setUp(self):
        self.hint = TrackHint(2., 0, .0)
        self.association = Association(CAMERA)
        self.association.bind(BOX, pose(.0), corners(BOX))
        self.frame = dict(t=.2, obs=dict(z=5.), via="yolo", fit_reason="fit", track=None,
                          corner_source="stereo_lines", raw_quad=corners(BOX), box=BOX,
                          plugin_hint=dict(projected_box=BOX))
        self.other = pane([230., 70., 330., 230.], 0)

    def update(self, items, reviewed=True, verified=True):
        self.hint.update(self.frame, items, CAMERA[:2], reviewed, verified)

    def test_click_zero_then_rebind_and_project_at_current_exposure(self):
        self.assertEqual(self.hint.request(self.association, pose(.1)), {"selected_track_id": 0})
        candidates = [self.other, pane()]
        before = deepcopy(candidates)
        self.update(candidates)
        self.assertEqual(candidates, before)
        self.assertEqual(self.frame["hint_rebound"], "W1")
        self.assertIsNone(self.frame["track"])
        self.association.bind(BOX, pose(.2), corners(BOX))
        self.association.depth(5.)
        hint = self.hint.request(self.association, dict(pose(.4), p=[.25, 0., 0.]))
        self.assertEqual(hint["selected_track_id"], "W1")
        np.testing.assert_allclose(hint["projected_box"], [110., 70., 210., 230.])
        self.assertAlmostEqual(hint["tracking_confidence"], .8)
        for sensors in [pose(1.2), dict(pose(.4), world_id=1), dict(pose(.4), p=[5., 0., 0.])]:
            self.assertEqual(self.hint.request(self.association, sensors), {})

    def test_competitor_partial_and_missing_id_cannot_rebind(self):
        for items in [[self.other], [pane(key=None)], [pane(), pane(key="W2")],
                      [pane(), pane([130., 80., 220., 220.], "W3")],
                      [pane([120., 70., 220., 178.])], [dict(pane(), boundary="unknown")]]:
            with self.subTest(items=items):
                self.hint = TrackHint(2., None, .0)
                self.update(items)
                self.assertIsNone(self.hint.track)
                self.assertNotIn("hint_rebound", self.frame)

    def test_only_reviewed_unique_stereo_can_recover_a_missing_id(self):
        for changes in [dict(via="stereo"), dict(partial_review=True), dict(weak_ambiguity=True),
                        dict(disputed_index=0), dict(obs=dict(z=5., coarse_only=True)),
                        dict(obs=dict(z=5., identity_only=True)), dict(fit_reason="current_view_conflict"),
                        dict(fit_reason="collect"), dict(plugin_hint={}),
                        dict(plugin_hint=dict(projected_box=[230., 70., 330., 230.]))]:
            frame = dict(self.frame, **changes)
            hint = TrackHint(1., None, .0)
            hint.update(frame, [pane()], CAMERA[:2], True, True)
            self.assertIsNone(hint.track)
        self.update([self.other, pane()], reviewed=False)
        self.assertIsNone(self.hint.track)
        self.assertIsNone(self.hint.measured_t)
        self.update([pane()], verified=False)
        self.assertIsNone(self.hint.track)

    def test_weak_observation_does_not_refresh_roi_or_track(self):
        self.frame["track"] = "W1"
        self.update([pane()])
        self.association.bind(BOX, pose(.4), corners(BOX))
        self.frame.update(t=.4, partial_review=True)
        self.update([pane()])
        self.assertEqual(self.hint.request(self.association, pose(.6)), {"selected_track_id": "W1"})
        self.assertEqual(self.hint.request(self.association, pose(1.25)), {})

    def test_id_reused_on_neighbor_before_first_depth_or_after_partial(self):
        for initial in (True, False):
            hint = TrackHint(1., 0, .0)
            if not initial:
                hint.measured_t = .1
            request = hint.request(self.association, pose(.2))
            self.assertEqual(request, {"selected_track_id": 0})
            frame = dict(self.frame, via="ambiguous", plugin_hint=request)
            hint.update(frame, [self.other], CAMERA[:2], False, False)
            self.assertEqual(hint.request(self.association, pose(.4)), {})
