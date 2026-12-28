"""固定世界窗位的投影更新只用于纯定位复核。"""
import unittest

import numpy as np

from vb09.perception.window.multiview import RelativePreview

if __package__:
    from .test_position import locator, sample
else:
    from test_position import locator, sample


def measure(loc, i, shift=0., *, second=False, verified=True, edges=4, missing=False,
            t=None, axis=1, step=.04, bad_depth=False):
    fr, pose, _ = sample(step*i, i/10. if t is None else t, tilt=0.)
    c = fr.cands[0]
    c.update(verified_track=verified, refined_edges=edges)
    c["quad"][0][axis] += shift
    if second:
        c["quad"][1][axis] += shift
    if missing:
        c["disp"][0] = None
    if bad_depth:
        c["disp"] = [d + 1.05 for d in c["disp"]]
    loc.update(fr, pose, fr.t)
    assert not fr.target.valid
    return fr.dbg["window"]


def primed(previous=2.6, **options):
    loc = locator()
    for i in range(6):
        measure(loc, i)
    measure(loc, 6, previous, **options)
    return loc


class ProjectionReanchorTest(unittest.TestCase):
    def test_one_slow_corner_reanchors_projection_without_moving_first_lock(self):
        loc = primed()
        original = loc.position.anchor
        g = measure(loc, 7, 3.03)
        check = g["anchor_check"]
        self.assertTrue(check["projection_reanchored"])
        self.assertAlmostEqual(check["corner_errors_px"][0], 3.03, places=5)
        self.assertLess(max(check["new_projection_errors_px"]), 3.)
        self.assertEqual(g["position"]["reason"], "reconfirmed")
        self.assertEqual(g["position"]["anchor"], original)
        self.assertFalse(g["approach_allowed"])
        self.assertEqual(g["hits"], 8)
        self.assertEqual([v.stamp for v in loc.position.views], [i/10. for i in range(8)])
        # 调用方改写输出也不能改变内部参考。
        g["position"]["corners_world_m"][0][0] += 1.
        next_g = measure(loc, 8, 3.2)
        self.assertEqual(next_g["position"]["anchor"], original)
        self.assertEqual(next_g["anchor_check"]["projection_t_cap"], .7)
        self.assertFalse(next_g["anchor_check"]["projection_reanchored"])

    def test_no_reset_on_unconfirmed_jump_missing_or_competing_corner(self):
        for fault, before, after in (
                ("jump", dict(previous=1.6), {}),
                ("not_identified", {}, dict(verified=False)),
                ("previous_not_identified", dict(verified=False), {}),
                ("weak_edge", {}, dict(edges=3)),
                ("missing_crossed_disparity", {}, dict(missing=True)),
                ("second_corner", dict(second=True), dict(second=True)),
                ("long_gap", {}, dict(t=.94)),
                ("wrong_depth", {}, dict(bad_depth=True))):
            with self.subTest(fault=fault):
                loc = primed(**before)
                g = measure(loc, 7, 3.03, **after)
                self.assertIn(g["stage"], ("anchor_changed", "reprojection_conflict", "geometry_changed"))
                self.assertNotIn("position", g)
                self.assertIsNone(loc.position.anchor)
                self.assertIsNone(loc.position._projection)
                self.assertIsNone(loc.position._previous_error)

    def test_duplicate_exposure_does_not_enter_the_fit_twice(self):
        loc = primed()
        pos = loc.position
        n = len(pos.views)
        for t in (.6, .59, np.nan, 2.):
            with self.assertRaisesRegex(ValueError, "stale"):
                pos.add(None, {}, None, None, t, {})
        self.assertEqual(len(pos.views), n)
        self.assertTrue(measure(loc, 7, 3.03)["anchor_check"]["projection_reanchored"])

    def test_missing_first_corner_disparity_cannot_back_another_projection_update(self):
        loc = primed()
        self.assertTrue(measure(loc, 7, 3.03)["anchor_check"]["projection_reanchored"])
        partial = measure(loc, 8, 3.2, missing=True)
        self.assertTrue(partial["position"]["projection_limited"])
        self.assertFalse(partial["anchor_check"]["projection_reanchored"])
        self.assertIsNone(loc.position._previous_error)
        self.assertFalse(partial["approach_allowed"])

    def test_sustained_signed_disparity_conflict_invalidates_normal_not_track(self):
        for tilt, alarm in ((-7., True), (7., True), (1., False)):
            loc = locator()
            for i in range(8):
                fr, pose, _ = sample(.04*i, i/10., tilt=tilt)
                c = fr.cands[0]
                c["disp"] = [c["disp"][k] for k in (1, 0, 3, 2)]
                loc.update(fr, pose, fr.t)
                p = fr.dbg["window"]["position"]
                if i + 1 < loc.cfg.min_hits:
                    self.assertFalse(p["normal_check"]["conflict"])
            self.assertEqual(p["normal_check"]["opposed_frames"], 8)
            self.assertEqual(p["normal_conflict"], alarm)
            self.assertTrue(p["ready"])
            # 单个正常帧不能清除首次定位时的方向冲突。
            fr, pose, _ = sample(.32, .8, tilt=tilt)
            loc.update(fr, pose, fr.t)
            latest = fr.dbg["window"]["position"]
            self.assertFalse(latest["normal_check"]["conflict"])
            self.assertEqual(latest["normal_conflict"], alarm)
            loc.position.reset()
            self.assertFalse(loc.position._normal_conflict)

    def test_no_correction_preview_for_weak_or_contradictory_geometry(self):
        loc = primed()
        for reason in ("projection_limited", "normal_conflict"):
            preview = RelativePreview(loc.cfg)
            health = dict(height_valid=True, odom_delta_m=0., result_age_ms=1.)
            p = dict(ready=True, below_safety_min=False, anchor=dict(t_cap=0.),
                     relative=dict(center_delta_world_m=[.01, 0., 0.]))
            for i in range(loc.cfg.min_hits):
                offset = preview.update(dict(p, t_cap=.1*i), health)
            self.assertIsNotNone(offset)
            self.assertIsNone(preview.update(dict(p, t_cap=.1*(i+1), **{reason: True}), health))
            self.assertEqual(len(preview.corrections), 0)

    def test_slow_drift_is_bounded_by_the_original_anchor(self):
        for step, axis, expected in ((.075, 0, "projection"), (.15, 1, "pose")):
            with self.subTest(expected=expected):
                loc = locator()
                refreshed = 0
                for i in range(75):
                    g = measure(loc, i, step*max(0, i-4), step=.018, axis=axis)
                    refreshed += int(g.get("anchor_check", {}).get("projection_reanchored", False))
                    if not g["hits"]:
                        break
                self.assertGreaterEqual(refreshed, 1)
                self.assertEqual(g["stage"], "anchor_changed")
                self.assertEqual(g["anchor_check"]["failed"], expected)
                self.assertNotIn("position", g)


if __name__ == "__main__":
    unittest.main()
