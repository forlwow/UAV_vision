"""单窗长期记忆的离线边界。只用合成位姿和已提交的精锁，不启动相机或飞控。"""
import json
import unittest

import numpy as np

from vb09.perception.window.landmark import WindowLandmark
from vb09.perception.window.settings import WindowSettings


def pose(t, **changes):
    return dict(dict(t=t, dt=.2, p=[0., 0., 0.], v=[0., 0., 0.], yaw=0., pose_ok=True,
                     R=np.diag([1., -1., 1.]), world_id="test", reset_id=0), **changes)


def frame(seq, t, x=0., **changes):
    corners = np.array([[-.4, .7, 4.], [.4, .7, 4.], [.4, -.7, 4.], [-.4, -.7, 4.]])
    corners[:, 0] += x
    obs = dict(pose(t), center=[x, 0., 4.], normal=[0., 0., -1.], z=4., seen=True,
               precise=True, hits=6, sigma_d=.02, sigma_a=.4, parallax=1.)
    return dict(dict(seq=seq, t=t, via="yolo", fit_reason="fit", obs=obs,
                     raw_quad=[[10., 10.], [90., 10.], [90., 150.], [10., 150.]],
                     corners_world_m=corners), **changes)


def plane(t, x=0.):
    return t, np.array([x, 0., 4.]), np.array([0., 0., -1.])


class LandmarkTest(unittest.TestCase):
    def mature(self, docked=True):
        lm = WindowLandmark(WindowSettings())
        for i in range(1, 6):
            t = i / 5.
            self.assertTrue(lm.tick(pose(t)))
            self.assertTrue(lm.accept(frame(i, t), plane(t), docked=docked))
        self.assertTrue(lm.trusted())
        return lm

    def test_approach_then_dock_uses_immutable_controller_reference(self):
        lm = self.mature(docked=False)
        self.assertIsNone(lm.fixed)
        self.assertEqual(lm.source_seq, 5)
        lm.tick(pose(1.2))
        ref = plane(1.1, .01)
        current = plane(1.2, .02)
        f = frame(6, 1.15, .05)
        self.assertTrue(lm.accept(f, current, docked=True, dock_reference=ref))
        self.assertAlmostEqual(lm.age, .05)
        self.assertAlmostEqual(lm.sigma_d, .03)
        ref[1][0] = current[1][0] = f["corners_world_m"][0, 0] = 10.
        self.assertEqual(lm.fixed[1][0], .01)
        self.assertEqual(lm.reference[1][0], .02)
        self.assertAlmostEqual(lm.corners_world[0, 0], -.35)
        self.assertFalse(lm.corners_world.flags.writeable)
        lm.tick(pose(1.4))
        self.assertTrue(lm.accept(frame(7, 1.4, .04), plane(1.4, .04), docked=True, dock_reference=plane(1.4)))
        self.assertEqual(lm.fixed[0], 1.1)
        self.assertEqual(lm.reference[0], 1.4)

    def test_independent_exposures_only_and_density_cap(self):
        lm = WindowLandmark(WindowSettings())
        json.dumps(lm.status(), allow_nan=False)
        for i in range(20):
            t = 1. + .001 * i
            lm.tick(pose(t))
            self.assertTrue(lm.accept(frame(i, t), plane(t)))
            self.assertFalse(lm.accept(frame(i, t), plane(t)))
            self.assertFalse(lm.accept(frame(i+1, t), plane(t)))
        self.assertFalse(lm.trusted())
        for i in range(20, 41):
            t = 1.2 + (i-20) / 5.
            lm.tick(pose(t))
            self.assertTrue(lm.accept(frame(i, t), plane(t)))
        self.assertEqual(lm.accepted, 41)
        self.assertEqual(lm.identity_confidence, 1.)
        self.assertTrue(lm.trusted())
        self.assertFalse(lm.accept(frame(41, t-.5), plane(t)))
        self.assertFalse(lm.accept(frame(42, t+.1), plane(t)))

    def test_ambiguity_deducted_once_never_refreshes_or_updates_geometry(self):
        lm = self.mature()
        lm.tick(pose(1.2))
        before = lm.identity_confidence
        geometry = lm.geometry_confidence
        self.assertTrue(lm.weaken(6, 1.2))
        after = lm.identity_confidence
        self.assertLess(after, before)
        self.assertFalse(lm.weaken(6, 1.2))
        self.assertFalse(lm.weaken(7, 1.2))
        self.assertFalse(lm.weaken(5, 1.))
        self.assertFalse(lm.accept(frame(6, 1.2), plane(1.2)))
        self.assertEqual(after, lm.identity_confidence)
        self.assertEqual(geometry, lm.geometry_confidence)
        self.assertTrue(lm.trusted())
        for seq in range(7, 14):
            t = seq / 5.
            lm.tick(pose(t))
            self.assertTrue(lm.weaken(seq, t))
        self.assertFalse(lm.trusted())
        self.assertEqual(lm.reference[0], 1.)
        self.assertEqual(lm.source_seq, 5)
        self.assertEqual(lm.accepted, 5)

    def test_expiry_uses_capture_time_and_respects_stage_limit(self):
        for docked in (True, False):
            lm = self.mature(docked)
            score = lm.geometry_confidence
            for i in range(6, 21):
                lm.tick(pose(i / 5.))
            self.assertLess(lm.geometry_confidence, score)
            self.assertFalse(lm.trusted())
            self.assertEqual(lm.trusted(max_age_s=3.), docked)
            self.assertEqual(lm.corners_world is not None, docked)
            lm.tick(pose(4.2))
            self.assertFalse(lm.trusted(max_age_s=100.))
            self.assertIsNone(lm.corners_world)
            self.assertTrue(lm.accept(frame(21, 4.2), plane(4.2), docked=docked))
            self.assertFalse(lm.trusted())
            self.assertEqual(lm.accepted, 6)

    def test_low_parallax_cannot_seed_or_refresh_old_corners(self):
        lm = WindowLandmark(WindowSettings())
        lm.tick(pose(1.))
        f = frame(5, 1.)
        f["obs"].update(precise=False, parallax=.1)
        self.assertFalse(lm.accept(f, plane(1.)))
        lm = self.mature()
        for seq in range(6, 22):
            t = seq / 5.
            lm.tick(pose(t))
            f = frame(seq, t)
            f["obs"].update(precise=False, parallax=.1)
            self.assertTrue(lm.accept(f, plane(t), docked=True))
        self.assertIsNone(lm.corners_world)
        self.assertEqual(lm.source_seq, 21)
        self.assertTrue(lm.trusted())

    def test_reject_unconfirmed_sources_incomplete_and_conflicting_frames(self):
        lm = self.mature()
        lm.tick(pose(1.2))
        before = lm.status()
        for params in [dict(via=v) for v in ("flow", "stereo", "ambiguous", "lost", "tentative")] + [
                dict(weak_ambiguity=True), dict(stereo_only=True), dict(fit_reason="collect"),
                dict(obs=None), dict(raw_quad=None), dict(corners_world_m=np.zeros((4, 3))),
                dict(corners_world_m=np.full((4, 3), np.nan)), dict(corners_world_m=[[0.]]),
                dict(corners_world_m=frame(6, 1.2)["corners_world_m"] * [2., 1., 1.])]:
            with self.subTest(keys=list(params)):
                self.assertFalse(lm.accept(frame(6, 1.2, **params), plane(1.2)))
        for params in (dict(t=1.1), dict(reset_id=2), dict(pose_ok=False), dict(center=None),
                       dict(normal=[0., 0., 0.]), dict(hits=1), dict(z=2.), dict(sigma_d=.081),
                       dict(sigma_a=1.51), dict(seen=False)):
            f = frame(6, 1.2)
            f["obs"].update(params)
            self.assertFalse(lm.accept(f, plane(1.2)))
        self.assertFalse(lm.accept(frame(6, 1.2, x=.8), plane(1.2, .8)))
        self.assertFalse(lm.accept(frame(6, 1.2), plane(1.)))
        self.assertFalse(lm.accept({}, plane(1.2)))
        self.assertEqual(lm.status(), before)
        json.dumps(lm.status(), allow_nan=False)

    def test_drift_for_retrieval_needs_measured_size_and_stays_within_original_pane(self):
        lm = self.mature()
        for i, x in enumerate((.10, .20, .30), start=6):
            t = i/5.
            lm.tick(pose(t))
            if x > .15:
                self.assertFalse(lm.accept(frame(i, t, x, anchor_updated=False), plane(t, x), docked=True))
            self.assertTrue(lm.accept(frame(i, t, x), plane(t, x), docked=True))
        self.assertTrue(lm.trusted())
        self.assertAlmostEqual(lm.status()["fixed_offset_m"], .30)
        lm.tick(pose(1.8))
        # 原格短边 80 cm。即使距上一帧很近也不能累计漂到 32 cm 外。
        self.assertFalse(lm.accept(frame(9, 1.8, .33), plane(1.8, .33), docked=True))
        self.assertFalse(lm.accept(frame(9, 1.8, .34), plane(1.8, .31), docked=True))
        self.assertEqual(lm.source_seq, 8)

    def test_narrow_pane_limit_still_applies_without_updated_corners(self):
        lm = WindowLandmark(WindowSettings())
        for i in range(1, 6):
            t = i / 5.
            f = frame(i, t)
            f["corners_world_m"][:, 0] *= .25
            lm.tick(pose(t))
            self.assertTrue(lm.accept(f, plane(t), docked=True))
        lm.tick(pose(1.2))
        # 20 cm 的窄格只许跟随 8 cm，不能因缺少新四角退回统一的 15 cm。
        self.assertFalse(lm.accept(frame(6, 1.2, .09, anchor_updated=False),
                                   plane(1.2, .09), docked=True))
        self.assertEqual(lm.source_seq, 5)

    def test_malformed_image_corners_cannot_renew_even_with_valid_world_fit(self):
        lm = self.mature()
        lm.tick(pose(1.2))
        before = lm.status()
        q = np.array(frame(6, 1.2)["raw_quad"])
        for bad in ([], q[:3], np.full((4, 2), np.nan), np.full((4, 2), np.inf), q[::-1],
                    q[[0, 2, 1, 3]], q[[0, 0, 2, 3]], np.roll(q, 1, axis=0)):
            self.assertFalse(lm.accept(frame(6, 1.2, raw_quad=bad), plane(1.2)))
            self.assertEqual(lm.status(), before)
        self.assertTrue(lm.accept(frame(6, 1.2, raw_quad=q), plane(1.2)))

    def test_reset_or_discontinuous_pose_requires_reselection(self):
        for params in (dict(t=.9), dict(t=1.6), dict(pose_t=.9), dict(reset_id=1), dict(world_id="new"),
                       dict(quality=.64), dict(reset=True), dict(pose_ok=False), dict(yaw=46.),
                       dict(v=[6., 0., 0.]), dict(p=[.11, 0., 0.]), dict(p=None)):
            with self.subTest(params=params):
                lm = self.mature()
                row = pose(1.2)
                row.update(params)
                self.assertFalse(lm.tick(row))
                self.assertFalse(lm.trusted())
                self.assertIsNone(lm.reference)
                self.assertIsNone(lm.fixed)
                self.assertIsNone(lm.corners_world)
                self.assertFalse(lm.tick(pose(1.4)))
                self.assertFalse(lm.accept(frame(7, 1.4), plane(1.4)))
                json.dumps(lm.status(), allow_nan=False)

    def test_pitch_and_roll_jumps_invalidate_even_with_unchanged_yaw(self):
        for r in (np.diag([1., 1., -1.]), np.diag([-1., 1., 1.]), np.eye(3), np.full((3, 3), np.nan)):
            lm = self.mature()
            self.assertFalse(lm.tick(pose(1.2, R=r)))
            self.assertFalse(lm.trusted())
            self.assertIsNone(lm.fixed)
            self.assertIsNone(lm.corners_world)

    def test_identical_exposure_twice_and_small_roll_are_valid(self):
        lm = self.mature()
        c, s = np.cos(.02), np.sin(.02)
        rot = np.array([[c, s, 0.], [s, -c, 0.], [0., 0., 1.]])
        self.assertTrue(lm.tick(pose(1.2, R=rot)))
        self.assertTrue(lm.tick(pose(1.2, R=rot)))
        self.assertTrue(lm.trusted())
        rot[:, :2] *= -1.
        self.assertFalse(lm.tick(pose(1.4, R=rot)))

    def test_smooth_motion_and_yaw_wrap(self):
        lm = WindowLandmark(WindowSettings())
        self.assertTrue(lm.tick(pose(0., yaw=179., v=[.8, 0., 0.])))
        self.assertTrue(lm.tick(pose(.2, yaw=-179., p=[.16, 0., 0.], v=[.8, 0., 0.], quality=.7)))
        self.assertEqual(lm.pose_confidence, .7)
        self.assertFalse(lm.trusted())


if __name__ == "__main__":
    unittest.main()
