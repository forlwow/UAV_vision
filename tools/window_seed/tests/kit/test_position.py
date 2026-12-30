"""单窗定位回归。合成投影验证几何，图像和进程回放验证同机入口。"""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

if __package__:
    from tools.window_seed import run_session
    from .test_session import SyncWorker, command
else:
    import run_session
    from test_session import SyncWorker, command
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.edges import refine_corners
from vb09.perception.window.locate import WindowLocator
from vb09.perception.window.session import WindowSession
from vb09.perception.window.wire import WindowFrame

CAMERA = [960, 540, 838.917, 449.55, 258.58, .060845]


def yaw(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def sample(x, t, *, tilt=25., depth=4.7, turn=0., key="same", scale=1.):
    """未知宽高、左右斜视、非零相机安装偏移、不共轴的原始/校正相机。"""
    offset = np.array([.10, -.07, .18])
    center = offset + [0., 0., depth]
    corners = np.array([[-.54, -.71, 0], [.54, -.71, 0], [.54, .71, 0], [-.54, .71, 0]])
    world = center + scale * corners @ yaw(tilt).T
    pose = np.eye(4)
    pose[:3, 3] = offset + [x, 0., 0.]
    pose[:3, :3] = yaw(turn) @ yaw(7.)
    xyz = (world - pose[:3, 3]) @ yaw(turn)
    _, _, f, cx, cy, B = CAMERA
    uv = xyz[:, :2] * f / xyz[:, 2:] + [cx, cy]
    candidate = dict(quad=uv.tolist(), disp=(f * B / xyz[:, 2]).tolist(), boundary="glass")
    fr = WindowFrame(t=t, camera=CAMERA.copy(), track_key=key, cands=[candidate])
    return fr, pose, world


def add(loc, x, t, **kwargs):
    fr, pose, _ = sample(x, t, **kwargs)
    loc.update(fr, pose, t)
    return fr.dbg["window"]


def locator(**kw):
    return WindowLocator(replace(WindowConfig(), **kw), CAMERA[2], yaw(7.), localize_only=True)


class PositionTest(unittest.TestCase):
    def test_oblique_two_sides_world_pose_and_units(self):
        for tilt in (-35., 0., 35.):
            with self.subTest(tilt=tilt):
                loc = locator()
                for i in range(6):
                    fr, pose, world = sample(-.1 + .04*i, i/10., tilt=tilt, turn=2-i)
                    loc.update(fr, pose, fr.t)
                    g = fr.dbg["window"]
                    self.assertFalse(fr.target.valid or g["approach_allowed"])
                    p = g["position"]
                    self.assertEqual(p["ready"], i >= 4)
                    np.testing.assert_allclose(p["projected_quad_px"], fr.cands[0]["quad"], atol=1e-6)
                    np.testing.assert_allclose(p["corners_world_m"], world, atol=1e-8)
                    self.assertAlmostEqual(p["width_m"], 1.08)
                    self.assertAlmostEqual(p["height_m"], 1.42)
                    self.assertAlmostEqual(p["range_m"], np.linalg.norm(pose[:3, 3]-world.mean(axis=0)))
                np.testing.assert_allclose(p["anchor"]["center_world_m"], world.mean(axis=0), atol=1e-8)
                np.testing.assert_allclose(p["normal_world"], -yaw(tilt)[:, 2], atol=1e-8)
                self.assertAlmostEqual(p["anchor"]["t_cap"], .4)
                self.assertAlmostEqual(p["t_cap"], .5)

    def test_small_pixel_noise_at_several_ranges(self):
        # 合成观测只验证求解器的尺度、倾角和不确定度门限，不代表外场精度。
        for depth, tilt in ((3.3, 10.), (4., -25.), (5., 35.), (6., -15.), (8., 20.), (10., 0.)):
            with self.subTest(depth=depth, tilt=tilt):
                rng = np.random.default_rng(46)
                loc = locator()
                for i in range(9):
                    fr, pose, world = sample(-.16 + .04*i, .1*i, depth=depth, tilt=tilt, turn=.25*i)
                    c = fr.cands[0]
                    c["quad"] = (np.asarray(c["quad"]) + rng.normal(0., .15, (4, 2))).tolist()
                    c["disp"] = (np.asarray(c["disp"]) + rng.normal(0., .06, 4)).tolist()
                    loc.update(fr, pose.tolist(), fr.t)
                    pos = fr.dbg["window"]["position"]
                self.assertLess(np.linalg.norm(pos["center_world_m"] - world.mean(axis=0)), .03)
                self.assertGreater(-np.dot(pos["normal_world"], yaw(tilt)[:, 2]), np.cos(np.radians(2.)))
                self.assertEqual(pos["ready"], depth < 10.)
                if depth == 10.:
                    self.assertEqual(pos["reason"], "uncertain")
                    self.assertIsNone(pos["anchor"])

    def test_first_lock_is_immutable_and_bad_pose_revokes_it(self):
        loc = locator()
        for i in range(5):
            pos = add(loc, .04*i, i/10.)["position"]
        self.assertEqual(pos["reason"], "ready")
        pos["center_world_m"][0] = 123.
        self.assertNotEqual(loc.position.anchor["center_world_m"][0], 123.)
        fr, _, _ = sample(.20, .5)
        loc.update(fr, [["invalid"]], fr.t)
        self.assertEqual(fr.stage, "no_pose")
        self.assertIsNone(loc.position.anchor)

    def test_distance_is_perpendicular_and_boundary_inclusive(self):
        self.assertEqual(add(locator(), 0., 0., tilt=30., depth=2.2, scale=.5)["stage"], "below_position_min")
        p = add(locator(), 0., 0., tilt=30., depth=3.2)["position"]
        self.assertTrue(p["below_safety_min"])
        self.assertGreater(p["range_m"], 3.)
        p = add(locator(), 0., 0., tilt=0., depth=2., scale=.5)["position"]
        self.assertTrue(p["below_safety_min"])
        self.assertAlmostEqual(p["min_distance_m"], 2.)
        p = add(locator(), 0., 0., tilt=0., depth=3.)["position"]
        self.assertAlmostEqual(p["plane_distance_m"], 3.)
        self.assertFalse(p["below_safety_min"])
        self.assertFalse(p["ready"])
        for params in (dict(position_min_m=0.), dict(position_min_m=3.1),
                       dict(safety_min_m=float("nan")), dict(min_hits=13)):
            with self.subTest(params=params), self.assertRaises(ValueError):
                locator(**params)

    def test_safety_crossing_does_not_reset_or_grant_authority(self):
        for limit in (3., 3.4):
            loc = locator(safety_min_m=limit)
            fixed = None
            for i, d in enumerate([3.6]*5 + [3.2, 3., 2.95, 2.8, 3.1, 3.6]):
                # 相机沿 Z 运动，窗面在世界系中保持静止。
                fr, pose, _ = sample(min(i, 4)*.02, i*.1, tilt=0., depth=d)
                pose[2, 3] += 3.6-d
                loc.update(fr, pose, fr.t)
                g = fr.dbg["window"]
                self.assertFalse(g["approach_allowed"])
                p = g["position"]
                self.assertEqual(p["below_safety_min"], d < limit)
                self.assertAlmostEqual(p["min_distance_m"], d)
                if i == 4:
                    fixed = p["anchor"]
                if i >= 4:
                    self.assertTrue(p["ready"])
                    self.assertEqual(p["anchor"], fixed)
            self.assertEqual(g["hits"], 11)

    def test_position_floor_and_parallax_are_independent(self):
        self.assertEqual(add(locator(position_min_m=2.8), 0., 0., tilt=0., depth=2.7)["stage"],
                         "below_position_min")
        for angle, ready in ((.75, True), (1., False)):
            loc = locator(min_parallax_deg=angle)
            for i in range(5):
                p = add(loc, .015*i, .1*i, tilt=0., depth=4.)["position"]
            self.assertGreater(p["parallax_deg"], .75)
            self.assertLess(p["parallax_deg"], 1.)
            self.assertEqual(p["ready"], ready)

    def test_pure_rotation_and_weak_far_view_are_only_candidates(self):
        loc = locator()
        for i in range(8):
            p = add(loc, 0., i/10., turn=i-4)["position"]
        self.assertEqual(p["reason"], "low_parallax")
        self.assertIsNone(p["anchor"])
        loc = locator()
        for i in range(6):
            p = add(loc, .08*i, i/10., depth=15., tilt=0.)["position"]
        self.assertGreater(p["parallax_deg"], 1.)
        self.assertEqual(p["reason"], "uncertain")
        self.assertFalse(p["ready"])

    def test_high_rate_first_lock_then_stationary_recheck(self):
        loc = locator()
        for i in range(65):
            p = add(loc, min(i, 14) * .01, i / 30.)["position"]
            if i < 12:
                self.assertFalse(p["ready"])
            if i == 14:
                self.assertTrue(p["ready"])
                fixed = p["anchor"]
            self.assertLessEqual(len(loc.position.views), loc.cfg.fit_frames)
        self.assertEqual(p["anchor"], fixed)
        self.assertEqual(p["reason"], "reconfirmed")
        self.assertLess(p["parallax_deg"], .01)
        p["anchor"]["center_world_m"][0] = 123.
        self.assertNotEqual(loc.position.anchor["center_world_m"][0], 123.)
        fr, pose, _ = sample(.14, 3.)
        pose[0, 3] += .04
        loc.update(fr, pose, fr.t)
        self.assertIn(fr.stage, ("reprojection_conflict", "anchor_changed"))
        self.assertIsNone(loc.position.anchor)
        self.assertNotIn("position", fr.dbg["window"])

    def test_reset_prevents_reuse(self):
        for trigger in ("key", "gap", "calibration", "no_pose", "stale", "ambiguous", "unselected",
                        "geometry_changed", "below_position_min", "disparity_conflict", "empty"):
            with self.subTest(trigger=trigger):
                loc = locator()
                for i in range(6):
                    g = add(loc, .04*i, i/10.)
                self.assertTrue(g["position"]["ready"])
                fr, pose, _ = sample(.2, .6)
                if trigger == "key":
                    fr.track_key = "other"
                if trigger == "gap":
                    fr.t = 2.
                if trigger == "calibration":
                    fr.camera[3] += .1
                if trigger == "no_pose":
                    pose = None
                if trigger == "stale":
                    fr.t = .5
                if trigger == "ambiguous":
                    fr.cands *= 2
                if trigger == "empty":
                    fr.cands = []
                if trigger == "unselected":
                    fr.track_key = ""
                if trigger == "geometry_changed":
                    fr.cands[0]["boundary"] = "frame_outer"
                if trigger == "below_position_min":
                    fr, pose, _ = sample(.2, .6, depth=1.8, scale=.5)
                if trigger == "disparity_conflict":
                    fr.cands[0]["disp"] = [8., 8., 15., 15.]
                loc.update(fr, pose, fr.t)
                self.assertIsNone(loc.position.anchor)
                if trigger in ("key", "gap", "calibration"):
                    self.assertEqual(fr.dbg["window"]["position"]["frames"], 1)
                else:
                    self.assertNotIn("position", fr.dbg["window"])
                    self.assertFalse(loc.position.views)
                    self.assertEqual(fr.stage, "search" if trigger == "empty" else trigger)

    def test_rejected_disparity_cannot_reenter_bundle(self):
        loc = locator()
        for i in range(6):
            fr, pose, world = sample(i*.03, i/10.)
            fr.cands[0]["disp"][1] = 80. if i % 2 else None
            loc.update(fr, pose, fr.t)
            self.assertEqual(fr.dbg["window"]["matches"], 3)
            self.assertTrue(np.isnan(loc.position.views[-1].disp[1]))
        pose_fit = fr.dbg["window"]["position"]
        self.assertTrue(pose_fit["ready"])
        np.testing.assert_allclose(pose_fit["corners_world_m"], world, atol=1e-8)

    def test_corner_refinement_has_local_support_and_fallback(self):
        left, _, _ = run_session.example_pair(4.)
        expected = np.array([[540., 150.], [780., 150.], [780., 390.], [540., 390.]], np.float32)
        q = expected + np.array([[2., 1.], [-1., -1.], [1., 2.], [2., -2.]], np.float32)
        refined, count = refine_corners(left, q)
        self.assertEqual(count, 4)
        self.assertLess(np.linalg.norm(refined - expected), np.linalg.norm(q - expected))
        weak, count = refine_corners(np.zeros_like(left), q)
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(weak, q)

    def test_standalone_session_never_hands_off_and_drops_lost_window(self):
        worker = SyncWorker()
        session = WindowSession(run_session.example_rig(), WindowConfig(), worker,
                                localize_only=True, clock=lambda: 1.)
        for i in range(12):
            left, right, pose = run_session.example_pair(4.5, camera_x=i*.03)
            session.push(left, right, i, 10.+i/10., T_WC=pose)
            state = session.snapshot()
            if state["stage"] == "SELECT":
                session.action(command(state, "select", idx=1))
            self.assertNotIn("handoff", state["actions"])
            self.assertFalse(state["dock"] or state["approach_allowed"])
            self.assertNotEqual(state["patrol"], "HANDOFF")
        self.assertEqual(state["stage"], "POSITIONED", state)
        self.assertEqual(state["limits"], dict(position_min_m=2., safety_min_m=3., min_parallax_deg=.75))
        self.assertTrue(state["geometry"]["position"]["ready"])
        worker.post = lambda items: []
        session.push(left, right, 12, 11.2, T_WC=pose)
        state = session.snapshot()
        self.assertEqual(state["stage"], "HOLD")
        self.assertFalse(state["geometry"])
        self.assertIsNone(session.locator.position.anchor)
        session.close()

    def test_recording_end_clears_active_coordinates(self):
        session = WindowSession(run_session.example_rig(), WindowConfig(), SyncWorker(),
                                localize_only=True, recording=True, clock=lambda: 1.)
        for i in range(10):
            left, right, pose = run_session.example_pair(4.5, camera_x=i*.03)
            session.push(left, right, i, 10.+i/10., T_WC=pose)
            state = session.snapshot()
            if state["stage"] == "SELECT":
                session.action(command(state, "select", idx=1))
        self.assertEqual(state["stage"], "POSITIONED")
        session.finish_recording()
        self.assertEqual(session.snapshot()["stage"], "DONE")
        self.assertIsNone(session.locator.position.anchor)
        self.assertFalse(session.snapshot()["geometry"])
        session.close()

    def test_process_demo_and_jsonl(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "result.jsonl"
            params = Path(folder) / "params.json"
            params.write_text(json.dumps(dict(position_min_m=2.2, safety_min_m=5.)), encoding="utf-8")
            args = [sys.executable, str(Path(run_session.__file__).resolve()), "--dry-run",
                    "--localize-only", "--auto-demo", "--window-params", str(params), "--results", str(log)]
            result = subprocess.run(args, timeout=40, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))
            rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(not r["approach_allowed"] and r["plan"] is None for r in rows))
            self.assertEqual([r["capture_seq"] for r in rows], list(range(1, len(rows) + 1)))
            self.assertEqual(rows[-1]["stage"], "POSITIONED")
            pos = rows[-1]["geometry"]["position"]
            timing = rows[-1]["timing"]
            self.assertGreaterEqual(timing["inference_ms"], 0.)
            self.assertGreaterEqual(timing["process_ms"], timing["inference_ms"])
            self.assertIsNone(timing["result_age_ms"])
            self.assertNotIn("preview_offset_world_m", pos)
            self.assertTrue(pos["below_safety_min"])
            self.assertEqual(rows[-1]["limits"], dict(position_min_m=2.2, safety_min_m=5., min_parallax_deg=.75))
            self.assertEqual(json.loads(result.stdout.splitlines()[-1]), pos)
            np.testing.assert_allclose(pos["center_world_m"], [.9, 0., 12.], atol=.04)
            self.assertAlmostEqual(pos["plane_distance_m"], 4.5, delta=.04)
            self.assertEqual(rows[-1]["t_cap"], pos["t_cap"])


if __name__ == "__main__":
    unittest.main()
