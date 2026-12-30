"""用已知运动检查曝光配对、坐标方向、健康状态与只读诊断。"""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

if __package__:
    from tools.window_seed import run_session
    from .test_position import add, locator, yaw
    from .test_session import SyncWorker, command
else:
    import run_session
    from test_position import add, locator, yaw
    from test_session import SyncWorker, command
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.multiview import RelativePreview
from vb09.perception.window.pose import ExposurePoses, checked_pose
from vb09.perception.window.session import WindowSession


def body(t, x=0., angle=0., z=0.):
    pose = np.eye(4)
    pose[:3, :3] = yaw(angle)
    pose[:3, 3] = [x, 0., z]
    return dict(t=t, T_WB=pose.tolist(), valid=True, world_id="local", reset_id=1,
                height_valid=True, px4_m=[x+6., 2., z-1.], px4_reset_id=4, px4_valid=True)


def stream(samples, **cfg):
    return ExposurePoses(samples, np.eye(4), WindowConfig(**cfg))


class PoseTest(unittest.TestCase):
    def test_offset_rotation_and_shortest_arc(self):
        mount = np.eye(4)
        mount[:3, :3] = yaw(7.)
        mount[0, 3] = .1
        poses = ExposurePoses([body(0, 0., 179.), body(.02, .02, -179.)], mount, WindowConfig())
        mount[0, 3] = 10.
        pose, status = poses.at(.01, t_right=.009, t_process=.025)
        np.testing.assert_allclose(pose[:3, 3], [-.09, 0., 0.], atol=1.e-9)
        np.testing.assert_allclose(pose[:3, :3], yaw(187.), atol=1.e-9)
        for k, v in dict(odom_delta_m=0., stereo_skew_ms=-1., nearest_pose_ms=10.,
                         bracket_ms=20., queue_ms=15., speed_mps=1.).items():
            self.assertAlmostEqual(status[k], v)

    def test_bad_calibration_and_units(self):
        for arr in (np.eye(3), np.diag([1., -1., 1., 1.]), np.diag([2., 1., 1., 1.]),
                    np.diag([1., 1., 1., 0.]), np.full((4, 4), np.inf)):
            with self.assertRaises(ValueError):
                checked_pose(arr)
        mount = np.eye(4)
        mount[1, 3] = 100.
        with self.assertRaisesRegex(ValueError, "bad_camera_offset"):
            ExposurePoses([body(0.)], mount, WindowConfig())

    def test_missing_or_repeated_time(self):
        for t in (None, -1., float("nan"), float("inf"), False, "0", 0):
            with self.assertRaises(ValueError):
                stream([body(0.), body(t)])
        with self.assertRaisesRegex(ValueError, "missing_world_id"):
            stream([dict(body(0.), world_id="")])

    def test_clock_and_bracketing(self):
        for left, right, processed, error in [
                (.01, .01, None, "pose_unbracketed"), (.05, .05, None, "pose_unbracketed"),
                (.02, .031, None, "stereo_unsynced"), (.03, .029, .033, "clock_mismatch"),
                (.02, .02, 1.1, "queued_too_long")]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                stream([body(.02), body(.04)]).at(left, t_right=right, t_process=processed)
        for right, processed, error in [(.01, .04, "non_monotonic_right"), (.02, .03, "clock_mismatch")]:
            poses = stream([body(.01), body(.02)])
            poses.at(.01, t_right=.01, t_process=.04)
            with self.assertRaisesRegex(ValueError, error):
                poses.at(.02, t_right=right, t_process=processed)

    def test_never_skip_between_camera_frames_or_between_eyes(self):
        for change, reason in [(dict(valid=False), "pose_invalid"), (dict(world_id="other"), "world_changed"),
                               (dict(reset_id=2), "pose_reset"), (dict(px4_reset_id=5), "pose_reset"),
                               (dict(px4_valid=False), "px4_invalid"), (dict(px4_m=[1, 2]), "px4_invalid"),
                               (dict(px4_m=[6., 2., 0.]), "odometry_disagreement")]:
            for left in (.02, .009):
                poses = stream([body(0.), dict(body(.01), **change), body(.02)])
                poses.at(0., t_right=0.)
                with self.subTest(change=change, t=left), self.assertRaisesRegex(ValueError, reason):
                    poses.at(left, t_right=.011 if left < .01 else left)

    def test_discontinuous_motion(self):
        for row, t, reason in [(body(.08), .08, "pose_gap"), (body(.04), .02, "pose_unsynced"),
                               (body(.02, .11), .02, "pose_jump"), (body(.02, 0., 4.), .02, "pose_jump")]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                stream([body(0.), row]).at(t, t_right=t)

    def test_missing_height_or_px4_is_not_healthy(self):
        samples = [body(i/100.) for i in range(4)]
        samples[1]["height_valid"] = False
        poses = stream(samples)
        poses.at(0., t_right=0.)
        self.assertFalse(poses.at(.02, t_right=.02)[1]["height_valid"])
        self.assertTrue(poses.at(.03, t_right=.03)[1]["height_valid"])
        row = {k: v for k, v in samples[0].items() if not k.startswith(("height", "px4"))}
        _, info = stream([row]).at(0., t_right=0.)
        for key in ("height_valid", "odom_delta_m", "queue_ms"):
            self.assertIsNone(info[key])

    def test_raw_relative_nonzero_rectification(self):
        loc = locator()
        for i in range(8):
            g = add(loc, -.1 + .04*i, i/10., tilt=-26., turn=3.-i)
        p = g["position"]
        r = p["relative"]
        np.testing.assert_allclose(g["center_rect_m"], r["predicted_center_rect_m"], atol=1.e-6)
        np.testing.assert_allclose(g["normal_rect"], r["predicted_normal_rect"], atol=1.e-6)
        for field in ("tangent_m", "plane_delta_m", "normal_delta_deg"):
            self.assertAlmostEqual(r[field], 0., delta=1.e-5)
        self.assertGreater(min(p["left_margin_px"], p["right_margin_px"]), 0.)

    def test_preview_rate_limit_and_reset(self):
        preview = RelativePreview(WindowConfig(min_hits=3))
        info = dict(height_valid=True, odom_delta_m=0., result_age_ms=10.)
        p = dict(ready=True, below_safety_min=False, anchor=dict(t_cap=0.),
                 relative=dict(center_delta_world_m=[.6, .8, 0.]))
        for i in range(15):
            p["t_cap"] = i/10.
            unchanged = deepcopy(p)
            offset = preview.update(p, info)
            self.assertEqual(unchanged, p)
            if i < 2:
                self.assertIsNone(offset)
            else:
                np.testing.assert_allclose(offset, np.array([.003, .004, 0.])*min(i-1, 10))
        for change in (dict(height_valid=False), dict(odom_delta_m=None), dict(result_age_ms=201.)):
            self.assertIsNone(preview.update(p, dict(info, **change)))
            self.assertFalse(preview.corrections)
        for change in (dict(below_safety_min=True), dict(ready=False)):
            self.assertIsNone(preview.update(dict(p, **change), info))
            self.assertFalse(preview.corrections)

    def test_end_to_end_stale_and_calibration_change(self):
        wall = [0.]
        samples = [body(i/100., .003*i, z=7.5) for i in range(151)]
        session = WindowSession(run_session.example_rig(), WindowConfig(), SyncWorker(), localize_only=True,
                                poses=stream(samples), clock=lambda: wall[0])
        self.addCleanup(session.close)
        for i in range(14):
            left, right, _ = run_session.example_pair(4.5, camera_x=.03*i)
            t = wall[0] = i/10.
            fr = session.push(left, right, i, t, exposure=dict(t_right=t, t_process=t+.02))
            state = session.snapshot()
            if state["stage"] == "SELECT":
                session.action(command(state, "select", idx=1))
            self.assertFalse(fr.target.valid or state["approach_allowed"])
        self.assertEqual(state["stage"], "POSITIONED")
        p = state["geometry"]["position"]
        self.assertIn("preview_offset_world_m", p)
        fr.camera[-1] = 100.
        fr.cands[0]["quad"][0][0] = -100.
        fr.dbg["window"]["position"]["anchor"]["center_world_m"][0] = 123.
        self.assertEqual(session.camera[-1], .06)
        self.assertEqual(session.snapshot(), state)
        wall[0] += .21
        stale = session.snapshot()
        self.assertNotIn("preview_offset_world_m", stale["geometry"]["position"])
        self.assertGreater(stale["timing"]["result_age_ms"], 200.)
        self.assertEqual(stale["geometry"]["position"]["anchor"], p["anchor"])
        session.push(left, right, 14, 1.4, exposure=dict(t_right=1.4, calib_id="other"))
        state = session.snapshot()
        self.assertEqual((state["stage"], state["reason"]), ("FAULT", "calibration_changed"))
        self.assertFalse(state["geometry"] or state["actions"])

    def test_manifest_and_replay(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "input.json"
            frame = dict(t_cap=.01, t_right=.011, t_process=.025, left="left.png", right="right.png")
            data = dict(pose_samples=[body(0.), body(.02)], frames=[frame],
                        camera=dict(size=[960, 540], fx=800., fy=800., cx=480., cy=270.,
                                    baseline=.06, T_BC=np.eye(4).tolist()))
            left, right, _ = run_session.example_pair(4.5)
            for key, image in (("left", left), ("right", right)):
                self.assertTrue(cv2.imwrite(str(root / frame[key]), image))
            path.write_text(json.dumps(data))
            cfg = WindowConfig()
            rig, frames = run_session._manifest(path, cfg)
            wall = [0.]
            session = WindowSession(rig, cfg, SyncWorker(), poses=rig.poses, recording=True,
                                    clock=lambda: wall[0], localize_only=True)
            self.addCleanup(session.close)
            state, = run_session._replay(session, path, frames, wall)
            self.assertEqual(state["stage"], "SELECT")
            self.assertAlmostEqual(state["timing"]["queue_ms"], 15.)
            with self.assertRaises(ValueError):
                run_session._manifest(path)
            frame["T_WC"] = np.eye(4).tolist()
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                run_session._manifest(path, cfg)
            del data["pose_samples"]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                run_session._manifest(path, cfg)


if __name__ == "__main__":
    unittest.main()
