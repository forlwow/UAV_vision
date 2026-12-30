"""同机工作流回归。同步替身只代替外部模型，使用真实图像跟踪、立体匹配和姿态变换。"""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

if __package__:
    from tools.window_seed import example_stage, run_session
    from tools.window_seed.stage import make_stage_reply
else:
    import example_stage
    import run_session
    from stage import make_stage_reply
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.locate import WindowLocator
from vb09.perception.window.plan import WindowPlan
from vb09.perception.window.session import WindowSession
from vb09.perception.window.wire import frame_from_msg, frame_to_msg


class SyncWorker:
    ready = True
    result = None
    calls = 0
    post = None

    def start(self, task_id, attempt_id):
        self.active = (task_id, attempt_id)

    def submit(self, meta, left):
        assert self.active == (meta["task_id"], meta["attempt_id"])
        self.calls += 1
        self.last_meta = deepcopy(meta)
        items = example_stage.observe(left, meta)
        self.result = make_stage_reply(meta, self.post(items) if self.post else items)
        return True

    def poll(self):
        reply, self.result = self.result, None
        return reply

    def cancel(self):
        self.active = self.result = None

    close = cancel


def command(state, action, **kwargs):
    token = {k: state[k] for k in ("task_id", "attempt_id", "stage", "seq")}
    return dict(token, action=action, **kwargs)


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.now, self.seq, self.point = 0., 0, ("B", 2)
        self.worker = SyncWorker()
        self.cfg = WindowConfig()
        self.session = WindowSession(run_session.example_rig(), self.cfg, self.worker,
                                     clock=lambda: self.now, review_s=.5)

    def feed(self, z=12., *, pose=True, status=None):
        self.seq += 1
        self.now += .1
        L, R, T = run_session.example_pair(z)
        fr = self.session.push(L, R, self.seq, 100. + self.now, checkpoint=self.point,
                               T_WC=T if pose else None, status=status)
        self.assertFalse(fr.target.valid)
        self.assertFalse(self.session.snapshot()["approach_allowed"])
        return fr

    def choose(self, z=12.):
        self.feed(z)
        self.feed(z)
        choice = command(self.session.snapshot(), "select", idx=1)
        self.assertEqual(self.session.action(choice)["stage"], "VERIFY")
        with self.assertRaises(ValueError):
            self.session.action(choice)
        return choice

    def test_same_window_and_moving_camera(self):
        self.choose()
        self.worker.post = lambda items: items[::-1]
        stages = []
        for _ in range(7):
            self.feed()
        self.assertEqual(self.session.stage, "LOCAL")
        self.assertIsNone(self.worker.active)
        for z in np.linspace(11.9, 4., 80):
            self.feed(z)
            state = self.session.snapshot()
            self.assertEqual(state["patrol"], "HANDOFF", state)
            self.assertEqual(state["geometry"]["track_key"], state["track_key"])
            if not stages or state["stage"] != stages[-1]:
                stages.append(state["stage"])
        self.assertEqual(stages, ["LOCAL", "REFINE", "OBSERVE"])
        self.assertEqual(self.worker.calls, 2)
        g = state["geometry"]
        np.testing.assert_allclose(g["filtered_center_world_m"], [.9, 0., 12.], atol=.04)
        np.testing.assert_allclose(g["filtered_normal_world"], [0., 0., -1.], atol=.02)
        self.assertAlmostEqual(g["filtered_plane_distance_m"], 4., delta=.03)
        self.assertAlmostEqual(state["handoff"]["plane_distance_m"], 12., delta=.05)
        self.assertLess(state["handoff"]["t_cap"], g["t_cap"])
        # 距面 4 m，但相机仍偏在窗心右/左侧，不能判到点。
        self.assertAlmostEqual(state["dock"]["lateral_error_m"], .9, delta=.03)
        self.assertFalse(state["dock"]["arrived"])
        np.testing.assert_allclose(state["dock"]["point_world_m"], [.9, 0., 8.], atol=.05)
        self.feed(4., pose=False)
        stopped = self.session.snapshot()
        self.assertEqual(stopped["patrol"], "STOP")
        self.assertFalse(stopped["dock"])
        self.assertEqual(stopped["actions"], ["cancel"])
        self.assertFalse(stopped["geometry"])

    def use_plan(self, **kw):
        self.session = WindowSession(run_session.example_rig(), self.cfg, self.worker,
                                     plan=WindowPlan(**kw), clock=lambda: self.now)

    def shared_corners(self, **options):
        self.session = WindowSession(run_session.example_rig(), self.cfg, self.worker,
                                     clock=lambda: self.now, continuous_corners=True, **options)
        self.worker.post = lambda items: [dict(v, track_id=i) for i, v in enumerate(items)]
        self.choose()

    def test_shared_corners_keep_plugin_after_handoff(self):
        self.shared_corners()
        self.worker.post = lambda a: [dict(a[1], track_id=1, score=.91), dict(a[0], track_id=0)]
        with patch.object(self.session.tracker, "update", side_effect=AssertionError):
            for _ in range(5):
                self.feed()
            self.assertEqual(self.session.snapshot()["patrol"], "HANDOFF")
            self.assertIsNotNone(self.worker.active)
            fr = self.feed(11.7)
        self.assertEqual(self.worker.calls, 7)
        self.assertEqual(self.worker.last_meta["selected_track_id"], 1)
        self.assertEqual(self.worker.last_meta["seq"], self.seq)
        self.assertEqual(self.worker.last_meta["t_cap"], fr.t)
        self.assertEqual(fr.cands[0]["score"], .91)
        self.assertAlmostEqual(self.session.geometry["plane_distance_m"], 11.7, delta=.1)
        self.worker.post = lambda _: []
        self.assertFalse(self.feed().cands)
        s = self.session.snapshot()
        self.assertEqual((s["patrol"], s["reason"]), ("STOP", "ambiguous_or_missing"))
        self.assertFalse(s["geometry"] or s["dock"] or self.worker.active)

    def test_shared_corners_reject_swaps_and_bad_input(self):
        for change, reason in [
                (lambda a: [dict(a[1], track_id=0)], "identity_changed"),
                (lambda a: [dict(a[1], track_id=1, boundary="glass")], "identity_changed"),
                (lambda a: [dict(a[1], track_id=1, polygon=a[1]["polygon"][::-1])], "bad_quad"),
                (lambda a: [dict(a[1], track_id=1), a[1]], "ambiguous_or_missing"),
                (lambda a: [dict(a[1], track_id=1, polygon=a[1]["polygon"][:3])], "四点 polygon")]:
            with self.subTest(reason=reason):
                self.shared_corners()
                self.worker.post = change
                self.assertFalse(self.feed().cands)
                self.assertIn(reason, self.session.reason)
                self.assertEqual(self.session.snapshot()["patrol"], "STOP")

    def test_shared_corners_wrong_frame_or_timeout(self):
        self.shared_corners()
        original = self.worker.poll
        def stale():
            reply = original()
            reply["meta"]["seq"] -= 1
            return reply
        with patch.object(self.worker, "poll", stale):
            self.assertFalse(self.feed().cands)
        self.assertEqual(self.session.reason, "wrong_request")
        self.shared_corners()
        with patch.object(self.worker, "poll", return_value=None), \
                patch("vb09.perception.window.session.time.monotonic", side_effect=[1., 3.]):
            self.assertFalse(self.feed().cands)
        self.assertEqual(self.session.reason, "corner_timeout")

    def test_shared_corners_cancel_during_inference(self):
        self.shared_corners()
        waiting = threading.Event()
        left, right, pose = run_session.example_pair(12.)
        frames = []
        def send():
            frames.append(self.session.push(left, right, 3, 100.3, checkpoint=self.point, T_WC=pose))
        with patch.object(self.worker, "poll", side_effect=lambda: waiting.set()):
            thread = threading.Thread(target=send)
            thread.start()
            self.assertTrue(waiting.wait(1.))
            self.session.action(command(self.session.snapshot(), "cancel"))
            thread.join(1.)
        self.assertEqual(self.session.stage, "DONE")
        self.assertEqual(len(frames), 1)
        self.assertFalse(frames[0].cands or self.session.geometry or self.worker.active)

    def test_shared_corners_bridge_manual_confirm(self):
        self.shared_corners(bridge=True, plan=WindowPlan(window_handoff="手动"))
        loc, status = WindowLocator(self.cfg, 800., np.eye(3)), None
        for _ in range(6):
            fr = frame_from_msg(frame_to_msg(self.feed(status=status)))
            loc.update(fr, np.eye(4), fr.t)
            status = dict(t=fr.t, pose="ok", **loc.extra(fr, None))
        state = self.session.snapshot()
        self.session.action(command(state, "handoff", ready_key=state["handoff"]["ready_key"]))
        fr = self.feed(status=status)
        self.assertFalse(self.session.committed)
        loc.update(fr, np.eye(4), fr.t)
        self.feed(status=dict(t=fr.t, pose="ok", **loc.extra(fr, None)))
        self.assertEqual(self.session.snapshot()["patrol"], "HANDOFF")
        self.assertIsNotNone(self.worker.active)
        self.assertEqual(self.session.geometry["t_cap"], fr.t)

    def test_configurable_auto_uses_plane_and_time(self):
        # 6 m 的垂距在区间内，窗心欧氏距离约 6.067 m，已越过上限。
        self.use_plan(window_handoff_min=5., window_handoff_max=6.04, window_handoff_frames=7,
                      window_stable_s=.8, dock_dist=2.)
        self.choose(6.)
        for _ in range(9):
            self.feed(6.)
        before = self.session.snapshot()
        self.assertEqual(before["handoff"]["hits"], 8)
        self.assertAlmostEqual(before["handoff"]["stable_s"], .7)
        self.assertGreater(before["geometry"]["range_m"], 6.04)
        self.assertEqual(before["patrol"], "WAIT")
        self.feed(6.)
        self.assertEqual(self.session.snapshot()["patrol"], "HANDOFF")

    def test_custom_frames_and_floor(self):
        self.use_plan(window_handoff_frames=8)
        self.choose()
        for _ in range(8):
            self.feed()
        self.assertFalse(self.session.committed)
        self.feed()
        self.assertTrue(self.session.committed)
        self.use_plan(window_handoff_frames=2)
        self.assertEqual(self.session.snapshot()["handoff"]["required_hits"], self.cfg.min_hits)

    def test_manual_rearms_and_requires_new_capture(self):
        self.use_plan(window_handoff="手动", window_handoff_max=12.15)
        self.choose()
        for _ in range(7):
            self.feed()
        ready = self.session.snapshot()
        old = command(ready, "handoff", ready_key=ready["handoff"]["ready_key"])
        self.assertIn("handoff", ready["actions"])
        self.assertEqual(ready["patrol"], "WAIT")
        self.feed(12.3)
        self.assertEqual(self.session.snapshot()["handoff"]["hits"], 0)
        self.assertNotIn("handoff", self.session.snapshot()["actions"])
        for _ in range(6):
            self.feed()
        with self.assertRaises(ValueError):
            self.session.action(old)
        s = self.session.snapshot()
        confirm = command(s, "handoff", ready_key=s["handoff"]["ready_key"])
        self.feed()
        self.assertEqual(self.session.action(confirm)["patrol"], "WAIT")
        with self.assertRaises(ValueError):
            self.session.action(confirm)
        self.feed()
        self.assertEqual(self.session.snapshot()["patrol"], "HANDOFF")

    def test_lost_or_expired_confirmation(self):
        self.use_plan(window_handoff="手动")
        self.choose()
        for _ in range(7):
            self.feed()
        s = self.session.snapshot()
        confirm = command(s, "handoff", ready_key=s["handoff"]["ready_key"])
        self.now += 1.1
        with self.assertRaises(ValueError):
            self.session.action(confirm)
        self.assertFalse(self.session.committed)
        self.assertFalse(self.session.snapshot()["handoff"]["ready_key"])

    def test_bridge_requires_capture_after_click(self):
        self.use_plan(window_handoff="手动")
        self.session.bridge = True
        self.choose()
        loc, status = WindowLocator(self.cfg, 800., np.eye(3)), None
        def capture():
            fr = self.feed(status=status)
            loc.update(fr, np.eye(4), fr.t)
            return dict(t=fr.t, pose="ok", **loc.extra(fr, None))
        for _ in range(8):
            status = capture()
        s = self.session.snapshot()
        self.session.action(command(s, "handoff", ready_key=s["handoff"]["ready_key"]))
        status = capture()
        self.assertEqual(self.session.snapshot()["patrol"], "WAIT")
        status = capture()
        self.assertEqual(self.session.snapshot()["patrol"], "HANDOFF")

    def test_one_meter_goal_and_below_limit(self):
        self.use_plan(dock_dist=1., window_handoff_min=3., window_handoff_max=5.)
        clock = [0.]
        source = run_session._demo(self.session, clock)
        for _ in range(100):
            state = next(source)
            if state["stage"] == "SELECT":
                self.session.action(command(state, "select", idx=1))
            if state["dock"].get("arrived"):
                break
        self.assertTrue(state["dock"]["arrived"], state)
        self.assertGreaterEqual(state["geometry"]["plane_distance_m"], 1.)
        self.assertFalse(state["approach_allowed"])
        seq = state["seq"] + 1
        left, right, pose = run_session.example_pair(.99, camera_x=.9, half=.25)
        self.session.push(left, right, seq, 100. + seq * .1, T_WC=pose, checkpoint=("P1", 0))
        self.assertEqual(self.session.reason, "below_one_meter")
        self.assertEqual(self.session.snapshot()["dock"], {})

    def test_plan_validation(self):
        for kwargs in (dict(dock_dist=.99), dict(dock_dist=11.), dict(window_handoff_max=10.),
                       dict(window_stable_s=float("nan")), dict(window_stable_s=-1.),
                       dict(window_handoff_frames=2.1), dict(window_handoff_frames=True),
                       dict(window_handoff="随时"), dict(window_handoff_max=float("inf"))):
            with self.assertRaises(ValueError):
                WindowPlan(**kwargs)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            path.write_text('{"dock_dist": 1.5}', encoding="utf-8")
            with self.assertRaises(ValueError):
                WindowPlan.load(path)

    def test_timeout_skip_and_retry_do_not_reuse_frame(self):
        self.feed()
        self.feed()
        old = self.session.snapshot()
        self.assertEqual((old["seq"], old["search_seq"]), (1, 1))
        self.now += .51
        self.session.tick()
        self.assertEqual(self.session.snapshot()["patrol"], "RESUME")
        self.feed()
        self.assertEqual(self.worker.calls, 1)
        self.point = ("B", 3)
        self.feed()
        self.feed()
        new = self.session.snapshot()
        self.assertEqual(new["stage"], "SELECT")
        for k, v in (("attempt_id", old["attempt_id"]), ("task_id", "old"), ("seq", 1),
                     ("idx", False), ("stage", "PATROL")):
            op = command(new, "select", idx=1)
            op[k] = v
            with self.assertRaises(ValueError):
                self.session.action(op)
        self.assertEqual(self.session.action(command(new, "skip"))["patrol"], "RESUME")

    def test_stale_request_paused_checkpoints(self):
        self.feed()
        self.worker.result["meta"]["seq"] += 1
        self.feed()
        self.assertEqual(self.session.reason, "wrong_request")
        s = self.session.action(command(self.session.snapshot(), "retry"))
        self.feed()
        self.feed()
        pause = self.session.action(command(self.session.snapshot(), "pause"))
        self.assertEqual(pause["patrol"], "STOP")
        self.assertGreater(self.session.action(command(pause, "resume"))["attempt_id"], s["attempt_id"])
        self.feed()
        self.feed()
        self.session.action(command(self.session.snapshot(), "pause"))
        self.point = ("C", 0)
        self.feed()
        self.assertEqual(self.session.stage, "FAULT")
        self.assertNotIn("resume", self.session.snapshot()["actions"])

    def test_no_packet_no_resume(self):
        self.feed()
        self.feed()
        self.now += 2.
        s = self.session.snapshot()
        self.assertEqual(s["reason"], "frame_timeout")
        with self.assertRaises(ValueError):
            self.session.action(command(s, "skip"))
        self.assertEqual(self.session.snapshot()["patrol"], "STOP")
        self.feed()
        self.assertIn("retry", self.session.snapshot()["actions"])

    def test_cold_start_only_submits_a_fresh_image(self):
        self.worker.ready = False
        for _ in range(15):
            self.feed()
        self.assertEqual(self.worker.calls, 0)
        self.worker.ready = True
        self.feed()
        self.feed()
        self.assertEqual(self.session.stage, "SELECT")
        self.assertEqual(self.session.snapshot()["search_seq"], 16)

    def test_empty_and_duplicate_candidates(self):
        self.worker.post = lambda items: []
        self.feed()
        self.feed()
        self.assertEqual(self.session.snapshot()["search_seq"], 1)
        self.assertEqual(self.session.stage, "PATROL")
        self.worker.post = None
        self.feed()
        self.feed()
        self.session.action(command(self.session.snapshot(), "select", idx=0))
        self.worker.post = lambda items: [items[0], items[0]]
        self.feed()
        self.feed()
        self.assertEqual(self.session.reason, "ambiguous_or_missing")

    def test_close_or_repeated_frame_cannot_take_over(self):
        self.choose(6.)
        self.feed(6.)
        self.feed(6.)
        self.assertEqual(self.session.reason, "handoff_too_close")
        self.seq -= 1
        self.feed(6.)
        self.assertEqual(self.session.stage, "FAULT")

    def test_bridge_feedback(self):
        self.session.bridge = True
        self.choose()
        loc = WindowLocator(self.cfg, 800., np.eye(3))
        status = None
        for _ in range(9):
            fr = frame_from_msg(frame_to_msg(self.feed(status=status)))
            loc.update(fr, np.eye(4), fr.t)
            status = dict(t=fr.t, pose="ok", **loc.extra(fr, None))
        self.assertEqual(self.session.stage, "LOCAL")
        self.feed(status=status)
        hits = self.session.geometry["hits"]
        self.feed(status=status)
        self.assertEqual(self.session.geometry["hits"], hits)
        old = deepcopy(status)
        old["window"]["track_key"] = "another-task"
        for _ in range(12):
            self.feed(status=old)
        self.assertEqual(self.session.reason, "geometry_timeout")
        self.assertFalse(self.session.snapshot()["geometry"])

    def test_invalid_feedback(self):
        self.session.bridge = True
        self.choose()
        self.feed()
        fr = self.feed()
        obs = dict(stage="verify", consistent=True, hits=1, band_hits=5,
                   track_key=fr.track_key, range_m=12., filtered_range_m=float("nan"))
        self.feed(status=dict(t=fr.t, pose="ok", window=obs))
        self.assertEqual(self.session.reason, "bad_geometry")
        json.dumps(self.session.snapshot(), allow_nan=False)

    def test_no_plugin_or_sensor_on_initial_page(self):
        self.assertEqual(self.worker.calls, 0)
        self.assertEqual(self.session.snapshot()["actions"], ["cancel"])
        self.session.close()
        self.feed()
        self.assertEqual(self.session.stage, "DONE")
        self.assertIsNone(self.worker.active)

    def test_interrupted_or_changed_calibration(self):
        self.choose()
        self.feed()
        self.feed()
        self.session.interrupt("abort")
        self.assertEqual(self.session.stage, "FAULT")
        self.assertFalse(self.session.snapshot()["actions"])
        self.assertFalse(self.session.snapshot()["geometry"])
        self.assertIsNone(self.worker.active)

    def test_manifest_ends_in_read_only_state(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.json"
            left, right, pose = run_session.example_pair(12.)
            for name, img in (("left", left), ("right", right)):
                self.assertTrue(cv2.imwrite(str(path.parent / (name + ".png")), img))
            camera = dict(size=[960, 540], fx=800., fy=800., cx=480., cy=270., baseline=.06)
            frames = [dict(seq=i, t_cap=10. + i * .1, T_WC=pose.tolist(), left="left.png",
                           right="right.png") for i in range(10)]
            path.write_text(json.dumps(dict(camera=camera, frames=frames)), encoding="utf-8")
            rig, rows = run_session._manifest(path)
            clock = [0.]
            session = WindowSession(rig, self.cfg, self.worker, recording=True, clock=lambda: clock[0])
            source = run_session._replay(session, path, rows, clock)
            state = next(source)
            self.assertEqual(state["stage"], "SELECT")
            session.action(command(state, "select", idx=1))
            for state in source:
                self.assertIn(state["stage"], ("VERIFY", "LOCAL"), state)
            self.assertEqual(state["stage"], "LOCAL")
            session.finish_recording()
            last = session.snapshot()
            self.assertEqual((last["stage"], last["patrol"], last["actions"]), ("DONE", "STOP", []))
            self.assertEqual(last["geometry"], state["geometry"])
            with self.assertRaises(ValueError):
                session.action(command(state, "pause"))
            session.close()
            camera["fy"] = 777.
            path.write_text(json.dumps(dict(camera=camera, frames=frames)), encoding="utf-8")
            with self.assertRaises(ValueError):
                run_session._manifest(path)


if __name__ == "__main__":
    unittest.main()
