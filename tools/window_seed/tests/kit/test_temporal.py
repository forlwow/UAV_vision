"""纯定位的帧间复核。直接喂双目像素，禁止用历史坐标替代当帧四角和立体匹配。"""
import unittest

import numpy as np

if __package__:
    from tools.window_seed.run_session import example_pair, example_rig
    from .test_session import SyncWorker, command
    from .test_position import locator, sample, add
else:
    from run_session import example_pair, example_rig
    from test_session import SyncWorker, command
    from test_position import locator, sample, add
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.session import WindowSession
from vb09.perception.window.temporal import CornerHistory, predicted_box_source


def identify(items):
    return [dict(item, track_id=i) for i, item in enumerate(items)]


class TemporalTest(unittest.TestCase):
    def feed(self, session, i, *, x=None, stamp=None, fault=""):
        left, right, pose = example_pair(4.5, camera_x=.03*i if x is None else x)
        if fault == "no_right":
            right.fill(0)
        if fault == "no_left":
            left.fill(0)
        if fault == "pose":
            pose[0, 3] += .09
        if fault == "no_pose":
            pose = None
        fr = session.push(left, right, i, 10. + .1*i if stamp is None else stamp, T_WC=pose)
        self.assertFalse(fr.target.valid)
        self.assertFalse(session.poll_recording())
        s = session.snapshot()
        self.assertFalse(s["dock"] or s["approach_allowed"] or s["patrol"] == "HANDOFF")
        return s

    def locked(self, ids=True):
        worker = SyncWorker()
        if ids:
            worker.post = identify
        session = WindowSession(example_rig(), WindowConfig(), worker,
                                localize_only=True, recording=True, clock=lambda: 1.)
        self.addCleanup(session.close)
        for i in range(10):
            s = self.feed(session, i)
            if s["stage"] == "SELECT":
                session.action(command(s, "select", idx=1))
        self.assertEqual(s["stage"], "POSITIONED", s["reason"])
        return session

    def assert_revoked(self, session, s):
        self.assertIn(s["stage"], ("HOLD", "FAULT"), s["reason"])
        self.assertFalse(s["geometry"] or session.locator.position.views)
        self.assertIsNone(session.history.previous)
        self.assertIsNone(session.locator.position.anchor)

    def test_independent_images_tolerate_small_jitter_without_moving_anchor(self):
        session = self.locked()
        anchor = session.snapshot()["geometry"]["position"]["anchor"]
        def jitter(items):
            items = identify(items)
            q = np.asarray(items[1]["polygon"])
            items[1]["polygon"] = (q + [[3, -3], [4, -2], [1, 0], [1, -1]]).tolist()
            return items
        session.worker.post = jitter
        s = self.feed(session, 10)
        self.assertEqual(s["stage"], "POSITIONED", s["reason"])
        self.assertTrue(s["candidates"][0]["temporal"])
        self.assertEqual(s["geometry"]["position"]["anchor"], anchor)
        self.assertLess(max(s["anchor_check"]["corner_errors_px"]), 3.)
        self.assertLess(s["anchor_check"]["max_disp_error_px"], 1.)

    def test_no_ghost_position_after_bad_input(self):
        for fault in ("switch", "ambiguous", "boundary", "missing", "corner_shift", "pose", "no_pose",
                      "no_left", "no_right", "stale", "gap"):
            with self.subTest(fault=fault):
                session = self.locked()
                def alter(items):
                    items = identify(items)
                    if not items:
                        return items
                    if fault == "switch":
                        items[1]["track_id"] = "new"
                    elif fault == "ambiguous":
                        items.append(dict(items[1], track_id="overlap"))
                    elif fault == "boundary":
                        items[1]["boundary"] = "glass"
                    elif fault == "missing":
                        items.pop()
                    elif fault == "corner_shift":
                        items[1]["polygon"] = (np.asarray(items[1]["polygon"]) + [12, 0]).tolist()
                    return items
                session.worker.post = alter
                stamp = {"stale": 10.9, "gap": 12.}.get(fault)
                state = self.feed(session, 10, fault=fault, stamp=stamp)
                self.assertFalse(state["geometry"] or state["candidates"])
                if fault in ("missing", "no_left"):
                    self.assertEqual(state["stage"], "REACQUIRING")
                    self.assertIsNone(session.locator.position.anchor)
                    self.assertFalse(session.locator.position.views)
                elif fault == "no_right":
                    self.assertEqual(state["stage"], "UNVERIFIED")
                    self.assertIsNotNone(session.locator.position.anchor)
                else:
                    self.assert_revoked(session, state)

    def test_camera_motion_requires_matching_id_to_predict_region(self):
        for ids in (True, False):
            session = self.locked(ids)
            # 移动超过窗宽的 1/3，上一张图的轴对齐框与当前图重合度不足 0.5。
            s = self.feed(session, 10, x=.77)
            if ids:
                self.assertEqual(s["stage"], "POSITIONED", s["reason"])
            else:
                self.assert_revoked(session, s)
                self.assertEqual(s["reason"], "ambiguous_or_missing")

    def test_projection_uses_rectification_and_real_pose(self):
        loc = locator()
        for i in range(5):
            fit = add(loc, i*.04, .1*i, turn=i)["position"]
        fr, pose, _ = sample(.25, .5, turn=-5.)
        item = dict(track_id=0, polygon=[[0., 0.]]*4)
        pred = predicted_box_source(item, fit, fr.camera, loc.R1, pose)
        np.testing.assert_allclose(pred["polygon"], fr.cands[0]["quad"], atol=1e-6)
        self.assertEqual(item["polygon"][0], [0., 0.])

    def test_clear_frame_keeps_line_intersections(self):
        history = CornerHistory(WindowConfig())
        img, _, _ = example_pair(4.)
        q = np.float32([[540, 150], [780, 150], [780, 390], [540, 390]])
        initial, _ = history.measure(img, q, 0., locked=False)
        current, diag = history.measure(img, q + np.float32([1, -1]), .1, locked=True)
        self.assertEqual(diag["refined_edges"], 4)
        self.assertFalse(diag["temporal"])
        np.testing.assert_allclose(initial, current, atol=.1)

    def test_occluded_corner_or_time_gap_disables_flow(self):
        history = CornerHistory(WindowConfig())
        img, _, _ = example_pair(4.)
        q = np.float32([[540, 150], [780, 150], [780, 390], [540, 390]])
        # 仅保留四角，去掉长边支持，确保实际走到光流复核。
        img[:, 570:750] = 32
        img[180:360, :] = 32
        history.measure(img, q, 0., locked=False)
        self.assertTrue(history.measure(img, q, .1, locked=True)[1]["temporal"])
        for case in ("occluded", "gap", "reset"):
            history.reset()
            history.measure(img, q, 0., locked=False)
            frame = img.copy()
            if case == "occluded":
                frame[120:180, 510:570] = 32
            if case == "reset":
                history.reset()
            _, diag = history.measure(frame, q, 2. if case == "gap" else .1, locked=True)
            self.assertFalse(diag["temporal"])

    def test_failed_anchor_exposes_errors_only(self):
        loc = locator()
        for i in range(5):
            add(loc, i*.04, .1*i)
        fr, pose, _ = sample(.2, .5)
        pose[0, 3] += .017
        loc.update(fr, pose, fr.t)
        g = fr.dbg["window"]
        self.assertEqual(g["stage"], "anchor_changed")
        self.assertEqual(g["anchor_check"]["failed"], "projection")
        self.assertGreater(max(g["anchor_check"]["corner_errors_px"]), 3.)
        self.assertNotIn("position", g)
        self.assertIsNone(loc.position.anchor)


if __name__ == "__main__":
    unittest.main()
