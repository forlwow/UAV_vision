"""带稳定编号的巡检外框。只在当前像素能独立支撑四边时纠正检测跳角。"""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

if __package__:
    from tools.window_seed import example_stage
    from tools.window_seed.run_session import example_pair, example_rig
    from .test_session import SyncWorker, command
    from .test_temporal import identify
else:
    import example_stage
    from run_session import example_pair, example_rig
    from test_session import SyncWorker, command
    from test_temporal import identify
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.session import WindowSession
from vb09.perception.window.temporal import CornerHistory


class PluginCornersTest(unittest.TestCase):
    def test_small_window_rejects_degenerate_feature_and_flow_seeds(self):
        q = np.float32([[100, 100], [112, 100], [112, 140], [100, 140]])
        img = np.zeros((220, 250, 3), np.uint8)
        cv2.rectangle(img, (100, 100), (112, 140), (230,)*3, -1)
        img[93:110, :108] = 0
        history = CornerHistory(WindowConfig())
        # 候选角恰好落在另一角，不能把零长度边送入 remap。
        _, details = history.measure(img, q, 1., locked=False, identified=True)
        self.assertEqual(details["refined_edges"], 3)
        collapsed = q.copy()
        collapsed[0] = q[1]
        with patch("vb09.perception.window.temporal._link", return_value=(collapsed, {})):
            _, details = history.measure(img, q, 1.1, locked=True, identified=True)
        self.assertEqual(details["refined_edges"], 3)
        self.assertFalse(details["temporal"])

    def test_cold_start_only_corrects_a_local_feature_of_the_identified_outline(self):
        img = np.full((420, 480, 3), 182, np.uint8)
        cv2.rectangle(img, (125, 75), (340, 350), (40,)*3, -1)
        q = np.float32([[125, 75], [340, 75], [340, 350], [125, 350]])
        for identified, delta in ((True, 7), (False, 7), (True, 19)):
            with self.subTest(identified=identified, delta=delta):
                raw = q.copy()
                raw[3] += [-delta, delta]
                history = CornerHistory(WindowConfig())
                out, details = history.measure(img, raw, 0., locked=False, identified=identified)
                self.assertFalse(details["temporal"])
                if identified and delta == 7:
                    self.assertEqual(details["corner_source"], "feature_edges")
                    np.testing.assert_allclose(out, q, atol=.6)
                else:
                    self.assertNotIn("corner_source", details)
                    np.testing.assert_allclose(out[3], raw[3], atol=1.)

    def locked(self):
        worker = SyncWorker()
        worker.post = identify
        session = WindowSession(example_rig(), WindowConfig(), worker, localize_only=True,
                                recording=True, clock=lambda: 1.)
        self.addCleanup(session.close)
        for i in range(10):
            left, right, pose = example_pair(4.5, camera_x=.03*i)
            session.push(left, right, i, .1*i, T_WC=pose)
            state = session.snapshot()
            if state["stage"] == "SELECT":
                session.action(command(state, "select", idx=1))
        self.assertEqual(state["stage"], "POSITIONED")
        return session

    def observe(self, session, fault):
        left, right, pose = example_pair(4.5, camera_x=.30, offset=.98 if fault == "moved" else .9)
        items = identify(example_stage.observe(left, dict(four_corners=True)))
        q = np.float32(items[1]["polygon"])
        if fault == "adjacent":
            q[3] = items[0]["polygon"][2]
        elif fault == "swap":
            items[0]["track_id"], items[1]["track_id"] = 1, 0
        elif fault == "large":
            q[3] += [-40, 40]
        elif fault == "inward":
            q[3] += [15, -15]
        elif fault != "moved":
            q[3] += [-19, 19]
            if fault == "two":
                q[0] += [-12, -12]
            if fault == "glare":
                left[350:405, 450:510] = 150
        items[1]["polygon"] = q.tolist()
        session.worker.post = lambda _: items
        frame = session.push(left, right, 10, 1., T_WC=pose)
        state = session.snapshot()
        self.assertFalse(frame.target.valid or state["approach_allowed"] or state["dock"])
        return state

    def test_recover_one_sill_corner_by_image_motion_and_four_current_lines(self):
        session = self.locked()
        old = session.snapshot()
        state = self.observe(session, "sill")
        self.assertEqual(state["stage"], "POSITIONED", state["reason"])
        self.assertEqual(state["geometry"]["position"]["anchor"], old["geometry"]["position"]["anchor"])
        candidate = state["candidates"][0]
        self.assertEqual(candidate["corner_source"], "flow_edges")
        self.assertEqual(candidate["refined_edges"], 4)
        self.assertGreater(candidate["corner_max_correction_px"], 20.)
        # 相机横移 3 cm，四角在当前图上均应实际移动约 5.33 像素。
        movement = np.array(candidate["quad"]) - old["candidates"][0]["quad"]
        np.testing.assert_allclose(movement[:, 0], -800.*.03/4.5, atol=.3)
        np.testing.assert_allclose(movement[:, 1], 0., atol=.3)

    def test_conflict_cannot_be_repaired_by_previous_geometry(self):
        for fault in ("large", "inward", "two", "glare", "moved", "adjacent", "swap"):
            with self.subTest(fault=fault):
                session = self.locked()
                state = self.observe(session, fault)
                self.assertEqual(state["stage"], "HOLD", state["reason"])
                self.assertFalse(state["geometry"] or state["candidates"])
                self.assertIsNone(session.locator.position.anchor)
                if fault == "moved":
                    self.assertEqual(state["reason"], "reprojection_conflict")
                if fault == "swap":
                    self.assertEqual(state["reason"], "identity_changed")


if __name__ == "__main__":
    unittest.main()
