"""巡检组进程接入、同一次检测与人工点选后关联。仅使用本地假插件和合成图。"""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from .inspection_worker import InspectionWorker, OperatorInterrupt, _raw_boxes
else:
    from inspection_worker import InspectionWorker, OperatorInterrupt, _raw_boxes
from vb09.perception.window.association import Association
from vb09.perception.window.settings import WindowSettings


class InspectionTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'inspection.py'
        self.left = np.zeros((100, 120, 3), np.uint8)
        self.meta = dict(v=1, task_id="A", attempt_id=1, seq=1, t_cap=0.,
                         view="left_rect", size=[120, 100], calib_id="test", four_corners=True)

    def worker(self, code, **kwargs):
        self.path.write_text(code, encoding="utf8")
        return InspectionWorker(self.path, WindowSettings(conf=.123, imgsz=416), **kwargs)

    def test_once_per_frame_and_reuse(self):
        original = os.environ.get("GLASS_CONF")
        with self.worker("""
import os
assert os.getenv("GLASS_CONF") == "0.123" and os.getenv("GLASS_IMGSZ") == "416"
calls=0
def start(context):
    global key
    key=(context["task_id"], context["attempt_id"])
def detect_boxes(left):
    global calls
    calls+=1
    return [[10,10,40,90],[60,10,100,90]], [.31, calls*.1]
def observe(left, meta):
    assert key == (meta["task_id"],meta["attempt_id"])
    detect_boxes(left)
    return [dict(polygon=[[11,12],[39,11],[39,89],[12,89]], score=.31,
            boundary="frame_outer", track_id="W2", approach_allowed=True)]
""") as worker:
            for n in (1, 2):
                worker.reset('A', n)
                meta = dict(self.meta, attempt_id=n)
                data = worker.detect(self.left, meta)
                self.assertEqual(data["boxes"][1], [60, 10, 100, 90])
                self.assertEqual(data["scores"], [.31, .1*n])
                self.assertNotIn("approach_allowed", data["items"][0])
                self.assertEqual(data["items"][0]["track_id"], "W2")
                self.assertEqual(len(data["items"]), 1)
                with self.assertRaises(RuntimeError):
                    worker.detect(self.left, meta)
                with self.assertRaises(RuntimeError):
                    worker.detect(self.left, dict(meta, task_id="B", seq=2, t_cap=.1))
                with self.assertRaises(ValueError):
                    worker.reset("A", n)
        self.assertEqual(original, os.environ.get("GLASS_CONF"))

    def test_interrupt_hung_plugin_and_explicit_restart(self):
        with self.worker("""
def observe(left, meta):
    if meta["attempt_id"] == 1:
        import time
        time.sleep(60.)
    return []
""") as worker:
            worker.reset("A", 1)
            # 推理尚未完成就撤销，不能等待插件超时。新尝试须重建进程。
            worker.interrupt = iter((False, False, True)).__next__
            with self.assertRaises(OperatorInterrupt):
                worker.detect(self.left, self.meta)
            self.assertFalse(worker.ready)
            self.assertIsNone(worker.poll())
            worker.interrupt = None
            worker.reset("A", 2)
            response = worker.detect(self.left, dict(self.meta, attempt_id=2))
            self.assertEqual(response["boxes"], [])

    def test_observe_only(self):
        with self.worker("""
def observe(left, meta):
    return [dict(polygon=[[11,12],[39,11],[39,89],[12,89]], score=.91, boundary="frame_outer")]
""") as worker:
            result = worker.detect(self.left, self.meta)
            self.assertEqual(result["boxes"], [[11., 11., 39., 89.]])
            self.assertEqual(result["scores"], [.91])

    def test_fail_closed(self):
        for code, error in [
                ("def observe(left, meta): raise ValueError('bad_frame')", "provider_error"),
                ("def observe(left, meta): return [dict(bbox=[1,2,40,50])]", "invalid_reply"),
                ("def observe(left, meta): import time; time.sleep(.5)", "timeout"),
                ("def detect_boxes(left): return [], []\n"
                 "def observe(left, meta): detect_boxes(left);detect_boxes(left);return []",
                 "重复调用")]:
            with self.subTest(error=error), self.worker(code, timeout_s=.15) as worker:
                with self.assertRaisesRegex(RuntimeError, error):
                    worker.detect(self.left, self.meta)
                with self.assertRaises(RuntimeError):
                    worker.detect(self.left, self.meta)

    def test_bad_boxes(self):
        box = [1., 2., 34., 56.]
        for bad in [([box], []), ([], [.1]), ([box], [np.nan]), ([box], [1.1]),
                    ([[-1, 0, 3, 5]], [.3]), ([[1, 2, 1, 3]], [.9]),
                    ([[1, 2, 3, 101]], [.4]), ([box]*513, [.5]*513)]:
            with self.assertRaises(ValueError):
                _raw_boxes(bad, self.meta["size"])


class AssociationTest(unittest.TestCase):
    def setUp(self):
        self.obj = Association((320, 300, 200., 160., 150., .06))
        self.p = dict(p=[0., 0., 0.], R=np.diag([1., -1., 1.]), pose_ok=True)
        self.box = [100., 50., 200., 250.]
        self.obj.bind(self.box, self.p, [[100, 50], [200, 50], [200, 250], [100, 250]])
        self.left = np.random.default_rng(12).integers(0, 256, (300, 320, 3), dtype=np.uint8)

    def match(self, *boxes, items=None, pose=None):
        result = dict(boxes=list(boxes), scores=[.9]*len(boxes), items=items or [])
        return self.obj.match(self.left, result, pose or self.p)

    def test_project_motion_and_avoid_reselect(self):
        self.obj.depth(4.)
        moved = dict(self.p, p=[1., 0., 0.])
        shifted = [50., 50., 150., 250.]
        match = self.match(self.box, shifted, items=[
            dict(boundary="frame_outer", track_id="Q",
                 polygon=[[50, 50], [150, 50], [150, 250], [50, 250]])], pose=moved)
        self.assertEqual(match["box"], shifted)
        self.assertEqual(match["track"], "Q")
        self.assertIsNotNone(match["raw_quad"])
        self.assertIsNone(self.match(shifted, pose=dict(moved, reset_id=2))["box"])
        self.assertIsNone(self.match(shifted, pose=moved)["box"])

    def test_ambiguous_not_flow(self):
        self.assertEqual(self.match(self.box)["via"], "yolo")
        result = self.match([78, 50, 178, 250], [122, 50, 222, 250])
        self.assertEqual(result["via"], "ambiguous")
        self.assertIsNone(result["box"])

    def test_flow_expires_without_fabricating_corners(self):
        self.match(self.box)
        for _ in range(3):
            result = self.match()
            self.assertEqual(result["via"], "flow")
            self.assertIsNone(result["raw_quad"])
        self.assertEqual(self.match()["via"], "lost")
        self.assertEqual(self.match(self.box)["via"], "tentative")
        contour = dict(boundary="frame_outer", polygon=self.obj.quad.tolist())
        self.assertEqual(self.match(self.box, items=[contour])["via"], "yolo")

    def test_multiple_contours_or_glass(self):
        contour = dict(boundary="frame_outer", track_id="A",
                       polygon=[[100, 50], [200, 50], [200, 250], [100, 250]])
        self.assertIsNone(self.match(self.box, items=[contour, dict(contour, track_id="B")])["raw_quad"])
        self.assertIsNone(self.match(self.box, items=[dict(contour, boundary="glass")])["raw_quad"])


if __name__ == "__main__":
    unittest.main()
