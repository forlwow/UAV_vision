"""仅在本机运行的同机插件回归。每项子进程都使用 spawn。"""
from pathlib import Path
import tempfile
from time import monotonic, sleep
import unittest

import numpy as np

if __package__:
    from tools.window_seed import example_stage
    from tools.window_seed.stage import StageWorker, make_stage_reply
else:
    import example_stage
    from stage import StageWorker, make_stage_reply


class TestStage(unittest.TestCase):
    def test_four_corner_contract(self):
        meta = dict(self.meta, four_corners=True)
        item = dict(boundary="frame_outer", track_id="w", polygon=[[7, 8], [45, 9], [47, 46], [9, 41]])
        self.assertEqual(make_stage_reply(meta, [item])["candidates"][0]["polygon"], item["polygon"])
        for bad in ([item, item], [dict(bbox=[1, 1, 8, 8])], [dict(mask=self.left[:, :, 0])],
                    [dict(item, polygon=item["polygon"][:3])]):
            with self.assertRaises(ValueError):
                make_stage_reply(meta, bad)

    def setUp(self):
        self.left = np.zeros((60, 100, 3), np.uint8)
        self.left[20:50, 5:40] = self.left[5:40, 60:95] = 255
        self.meta = dict(v=1, task_id="patrol", attempt_id=1, seq=42, t_cap=85.,
                         view="left_rect", calib_id="offline", size=[100, 60])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def worker(self, code=None, **options):
        path = Path(example_stage.__file__)
        if code:
            path = self.folder / "test_provider.py"
            path.write_text(code, encoding="utf-8")
        worker = StageWorker(path, **options)
        self.addCleanup(worker.close)
        worker.start("patrol", 1)
        self.assertTrue(worker.submit(self.meta, self.left))
        return worker

    def wait(self, poll, timeout=8.0):
        until = monotonic() + timeout
        while monotonic() < until:
            value = poll()
            if value:
                return value
            sleep(.005)
        self.fail("等待子进程超时")

    def test_candidates_and_frame_copy(self):
        worker = self.worker()
        self.left[:] = 0
        self.meta["size"][0] = 40
        self.assertFalse(worker.submit(self.meta, self.left))
        result = self.wait(worker.poll)
        self.assertEqual(result["meta"]["size"], [100, 60])
        candidates = result["candidates"]
        self.assertEqual([min(p[0] for p in c["polygon"]) for c in candidates], [5, 60])
        self.assertEqual([c["idx"] for c in candidates], [0, 1])
        meta = dict(result["meta"], seq=43, t_cap=85.1)
        for change in (dict(seq=42), dict(t_cap=85.), dict(attempt_id="old"),
                       dict(task_id="other"), dict(calib_id="old"), dict(size=[50, 30])):
            self.assertFalse(worker.submit(dict(meta, **change), self.left))
        with self.assertRaises(ValueError):
            worker.submit(meta, self.left[:, :50])
        self.assertTrue(worker.submit(meta, self.left))
        self.assertEqual(self.wait(worker.poll), dict(meta=meta, candidates=[]))

    def test_legacy_segment_has_no_authority(self):
        worker = self.worker("""
def segment(left_bgr):
    return [dict(bbox=[0, 1, 100, 60], score=.9, track_id=7, idx=3, quad=[],
                 disp=[1, 2, 3, 4], range_m=5.0, approach_allowed=True)]
""")
        self.assertEqual(self.wait(worker.poll), dict(meta=self.meta, candidates=[
            dict(idx=0, bbox=[0., 1., 100., 60.], score=.9, track_id=7)]))

    def test_module_start_observe_cancel(self):
        signal = self.folder / "cancelled"
        worker = self.worker("""
from pathlib import Path
def start(context):
    global attempt
    attempt = context["attempt_id"]
def observe(left_bgr, meta):
    assert meta["attempt_id"] == attempt
    meta["size"][0] = 0
    return [dict(boundary="frame_outer", polygon=[[5,5],[50,6],[45,44],[6,42]])]
def cancel():
    Path(%r).touch()
""" % str(signal))
        self.assertEqual(self.wait(worker.poll)["meta"], self.meta)
        worker.cancel()
        self.wait(signal.exists)
        self.assertIsNone(worker.poll())

    def test_cancel_blocked_and_restart(self):
        signal = self.folder / "busy"
        worker = self.worker("""
from pathlib import Path
import time
def observe(left_bgr, meta):
    if meta["attempt_id"] == 1:
        Path(%r).touch()
        time.sleep(.12)
    return [dict(bbox=[1,2,30,40], track_id=meta["attempt_id"])]
""" % str(signal))
        self.wait(signal.exists)
        before = monotonic()
        worker.cancel()
        self.assertLess(monotonic() - before, .1)
        self.assertIsNone(worker.poll())
        with self.assertRaises(ValueError):
            worker.start("patrol", 1)
        worker.start("patrol", 2)
        self.assertFalse(worker.submit(self.meta, self.left))
        self.assertTrue(worker.submit(dict(self.meta, attempt_id=2), self.left))
        result = self.wait(worker.poll)
        self.assertEqual(result["meta"]["attempt_id"], 2)
        self.assertEqual(result["candidates"][0]["track_id"], 2)
        sleep(.15)
        self.assertIsNone(worker.poll())

    def test_restart_releases_single_client_before_next_import(self):
        marker = self.folder / "connection_in_use"
        worker = self.worker("""
from pathlib import Path
import time
marker = Path(%r)
marker.touch(exist_ok=False)
def observe(left_bgr, meta):
    return []
def cancel():
    time.sleep(.16)
    marker.unlink()
""" % str(marker))
        self.assertEqual(self.wait(worker.poll)["candidates"], [])
        self.assertTrue(marker.exists())
        worker.start("patrol", 2)
        self.assertTrue(worker.submit(dict(self.meta, attempt_id=2), self.left))
        self.assertEqual(self.wait(worker.poll), dict(meta=dict(self.meta, attempt_id=2), candidates=[]))
        worker.close()
        self.wait(lambda: not marker.exists())

    def test_blocked_plugin_timeouts(self):
        for opts, code, error in [
                (dict(startup_s=.1), "import time; time.sleep(10)", "startup_timeout"),
                (dict(timeout_s=.1), "def segment(left): import time; time.sleep(10)", "timeout")]:
            with self.subTest(error=error):
                worker = self.worker(code, **opts)
                failed = self.wait(worker.poll)
                self.assertEqual(failed["error"], error)
                self.assertEqual(failed["meta"], self.meta)
                self.assertFalse(worker.submit(self.meta, self.left))
                self.assertIsNone(worker.poll())

    def test_deadline_applies_to_already_returned_data(self):
        worker = self.worker("def segment(left): return []", timeout_s=.1)
        # 即使插件已经完成，宿主取包太晚也不能接管。
        self.wait(lambda: worker._replies.qsize() == 2)
        sleep(.12)
        self.assertEqual(self.wait(worker.poll).get("error"), "timeout")

    def test_crash_bad_reply_and_exception(self):
        for code, error in [
                ("def segment(left): import os; os._exit(17)", "worker_exit"),
                ("def segment(left): return [{'bbox': [1, 2, 300, 30]}]", "invalid_reply"),
                ("def segment(left): raise RuntimeError('offline')", "provider_error")]:
            with self.subTest(error=error):
                worker = self.worker(code)
                result = self.wait(worker.poll)
                self.assertEqual(result["error"], error)
                self.assertFalse(result["candidates"])
                self.assertIsNone(worker.poll())

    def test_reject_bad_frame_or_partial_candidates(self):
        for override in (dict(v=True), dict(task_id=""), dict(attempt_id=False),
                         dict(view="left_raw"), dict(seq=-1), dict(t_cap=float("nan")),
                         dict(size=[50]), dict(calib_id=None)):
            with self.assertRaises(ValueError):
                make_stage_reply(dict(self.meta, **override), [])
        box = dict(bbox=[5, 10, 70, 30])
        for invalid in (dict(bbox=[5, 30, 70, 30]), dict(bbox=[0, 1, 10, float("inf")]),
                        dict(box, score=float("nan")), dict(box, track_id=[])):
            with self.assertRaises(ValueError):
                make_stage_reply(self.meta, [box, invalid])


if __name__ == "__main__":
    unittest.main()
