"""地面红点小屏显示。使用模拟画面和录制包接口，不联网、不创建 GUI。"""
import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gcs_gate as gcs
from vb09.monitor import detection_hud as hud


class LaunchTest(unittest.TestCase):
    def test_defaults_and_override(self):
        for mode in (0, 1, 2):
            args = gcs.parse_args(["--mode", str(mode)])
            self.assertEqual((args.mode, args.target, args.drone), (mode, "reddot", "192.168.2.20"))
        args = gcs.parse_args(["--mode", "1", "--target", "ring", "--drone", "127.0.0.1"])
        self.assertEqual((args.target, args.drone), ("ring", "127.0.0.1"))

    def test_explicit_mode_required(self):
        for argv in ([], ["--drone", "127.0.0.1"], ["--mode", "3"], ["--real"],
                     ["--mode", "1", "--real"], ["--replay", "rec"]):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ex:
                gcs.parse_args(argv)
            self.assertEqual(ex.exception.code, 2)


class DisplayTest(unittest.TestCase):
    def setUp(self):
        self.fst = dict(t=100., pose="ok", published=True, age_ms=0, trk_id=7,
                        stage="near", dist=2.93)
        self.left = np.full((540, 960, 3), 80, np.uint8)

    def test_pixels_and_track_are_separate(self):
        self.assertEqual(hud.feedback(None, 100., 1)[0], "CANDIDATE")
        self.assertEqual(hud.feedback(None, 100., 0)[0], "SEARCH")
        msg = hud.feedback(self.fst, 100.2, 0)[0]
        self.assertIn("TRACK #7", msg)
        self.assertIn("200ms", msg)
        self.assertNotIn("LOCK", msg)

    def test_invalid_feedback_hides_id_and_range(self):
        for delta in (dict(sim=True), dict(ver_bad=["cfg"]), dict(t=99.),
                      dict(t=102.), dict(stage="coast"), dict(stage="blind"),
                      dict(age_ms=400), dict(pose="stale"), dict(published=False),
                      dict(t=None), dict(age_ms=float("nan"))):
            with self.subTest(delta=delta):
                label, detail, _ = hud.feedback(dict(self.fst, **delta), 100.2, 1)
                self.assertNotIn("#7", label + detail)
                self.assertNotIn("2.9m", label + detail)

    def test_stall_clears_info_then_recovers(self):
        with patch.object(hud.time, "monotonic", return_value=10.) as clock, \
                patch.object(cv2, "imshow") as show, patch.object(cv2, "waitKey", return_value=-1) as key, \
                redirect_stdout(io.StringIO()):
            display = hud.DetectionHUD("test", False, False)
            dot = SimpleNamespace(u=20., v=30., dmaj=18.)
            display.update(self.left, [dot], self.fst, 100.2, 15.)
            before = show.call_args[0][1].copy()
            self.assertEqual(before.shape, (636, 960, 3))
            self.assertTrue(np.all(self.left == 80))
            clock.return_value += .9
            self.assertFalse(display.poll())
            stale = show.call_args[0][1]
            self.assertFalse(stale[:48].any() or stale[-48:].any())
            self.assertFalse(np.array_equal(stale, before))
            display.update(self.left, [dot], self.fst, 100.2, 15.)
            self.assertTrue(np.array_equal(before, show.call_args[0][1]))
            key.return_value = ord("q")
            self.assertTrue(display.poll())

    def test_replay_main_compact_full_and_headless(self):
        jpg = cv2.imencode(".jpg", np.hstack([self.left, self.left]))[1].tobytes()
        raw = gcs.pack(dict(jpg=jpg, t_cap=100.2, gate=self.fst, seq=1,
                            w=1920, h=540, sbs=True))

        def frames(_folder, slot, stop, _hz):
            def read(**kwargs):
                stop.set()
                return raw
            slot.get = read

        with patch.object(gcs, "replay_loop", side_effect=frames), \
                patch.object(gcs.threading.Thread, "start", lambda thread: thread.run()), \
                patch.object(cv2, "namedWindow"), patch.object(cv2, "resizeWindow"), \
                patch.object(cv2, "destroyAllWindows"), patch.object(cv2, "waitKey", return_value=-1), \
                patch.object(cv2, "imshow") as show, redirect_stdout(io.StringIO()) as output:
            for args, expected in [([], 636), (["--hud", "full"], 1080),
                                   (["--headless"], None), (["--probe"], 1080)]:
                show.reset_mock()
                with patch.object(sys, "argv", ["gcs_gate.py", "--mode", "1", "--replay",
                                                 "test", "--no-preview"] + args):
                    gcs.main()
                if expected is None:
                    show.assert_not_called()
                else:
                    self.assertEqual(show.call_args[0][1].shape[0], expected)
            self.assertIn("[REPLAY]", output.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
