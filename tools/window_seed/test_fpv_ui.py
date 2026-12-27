"""只读清单、模拟 UI 事件和本地归档。禁止打开真实窗口或创建飞行连接。"""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import gcs_gate
from tools.window_seed.fpv_ui import WindowPanel, render, samples
from tools.window_seed.run_session import example_rig
from tools.window_seed.trial_log import TrialLog
from vb09.perception import registry
from vb09.perception.window.pose import ExposurePoses
from vb09.perception.window.settings import WindowSettings


class EntryTest(unittest.TestCase):
    def test_window_requires_explicit_dry_run_and_no_other_sources(self):
        flags = ["--target", "window", "--mode", "1", "--window-stage", "inspection.py",
                 "--manifest", "clip.json", "--output", "logs"]
        good = flags + ["--dry-run"]
        self.assertIsNone(gcs_gate.parse_args(good).drone)
        cases = [flags, good + ["--mode", "2"], good + ["--drone", "invalid"],
                 good + ["--headless"], good + ["--record", "temp"],
                 good + ["--replay", "images"], ["--mode", "1", "--dry-run"]]
        for args in cases:
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                gcs_gate.parse_args(args)
        normal = gcs_gate.parse_args(["--mode", "1"])
        self.assertEqual(normal.target, "reddot")
        self.assertEqual(normal.drone, "192.168.2.20")
        self.assertEqual(Path(normal.params).name, "gate_params.json")
        for table in (registry.CODECS, registry.CONFIGS, registry.DETECTORS, registry.JUDGES, registry.LOCATORS):
            self.assertNotIn("window", table)
        with patch.object(sys, "argv", ["gcs_gate.py"] + good), \
                patch("tools.window_seed.fpv_ui.run") as run, patch.object(gcs_gate, "require_msgpack") as wire:
            gcs_gate.main()
            run.assert_called_once()
            wire.assert_not_called()

    def test_manifest_clock_axes_and_queue(self):
        rig = example_rig()
        T = np.array([[0., 0., 1., 2.], [-1., 0., 0., 5.], [0., -1., 0., 3.], [0., 0., 0., 1.]])
        moved = T.copy()
        moved[:3, 3] += [.12, -.08, .04]
        rows = [dict(T_WC=T, t_cap=0.), dict(T_WC=moved, t_cap=.2)]
        (a, _, first, _), (b, _, last, _) = list(samples(rig, rows))
        self.assertEqual((a, b), (0, 1))
        np.testing.assert_allclose(first["R"], np.diag([1., -1., 1.]))
        np.testing.assert_allclose(last["p"], [.08, .04, .12])
        np.testing.assert_allclose(last["v"], [.4, .2, .6])
        with self.assertRaises(ValueError):
            list(samples(rig, list(reversed(rows))))
        with self.assertRaisesRegex(ValueError, "calibration_changed"):
            list(samples(rig, [dict(rows[0], calib_id="old")]))
        obs = dict(t=0., T_WB=T, valid=True, world_id="building", reset_id=0)
        rig.poses = ExposurePoses([obs], np.eye(4), WindowSettings().geometry())
        sample = next(samples(rig, [dict(t_cap=0., t_right=0., t_process=.8)]))
        self.assertAlmostEqual(sample[3], .8)
        self.assertGreater(sample[3], WindowSettings().max_age_s)


class PanelTest(unittest.TestCase):
    def setUp(self):
        self.panel = WindowPanel()
        self.panel.tty = self.panel.confirm = False
        self.panel.term = self.panel.last = self.panel.view = self.panel.clicked = None
        self.panel.buffered = ""
        self.keys = self.panel._terminal = Mock(return_value="")
        self.trial = Mock()
        for name, value in (("waitKey", -1), ("getWindowProperty", 1), ("imshow", None)):
            target = patch.object(cv2, name, return_value=value)
            setattr(self, name, target.start())
            self.addCleanup(target.stop)
        self.image = np.zeros((270, 480, 3), np.uint8)
        self.state = dict(stage="SELECT", seq=6, boxes=[[50, 50, 100, 180]], scores=[.6],
                          chosen=None, hits=3, via="search", command={"arrived": False},
                          plane_m=None, age_ms=0., reason="click_in_camera", box=None,
                          fit_reason="unselected", target_m=4.)

    def show(self, stage):
        with redirect_stdout(StringIO()):
            self.panel.present(self.image, dict(self.state, stage=stage))

    def test_click_mapping_no_overlay_on_inputs(self):
        self.show("SELECT")
        self.assertEqual(render(self.image, self.state).shape, (662, 960, 3))
        self.assertFalse(self.image.any())
        self.panel._mouse(cv2.EVENT_LBUTTONDOWN, 140, 23, None, None)
        self.assertIsNone(self.panel.clicked)
        self.panel._mouse(cv2.EVENT_LBUTTONDOWN, 140, 248, None, None)
        self.assertEqual(self.panel.clicked, (70., 100., 6))
        self.keys.return_value = "m"
        self.assertEqual(self.panel.poll(self.trial), "m")
        self.trial.click.assert_not_called()

    def test_step_selection_cannot_also_select_or_authorize(self):
        self.show("SELECT")
        self.panel._mouse(cv2.EVENT_LBUTTONDOWN, 140, 248, None, None)
        self.waitKey.return_value = ord("V")
        self.keys.return_value = "k\n"
        self.assertEqual(self.panel.poll(self.trial), "v")
        self.assertIsNone(self.panel.clicked)
        self.trial.click.assert_not_called()
        self.keys.return_value = "m"
        self.assertEqual(self.panel.poll(self.trial), "m")
        self.keys.return_value = ""
        self.show("OBSERVE")
        self.assertEqual(self.panel.poll(self.trial), "")

    def test_local_stereo_click_does_not_need_plugin_number(self):
        self.trial.chosen = None
        self.trial.click.return_value = True
        for quad, msg in ((np.ones((4, 2)), "已选中"), (None, "已暂选")):
            self.show("SELECT")
            self.trial.association.quad = quad
            self.panel.clicked = (70., 100., 6)
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(self.panel.poll(self.trial), "")
            self.assertIn(msg, output.getvalue())

    def test_confirm_requires_new_terminal_keys_and_cancel_wins(self):
        self.keys.return_value = "k\n"
        self.show("READY")
        self.keys.return_value = ""
        self.waitKey.return_value = ord("K")
        self.assertEqual(self.panel.poll(self.trial), "")
        self.waitKey.return_value = -1
        for keys, expected in (("k", ""), ("\r", "k"), ("k\nn", "n"), ("ck\r", "c"), ("km\r", "m")):
            self.keys.return_value = keys
            self.assertEqual(self.panel.poll(self.trial), expected)
        self.show("OBSERVE")
        self.keys.return_value = "k\nm"
        self.show("READY")
        self.keys.return_value = ""
        self.assertEqual(self.panel.poll(self.trial), "m")

    def test_during_inference_only_takeover_interrupts_and_stale_k_is_dropped(self):
        self.show("OBSERVE")
        self.keys.return_value = "k\n"
        self.assertFalse(self.panel._interrupt())
        self.keys.return_value = ""
        self.show("READY")
        self.assertEqual(self.panel.poll(self.trial), "")
        self.keys.return_value = "m"
        self.assertTrue(self.panel._interrupt())
        self.keys.return_value = ""
        self.waitKey.return_value = 32
        self.assertTrue(self.panel._interrupt())


class ArchiveTest(unittest.TestCase):
    def test_closed_zip_preserves_invalid_pose_and_excludes_unrelated_files(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "trial"
            args = dest, WindowSettings(), (320, 300, 200., 160., 150., .06), "t", None
            log = TrialLog(*args)
            (dest / "unrelated").write_text("private")
            state = dict(seq=1, t=0., attempt=1, age_ms=None, source_seq=None, rejected=0)
            log.frame(state, dict(quality=np.float32(np.nan)), {}, 10., 0.)
            log.close()
            log.close()
            with zipfile.ZipFile(log.archive) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(set(z.namelist()), {"run.json", "config.json", "detection.jsonl",
                                                    "geometry.jsonl", "pose.jsonl", "events.jsonl", "timing.csv"})
                self.assertIsNone(json.loads(z.read("pose.jsonl"))["quality"])
                self.assertTrue(json.loads(z.read("run.json"))["dry_run"])
            with self.assertRaises(FileExistsError):
                TrialLog(*args)


if __name__ == "__main__":
    unittest.main()
