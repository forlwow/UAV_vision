"""双终端与启动选择的离线契约。所有任务均以 --dry-run 运行。"""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FlowTest(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        plan = dict(version=1, heading_reference="takeoff_heading",
                    waypoints=[dict(id="P1", x_m=3, y_m=4, z_m=1.5)])
        self.site = self.home / "route.conf"
        self.site.write_text("target=红点\nmode=停靠\nscene=地面\npatrol_enabled=true\npatrol_plan="
                             + json.dumps(plan) + "\n", encoding="utf-8")

    def command(self, *args, ok=True):
        env = {"HOME": str(self.home), "PATH": os.environ["PATH"], "LANG": "C.UTF-8"}
        p = subprocess.run([*args, "--dry-run"], cwd=ROOT, text=True, env=env,
                           capture_output=True, timeout=10)
        self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return p.stdout

    def profile(self, *args, window=False, ok=True):
        path, name = ("config", "window_4m") if window else (str(self.home), "route")
        result = self.command(sys.executable, "stage14_mission.py", "--json", "--sites-dir",
                              path, "--site", name, *args, ok=ok)
        if ok:
            return json.loads(result)

    def test_patrol_defaults_and_source_override(self):
        old = self.profile("--patrol-live")
        self.assertNotIn("localization", old)
        for name, deadline in (("micovio", .6), ("vins", .8)):
            data = self.profile("--patrol-live", "--localization", name)
            self.assertTrue(data["patrol_live"])
            self.assertEqual(data["localization"], name)
            self.assertEqual(data["params"]["VISION_LOST_LAND_S"], deadline)
            if name == "vins":
                self.assertEqual(old["params"], data["params"])

    def test_preview_reports_limited_raw_coverage_only_for_mico(self):
        for name in ("micovio", "vins"):
            out = self.command(sys.executable, "stage14_mission.py", "--sites-dir", "config",
                               "--site", "window_4m", "--window-live", "check", "--localization", name)
            self.assertEqual("MAV_ODOM_LP=0 无法独立判断原始视觉断流" in out, name == "micovio")
            self.assertEqual("视觉断供 0.50s 后缓降" in out, name == "vins")

    def test_refuse_cross_mode_and_unsafe_overrides(self):
        for extra in (("--localization", "vins"), ("--micovio",), ("--window-live", "drive"),
                      ("--set", "VISION_LOST_LAND_S=1"), ("--set", "VISION_LOST_ENABLE=false"),
                      ("--set", "GATE_ALLOW_SIM_DRIVE=true")):
            with self.subTest(extra=extra):
                self.profile("--micovio", *extra, ok=False)
        self.profile("--localization", "auto", ok=False)
        self.profile("--localization", "micovio", window=True, ok=False)

    def test_window_check_drive_and_compatibility_alias(self):
        for source in (("--localization", "vins"), ("--micovio",), ("--localization", "micovio")):
            for mode in ("check", "drive"):
                data = self.profile(*source, "--window-live", mode, window=True)
                self.assertEqual(data["window_live"], mode)
                self.assertEqual(data["localization"], source[-1].lstrip("-"))
                self.assertEqual(data["params"]["GATE_DOCK_D_STOP"], 4)

    def test_shell_preview_has_no_startup_side_effects(self):
        shell = ("bash", "scripts/start_all.sh", "-y")
        out = self.command(*shell, "--target", "window", "--localization", "micovio")
        self.assertIn("window_live.py air --live", out)
        self.assertNotIn("run_vision.py", out)
        default = self.command(*shell)
        self.assertIn("run_vision.py gate_gcs", default)
        self.assertIn("视觉主高", default)
        self.assertIn("stereo120", self.command(*shell, "--localization", "vins"))
        for extra in (("--bench-switch",), ("--target", "window", "--mode", "gate"),
                      ("--micovio", "--localization", "vins")):
            self.command(*shell, *extra, ok=False)
        self.assertEqual(list(self.home.iterdir()), [self.site])

    def test_only_explicit_live_gcs_reaches_ground(self):
        import gcs_gate
        argv = ["gcs_gate.py", "--target", "window", "--mode", "2", "--window-stage", "inspection.py"]
        with patch("window_live.ground") as ground, patch.object(sys, "argv", argv):
            gcs_gate.main()
            ground.assert_called_once_with("inspection.py")
        with contextlib.redirect_stderr(io.StringIO()):
            for extra in (["--mode=1"], ["--dry-run"], ["--target=reddot"], ["--params", "x"],
                          ["--headless"], ["--drone", "host"], ["--manifest", "x"]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    gcs_gate.parse_args(argv[1:] + extra)


if __name__ == "__main__":
    unittest.main()
