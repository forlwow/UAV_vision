"""Offline status tests. Run with python3 tools/monitor_status_test.py."""
import os
import subprocess
import sys
import time
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vb09.monitor import launcher


class WindowMonitorTests(unittest.TestCase):
    def test_window_select_never_publishes_and_reddot_still_works(self):
        import flight_monitor as monitor
        handler = SimpleNamespace(path="/api/select", args=None, _send=lambda *args: args,
                                  _body=lambda: {"mode": "track", "trk_id": 4})
        state = {"script_alive": True, "telemetry": {}, "gate": {"kind": "window"}}
        with patch.object(monitor.STORE, "snapshot", return_value=state), patch(
                "vb09.monitor.ros.publish_select", return_value=(True, "ok")) as publish:
            self.assertEqual(monitor.Handler.do_POST(handler)[0], 409)
            state["gate"]["kind"] = "reddot"
            state["telemetry"]["patrol"] = {"active": True}
            self.assertEqual(monitor.Handler.do_POST(handler)[0], 409)
            publish.assert_not_called()
            state["telemetry"].clear()
            self.assertEqual(monitor.Handler.do_POST(handler)[0], 200)
            publish.assert_called_once_with({"mode": "track", "trk_id": 4})

    def test_window_archive_is_opt_in_and_local(self):
        import flight_monitor as monitor
        args = SimpleNamespace(fake=True, host="127.0.0.1")
        self.assertIsNone(monitor._window_log(args))
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "test.zip"
            args.window_log = str(archive)
            self.assertIsNone(monitor._window_log(args))
            archive.write_bytes(b"partial")
            self.assertIsNone(monitor._window_log(args))
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("events.jsonl", "[]")
            with monitor._window_log(args) as stream:
                self.assertEqual(stream.read(), archive.read_bytes())
            args.fake = False
            self.assertIsNone(monitor._window_log(args))
            args.fake, args.host = True, "0.0.0.0"
            self.assertIsNone(monitor._window_log(args))
            if os.name != "nt":
                link = Path(tmp) / "link.zip"
                link.symlink_to(archive)
                args.host, args.window_log = "127.0.0.1", str(link)
                self.assertIsNone(monitor._window_log(args))


class PreviewTest(unittest.TestCase):
    def test_patrol_preview_is_static_even_if_launcher_valid(self):
        with patch.object(launcher.patrol, "enabled", return_value=True), patch.object(
            launcher, "dry_run", side_effect=[
                {"ok": True, "clearance_source": "ros"},
                {"ok": True, "clearance_source": "yaml"},
            ]
        ):
            result = launcher.preview_config(SimpleNamespace(fake=False), {}, [])
        self.assertTrue(result["launcher_ok"])
        self.assertEqual(result["validation_mode"], "dry-run")
        self.assertEqual(result["clearance_source"], "ros")
        self.assertEqual(result["launcher_clearance_source"], "yaml")

    def test_second_pass_preserves_messages_and_comparison(self):
        extra = {"ok": True, "warnings": ["extra"], "clearance_diff": ["field"],
                 "clearance_comparison": "different"}
        with patch.object(launcher.patrol, "enabled", return_value=True), patch.object(
            launcher, "dry_run", side_effect=[{"ok": True, "warnings": ["first"]}, extra]
        ):
            result = launcher.preview_config(SimpleNamespace(), {}, [])
        self.assertEqual(result["warnings"], ["first"])
        self.assertEqual(result["launcher_warnings"], ["extra"])
        self.assertEqual(result["launcher_clearance_diff"], ["field"])
        self.assertEqual(result["launcher_clearance_comparison"], "different")

    def test_compare_presence_even_when_parsed_values_match(self):
        env = dict(enabled=True, control_limits=None, ground_slant_limits=None, reliable_slant_min=1)
        present = {"reliable_slant_min_m": 1}
        for left, right, missing in [(present, {}, "YAML"), ({}, present, "ROS")]:
            with self.subTest(missing=missing):
                self.assertEqual(launcher._compare_clearance_fields(left, right, env, env),
                                 [f"reliable_slant_min_m 在 {missing} 中缺失"])

    def test_distinguish_equal_offline_and_unreadable_sources(self):
        content = "enabled: true\ncontrol_limits_m: [1, 2]\n"
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            launcher.shutil, "which", return_value="rosparam"
        ), patch.object(launcher.subprocess, "run", return_value=SimpleNamespace(
            returncode=0, stdout=content
        )):
            script = str(Path(tmp) / "example.py")
            local = Path(tmp) / "config" / "ground_clearance.yaml"
            local.parent.mkdir()
            self.assertEqual(launcher._installed_ground_clearance(script)[3], "unavailable")
            local.write_text("invalid: [", encoding="utf8")
            self.assertEqual(launcher._installed_ground_clearance(script)[3], "unavailable")
            local.write_text(content, encoding="utf8")
            self.assertEqual(launcher._installed_ground_clearance(script)[3], "equal")
            self.assertEqual(launcher._installed_ground_clearance(script, offline=True)[3], "not_compared")

    def test_static_drift_matches_airborne_sample_standard_deviation(self):
        from vb09.monitor.store import Store
        store = Store()
        for i in range(60):
            store.pose_hist.append((time.time(), .01499 * (-1) ** i, 0., 0.))
        self.assertGreater(store.static_drift()["xy_std"], .015)

    @unittest.skipIf(os.name == "nt", "机载 Bash 脚本")
    def test_sensor_path_preserves_tilde_spaces_and_final_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "现场 node.json"
            path.symlink_to("config.json")
            for arg in ("现场 node.json", "~/现场 node.json", str(path)):
                out = subprocess.check_output(
                    ["bash", "-c", 'source "$1"; uav_config_path "$2"', "test",
                     str(ROOT / "scripts/_common.sh"), arg], cwd=tmp, env=dict(os.environ, HOME=tmp), text=True)
                self.assertEqual(out.strip(), str(path))

    def test_sensor_and_static_distance_windows_can_touch_at_either_end(self):
        info = dict(tfmini_default=False, range_topic="range", min_cm=29, max_cm=57)
        for limits in ((.05, .29), (.57, .70)):
            env = dict(ground_slant_limits=limits, reliable_slant_min=.05,
                       has_bootstrap=False, range_topic="range")
            launcher._validate_ground_window(SimpleNamespace(active=True), env, "test.yaml", info)

    def test_static_limits_only_use_matching_live_flight(self):
        from vb09.monitor.checks import _static_limits
        snap = {"script_alive": True, "telemetry": {"log_dir": "flight_0048"}}
        settings = {"source": "live", "config": {"log_dir": "flight_0048", "params": {
            "STATIC_XY_STD_MAX": .02, "STATIC_Z_STD_MAX": .05, "STATIC_CHECK_S": 3.}}}
        self.assertEqual(_static_limits(snap, settings)[:3], (3., .02, .05))
        settings["config"]["log_dir"] = "flight_0041"
        self.assertIn("默认参考", _static_limits(snap, settings)[3])

    def test_fake_error_is_not_live(self):
        with patch.object(launcher, "dry_run", return_value={"ok": False}):
            result = launcher.preview_config(SimpleNamespace(fake=True), {}, [])
        self.assertEqual(result["monitor_mode"], "fake")
        self.assertEqual(result["validation_mode"], "dry-run")
        self.assertFalse(result["ok"])

    def test_config_digest_is_deterministic_and_sensitive_to_changes(self):
        d1 = launcher.config_digest({"mode": "停靠", "takeoff_h": 1.5}, ["GATE_HOLD_S=2"])
        d2 = launcher.config_digest({"takeoff_h": 1.5, "mode": "停靠"}, ["GATE_HOLD_S=2"])
        d3 = launcher.config_digest({"mode": "停靠", "takeoff_h": 2.0}, ["GATE_HOLD_S=2"])
        self.assertEqual(d1, d2)
        self.assertNotEqual(d1, d3)


if __name__ == "__main__":
    unittest.main()
