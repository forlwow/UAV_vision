"""Offline status tests. Run with python3 tools/monitor_status_test.py."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vb09.monitor import launcher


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
