"""Offline status tests. Run with python3 tools/monitor_status_test.py."""
import sys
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
