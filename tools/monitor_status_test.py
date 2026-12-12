"""Offline status tests. Run with python -m unittest tools.monitor_status_test."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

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
