"""实机入口测试必须与加载了 OpenCV 和真实环境的发现进程隔离。"""
from pathlib import Path
import subprocess
import sys
import unittest


class WindowFlightEntry(unittest.TestCase):
    def test_stubbed_entrances(self):
        root = Path(__file__).resolve().parents[4]
        for script in ("window_live_test.py", "micovio_start_test.py", "localization_test.py",
                       "micovio_provider_test.py", "localization_flow_test.py", "web_localization_test.py"):
            with self.subTest(script=script):
                result = subprocess.run([sys.executable, str(root / "tools" / script)], cwd=root,
                                        text=True, capture_output=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
