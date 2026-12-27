"""从解压目录导入，避免仓库源码掩盖巡检联调包漏文件。"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

if __package__:
    from .pack import build
else:
    from pack import build


class WindowKitTests(unittest.TestCase):
    def test_independent_imports(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "kit.zip"
            build(archive)
            with ZipFile(archive) as kit:
                kit.extractall(folder)
            root = Path(folder) / "window_observation"
            code = ("import sys; sys.path.insert(0, sys.argv[1]); "
                    "from vb09.perception.window.guidance_image import GuidanceObserver; "
                    "from vb09.perception.window.guidance_link import Approach")
            subprocess.run([sys.executable, "-I", "-B", "-c", code, str(root)],
                           cwd=root, check=True, timeout=30)
