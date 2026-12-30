"""网页预览、启动脚本和只读监控的离线回归。仅用临时 HOME 和替身解释器。"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flight_monitor import Handler
from vb09.monitor import checks, launcher
from vb09.monitor.store import STORE, Store


class WebLocalization(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        for context in (patch.dict(os.environ, HOME=temp.name),
                        patch.object(launcher, "TEMP_DIR", str(self.home / "tmp_site"))):
            context.start()
            self.addCleanup(context.stop)
        self.record = self.home / ".uav_localization"
        self.script = self.home / "fly.sh"
        entry = str(ROOT / "stage14_mission.py")
        self.args = SimpleNamespace(sites_dir=temp.name, script=entry, scripts={"gate": entry},
                                    task="gate", task_src="test", launcher=str(self.script), launcher_max_age=60, fake=True)
        self.window = launcher.fp.load_site("window_4m", str(ROOT / "config"))[0]
        self.body = dict(knobs=self.window, localization="micovio", window_live="check")
        # 由真实 uav_source_ros 加载临时 overlay。替身验证 exec 保持原 SSH 进程号。
        self.overlay = self.home / "program/UAV/devel/setup.bash"
        self.overlay.parent.mkdir(parents=True)
        self.overlay.write_text('export TEST_ROS_PID=$$\nexport PATH="$HOME:$PATH"\n', encoding="utf-8")
        stub = self.home / "python3"
        stub.write_text('#!/bin/sh\n[ "$TEST_ROS_PID" = "$$" ] || exit 42\nprintf "arg=%s\\n" "$@"\n',
                        encoding="utf-8")
        stub.chmod(0o755)

    def post(self, path, body):
        handler = SimpleNamespace(path="/api/" + path, args=self.args, _send=lambda *args: args, _body=lambda: body)
        return Handler.do_POST(handler)

    def run_stub(self, expected=0):
        # 仅检查生成命令的参数。脚本执行时 PATH 中第一个 python3 为上方替身。
        proc = subprocess.run(["bash", str(self.script)], stdin=subprocess.DEVNULL, timeout=5,
                              env=dict(os.environ, PATH=str(self.home) + os.pathsep + os.environ["PATH"]),
                              text=True, capture_output=True)
        self.assertEqual(proc.returncode, expected, proc.stdout + proc.stderr)
        return [line[4:] for line in proc.stdout.splitlines() if line.startswith("arg=")]

    def test_sources_targets_and_digests(self):
        digests = set()
        for source in ("vins", "micovio"):
            self.record.write_text(source + "\n")
            for target, kind, mode in (("窗户", "window", "check"), ("窗户", "window", "drive"),
                                      ("红点", "reddot", ""), ("环", "ring", "")):
                with self.subTest(source=source, kind=kind, mode=mode):
                    knobs = self.window if mode else {"target": target, "mode": "停靠"}
                    body = dict(knobs=knobs, localization=source, window_live=mode)
                    _, preview = self.post("preview", body)
                    self.assertTrue(preview["ok"], preview.get("errors"))
                    self.assertEqual(preview["validation_mode"], "dry-run")
                    self.assertEqual(preview["localization"], source)
                    digest = preview["config_digest"]
                    self.assertNotIn(digest, digests)
                    digests.add(digest)
                    code, result = self.post("launcher_temp", body)
                    self.assertEqual(code, 200, result)
                    self.assertEqual(result["launcher"]["target"], kind)
                    status = launcher.launcher_status(self.args)
                    self.assertEqual(status["config_digest"], digest)
                    argv = self.run_stub()
                    self.assertEqual(argv[argv.index("--localization") + 1], source)
                    self.assertEqual("--window-live" in argv, bool(mode))
                    if mode:
                        self.assertEqual(argv[argv.index("--window-live") + 1], mode)

    def test_ros_setup_failure_and_changed_profile_stop_before_exec(self):
        self.record.write_text("micovio")
        self.assertEqual(self.post("launcher_temp", self.body)[0], 200)
        self.overlay.write_text("return 1\n")
        self.assertEqual(self.run_stub(expected=1), [])
        self.overlay.write_text("export TEST_ROS_PID=$$\n")
        config = Path(launcher.TEMP_DIR) / (launcher.TEMP_SITE + ".conf")
        with config.open("a") as stream:
            stream.write("# changed after preview\n")
        self.assertTrue(launcher.launcher_status(self.args)["conf_changed"])
        self.assertEqual(self.run_stub(expected=1), [])

    def test_saved_window_profile_requires_fresh_choice(self):
        code, result = self.post("save", dict(self.body, name="single", launcher=True))
        self.assertEqual(code, 200, result)
        self.assertNotIn("command", result)
        self.assertNotIn("window_live", Path(result["path"]).read_text(encoding="utf-8"))
        self.assertEqual(self.post("launcher", {"name": "single"})[0], 400)
        self.assertEqual(self.post("launcher", dict(name="single", localization="vins",
                                                    window_live="drive", config_digest="stale"))[0], 409)
        self.assertEqual(self.post("launcher", dict(name="single", localization="vins", window_live="drive"))[0], 200)
        self.assertEqual(launcher.launcher_status(self.args)["window_live"], "drive")

    def test_invalid_flags_and_dangerous_knobs(self):
        for changes in [dict(localization="micovio --set"), dict(window_live=None),
                        dict(window_live=""), dict(window_live="auto"),
                        dict(knobs={"target": "红点", "mode": "停靠"})]:
            self.assertEqual(self.post("launcher_temp", dict(self.body, **changes))[0], 400)
        for changes in [dict(knobs=dict(self.window, dock_dist=3)), dict(sets=["GATE_ALLOW_SIM_DRIVE=True"]),
                        dict(sets=["VISION_LOST_LAND_S=0.9"]), dict(knobs=dict(self.window, mode="冲刺"))]:
            self.assertEqual(self.post("launcher_temp", dict(self.body, **changes))[0], 422)
        self.assertFalse(self.script.exists())

    @patch("vb09.monitor.launcher.shutil.which", return_value=None)
    def test_mismatch_at_preview_generation_and_execution(self, _which):
        self.args.fake = False
        self.record.write_text("vins")
        _, preview = self.post("preview", self.body)
        self.assertTrue(preview["ok"])
        self.assertFalse(preview["launcher_ok"])
        self.assertEqual(self.post("launcher_temp", self.body)[0], 409)
        self.record.write_text("micovio")
        self.assertEqual(self.post("launcher_temp", self.body)[0], 200)
        self.record.write_text("pending")
        self.assertEqual(self.run_stub(expected=1), [])
        self.record.unlink()
        self.assertEqual(self.run_stub(expected=1), [])
        self.record.write_text("micovio")
        with patch.object(STORE, "snapshot", return_value={
                "mavros": {}, "startup_localization": "micovio", "script_alive": True,
                "telemetry": {"localization": {"source": "vins"}}}):
            self.assertEqual(self.post("launcher_temp", self.body)[0], 409)

    def test_micovio_checks_do_not_require_ros_vins(self):
        self.record.write_text("micovio")
        rows = checks.run_checks(self.args, localization="micovio", target="window")
        self.assertNotIn("VINS odometry", [row["name"] for row in rows])
        self.assertIn("MicoVIO / UART2", [row["name"] for row in rows])
        rows = checks.run_checks(self.args, localization="vins")
        self.assertEqual(next(row["status"] for row in rows if row["name"] == "定位源"), "fail")

    def test_micovio_preflight_fusion_and_raw_evidence(self):
        def query(loc, alive=True, conflict=False):
            state = dict(startup_localization="micovio", script_alive=alive,
                         telemetry={"localization": loc}, rates={"vins": 8 if conflict else 0})
            rows = {}
            checks.localization_checks(
                lambda name, status, value, detail: rows.update({name: (status, value + " " + detail)}),
                state, "micovio")
            return rows["定位源"], rows["MicoVIO / UART2"]

        fused = dict(source="micovio", valid=True, px4_valid=True, visual_valid=False,
                     preflight_checked=True, mav_odom_lp=0)
        for loc, alive in ((fused, False), (dict(fused, preflight_checked=False), True),
                           (dict(source="micovio", valid=True), True)):
            source, uart = query(loc, alive)
            self.assertEqual(source[0], "warn")
            self.assertIn("预检未核实", uart[1])
            self.assertNotIn("预检通过", uart[1])
        source, uart = query(fused)
        self.assertEqual(source[0], "ok")
        self.assertIn("融合定位有效", source[1])
        self.assertIn("无法独立确认原始视觉流", uart[1])
        self.assertEqual(query(fused, conflict=True)[1][0], "fail")
        self.assertEqual(query(dict(fused, fault="定位失效"))[0][0], "fail")
        self.assertEqual(query(dict(fused, px4_valid=False))[0][0], "fail")
        for lp in (None, 1):
            source, uart = query(dict(fused, mav_odom_lp=lp))
            self.assertEqual((source[0], uart[0]), ("fail", "fail"))
        source, uart = query(dict(fused, mav_odom_lp=1, visual_valid=True))
        self.assertEqual((source[0], uart[0]), ("ok", "ok"))
        self.assertIn("有效的原始视觉回传", uart[1])

    def test_window_receipt_is_read_only(self):
        store = Store()
        frame = dict(version="v", live=True, sim=False, bridge="b"*32, epoch="", grant="", seq=1,
                     t=time.time(), stage="SELECT", reason="", plane_m=None, v=[0, 0, 0], yaw_rate=0)
        store.set_window(frame, "v")
        state = store.snapshot()
        self.assertTrue(state["window"]["fresh"])
        self.assertNotIn("grant", state["window"])
        with patch.object(STORE, "snapshot", return_value=state), patch("vb09.monitor.ros.publish_select") as send:
            self.assertEqual(self.post("select", {"mode": "none"})[0], 409)
            state.update(window=None, script_alive=True, telemetry={"target": "window"})
            self.assertEqual(self.post("select", {"mode": "none"})[0], 409)
            send.assert_not_called()
        for change in (dict(t=time.time()-1), dict(version="old"), dict(sim=True), dict(live=False)):
            store.set_window(dict(frame, **change), "v")
            self.assertFalse(store.snapshot()["window"]["fresh"])


if __name__ == "__main__":
    unittest.main()
