# -*- coding: utf-8 -*-
"""检查终端的状态行与原有日志是否独立。运行 python3 tools/terminal_output_check.py。"""

import io
import logging
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim" / "stubs"))

import rospy  # noqa: E402
from vb09.flight import terminal_output as terminal  # noqa: E402
from vb09.flight.ctx import F  # noqa: E402
from vb09.flight.operator_panel import panel_rows  # noqa: E402


class TTY(io.StringIO):
    def isatty(self):
        return True


class RosStreamHandler(logging.StreamHandler):
    pass


class TerminalOutputTest(unittest.TestCase):
    def setUp(self):
        self.screen = TTY()
        self.recorded = io.StringIO()
        self.console = RosStreamHandler(self.screen)
        self.history = logging.StreamHandler(self.recorded)

        root = logging.getLogger()
        rosout = logging.getLogger("rosout")
        self._patch(patch.object(root, "handlers", [self.console]))
        self._patch(patch.object(rosout, "handlers", [self.history]))
        self._patch(patch.object(rosout, "propagate", True))
        self.addCleanup(rosout.setLevel, rosout.level)
        rosout.setLevel(logging.INFO)
        self.addCleanup(self._close_console)

        roslogging = ModuleType("rosgraph.roslogging")
        roslogging.RosStreamHandler = RosStreamHandler
        self._patch(patch.dict(sys.modules, {"rosgraph.roslogging": roslogging}))
        self._patch(patch.dict(os.environ, {"TERM": "xterm-256color", "UAV_TERMINAL_VERBOSE": ""}))
        self._patch(patch.object(sys, "stdin", TTY()))
        self._patch(patch.object(sys, "stdout", self.screen))
        self._patch(patch.object(rospy, "PRINT", [False]))
        self._patch(patch.object(terminal.shutil, "get_terminal_size", return_value=os.terminal_size((80, 24))))

    def _patch(self, item):
        item.start()
        self.addCleanup(item.stop)

    def _close_console(self):
        for handler in logging.getLogger().handlers:
            handler.close()

    def test_periodic_status_shares_one_line_and_keeps_events(self):
        self.assertTrue(terminal.configure_terminal_output())
        rospy.logwarn("候选列表，按数字键选择")
        terminal.log_progress("[detect] 等待选点")
        terminal.log_progress("[detect] 选点等待回显")
        rospy.loginfo("选点已回显")
        terminal.log_progress("[manual] d=0.20m")
        logging.getLogger("rosout.flight_progress").warning("降落请求")
        erase = terminal._ERASE_LINE
        self.assertEqual(self.screen.getvalue(), (
            "候选列表，按数字键选择\n" + erase + "[detect] 等待选点"
            + erase + "[detect] 选点等待回显" + erase + "选点已回显\n"
            + erase + "[manual] d=0.20m" + erase + "降落请求\n"
        ))
        self.assertEqual(self.recorded.getvalue().splitlines(), [
            "候选列表，按数字键选择", "[detect] 等待选点", "[detect] 选点等待回显", "选点已回显",
            "[manual] d=0.20m", "降落请求",
        ])

    def test_verbose_and_non_tty_keep_regular_output(self):
        with patch.dict(os.environ, {"UAV_TERMINAL_VERBOSE": "1"}):
            self.assertFalse(terminal.configure_terminal_output())
            terminal.log_progress("详细模式")
        with patch.object(sys, "stdout", io.StringIO()):
            self.assertFalse(terminal.configure_terminal_output())
            terminal.log_progress("重定向")
        self.assertEqual(self.screen.getvalue(), "详细模式\n重定向\n")

    def test_narrow_terminal_does_not_wrap_or_insert_a_newline(self):
        self.assertEqual(terminal._status_text("x\n位置很长", 6), "x 位")
        self.assertEqual(terminal._status_text("abc\x1b[2K", 5), "abc[")

    def test_panel_refresh_preserves_logs_and_clears_on_exit(self):
        console = terminal.configure_terminal_output()
        with patch("vb09.flight.operator_panel.panel_rows", side_effect=[
                [("info", "手动待命"), ("bad", "X 强制停桨")], [("ok", "新阶段")], []]), \
                patch.object(terminal.time, "monotonic", side_effect=[1., 2., 3.]):
            console.refresh({})
            terminal.log_progress("只写文件")
            rospy.logwarn("接管事件")
            console.refresh({})
            console.refresh({})
        terminal.log_progress("退回单行")
        self.assertIn("手动待命", self.screen.getvalue())
        self.assertIn("\x1b[1A", self.screen.getvalue())
        self.assertIn("新阶段", self.screen.getvalue())
        self.assertNotIn("只写文件", self.screen.getvalue())
        self.assertIn("退回单行", self.screen.getvalue())
        self.assertEqual(self.recorded.getvalue().splitlines(), ["只写文件", "接管事件", "退回单行"])

    def test_disconnected_display_keeps_recording(self):
        self.assertTrue(terminal.configure_terminal_output())
        with patch.object(self.screen, "write", side_effect=BrokenPipeError):
            terminal.log_progress("状态仍记录")
        rospy.logwarn("事件仍显示")
        self.assertEqual(self.screen.getvalue(), "事件仍显示\n")
        self.assertEqual(self.recorded.getvalue(), "状态仍记录\n事件仍显示\n")

    def test_resize_reflow_compact_and_restore(self):
        console = terminal.configure_terminal_output()
        rows = [("warn", "较长的任务提示" * 5), ("", "高度"), ("info", "T 开始巡逻"),
                ("info", "J 正常降落"), ("bad", "X 强制停桨")]

        def draw(cols, height):
            start = self.screen.tell()
            terminal.shutil.get_terminal_size.return_value = os.terminal_size((cols, height))
            console._refresh_at = 0
            console.refresh({})
            return self.screen.getvalue()[start:]

        with patch("vb09.flight.operator_panel.panel_rows", return_value=rows):
            self.assertIn("T 开始巡逻", draw(86, 22))
            self.assertEqual(draw(86, 22), "")
            self.assertIn(terminal._REDRAW, draw(36, 10))
            self.assertNotIn(terminal._REDRAW, draw(52, 14))
            short = draw(52, 4)
            self.assertIn(terminal._REDRAW, short)
            self.assertIn("请放大", short)
            self.assertIn("X 强制停桨", short)
            self.assertNotIn("T 开始巡逻", short)
            self.assertIn("T 开始巡逻", draw(76, 18))
            self.assertIn("请放大", draw(25, 18))
            self.assertIn("J 正常降落", draw(82, 24))
            self.assertIn("J 正常降落", draw(82, 25))
        self.assertNotIn("\x1b[3J", self.screen.getvalue())

    def test_event_between_resize_and_next_refresh(self):
        console = terminal.configure_terminal_output()
        with patch("vb09.flight.operator_panel.panel_rows", return_value=[("warn", "旧提示" * 12)]):
            console.refresh({})
        terminal.shutil.get_terminal_size.return_value = os.terminal_size((38, 12))
        rospy.logwarn("接管事件")
        self.assertIn(terminal._REDRAW + "接管事件", self.screen.getvalue())
        self.assertEqual(self.recorded.getvalue().strip(), "接管事件")


class OperatorPanelTest(unittest.TestCase):
    def setUp(self):
        self.hint = dict(t=10., seg="manual", back=False, route=True, patrol=True, manual_end=25.)
        self.t = dict(t=10., phase="gate", sub_mode="manual", mode="dock", abort=False, land=False,
                      takeover=None, z_filt=4., origin=[0, 0, 2.5], gate={"seg": "manual"},
                      mission={}, patrol={}, ground_clearance=dict(valid=False, clearance_m=8.))
        self.raw = dict(published=True, age_ms=0, trk_id=7, pose="ok", stage="mid")
        self.sample = dict(sel=dict(state="bound", seq=5, trk_id=7), t=9.9, recv=9.98)
        for attr, value in dict(tele=SimpleNamespace(state=SimpleNamespace(mode="OFFBOARD"),
                                                      battery=SimpleNamespace(voltage=15.6)),
                                operator_hint=self.hint, keyboard_active=True,
                                gate_in=SimpleNamespace(tracked=True, current_observation=lambda: (
                                    self.raw, self.sample))).items():
            patcher = patch.object(F, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def show(self, seg=None):
        if seg:
            self.t["sub_mode"] = self.t["gate"]["seg"] = self.hint["seg"] = seg
        return " ".join(row for _, row in panel_rows(self.t))

    def test_manual_pause_and_handoff(self):
        line = self.show()
        for part in ("V 重设", "T 在 A", "N 跳过", "J 正常", "15s", "15.60V", "Z 1.50m", "激光 --"):
            self.assertIn(part, line)
        self.t["mission"].update(state="paused", paused_waypoint="P2")
        self.assertIn("T 续飞 P2", self.show())
        self.assertNotIn("V 重设", self.show())
        self.hint["patrol"] = False
        self.assertIn("T 开始停靠", self.show())
        self.assertNotIn("N 跳过", self.show())
        self.hint["route"] = False
        self.assertNotIn("V 重设", self.show())

    def test_laser_primary_and_latched_manual_fallback(self):
        laser = dict(stage="manual", target_m=1.62, reason="正常")
        self.t["height_protection"] = dict(latest=dict(laser_hold=laser))
        self.assertIn("激光定高 1.62m", self.show())
        laser.update(fault="测距断流")
        line = self.show()
        self.assertIn("局部 Z 手动", line)
        self.assertNotIn("T 在 A", line)
        self.assertIn("L 紧急降落", line)

    def test_laser_wait_overrides_review_and_manual_prompts(self):
        self.t["patrol"].update(state="patrol_review", default_track_id=7, remaining_s=9, waypoint_id="P1")
        laser = dict(stage="patrol", paused=True, remaining_s=2.15, reason="复核稳定回波")
        self.t["height_protection"] = dict(latest=dict(laser_hold=laser))
        for seg in ("patrol_review", "manual"):
            line = self.show(seg)
            for part in ("局部位置保持", "2.15s", "复核稳定回波", "L 紧急降落"):
                self.assertIn(part, line)
            for part in ("T 在 A", "y 回车", "n 回车"):
                self.assertNotIn(part, line)
        laser.update(restoring=True, target_m=1.64, reason="缓慢恢复原高度")
        line = self.show("patrol_review")
        for part in ("激光恢复原高度", "目标净空 1.64m", "确认无效", "L 紧急降落"):
            self.assertIn(part, line)
        self.assertNotIn("局部位置保持", line)

    def test_patrol_review_is_separate_from_commit(self):
        self.t["patrol"].update(state="patrol_review", default_track_id=7, remaining_s=9, waypoint_id="P1")
        self.hint["back"] = True
        line = self.show("patrol_review")
        self.assertIn("y 回车 确认 #7", line)
        self.assertIn("M 暂停回手动", line)
        self.assertNotIn("WASD", line)
        self.assertNotIn("J 正常", line)
        self.t["patrol"]["recovering"] = True
        self.assertNotIn("y 回车", self.show())
        self.assertIn("n 回车", self.show())
        self.t["sub_mode"] = "patrol_scan"
        self.assertNotIn("n 回车", self.show())
        self.t["patrol"].update(state="patrol_scan", sector_index=1, sector_count=8)
        self.assertIn("WASD/RF/QE/空格", self.show("patrol_scan"))

    def test_lock_and_commit(self):
        self.hint.update(tid=7, seq=5, back=True, hold_end=22.)
        self.t["gate"].update(gate_used={"locked": True}, plan={"v": 1.8})
        self.assertIn("已锁定 #7", self.show("hold"))
        self.hint["commit"] = ("Y", 22.)
        self.assertIn("Y 接受", self.show("commit"))
        self.assertNotIn("G 确认", self.show())
        self.hint["commit"] = ("G", 22.)
        self.assertIn("G 确认", self.show())
        for change in (dict(age_ms=800), dict(ver_bad=True), dict(published=False),
                       dict(trk_id=9), dict(stage="coast")):
            with patch.dict(self.raw, change):
                self.assertNotIn("已锁定", self.show())
                self.assertNotIn("G 确认", self.show())
        self.hint["commit"] = ("settle", 12.)
        self.assertIn("无需再按键", self.show())
        self.assertNotIn("G 确认", self.show())
        self.hint["commit"] = ("release", 22.)
        self.assertNotIn("G 确认", self.show())

    def test_overrides_and_exit(self):
        self.t["height_protection"] = dict(latest=dict(decision=dict(blocks_mission=True)))
        self.assertNotIn("J 正常", self.show())
        self.t["height_protection"] = {}
        self.assertIn("制动后降落", self.show("dash"))
        self.t["land"] = True
        self.assertIn("降落已延后", self.show("brake"))
        self.t.update(phase="auto_land", landing_handoff="requested")
        self.assertIn("未确认", self.show())
        self.assertNotIn("L 紧急", self.show())
        self.t.update(phase="handover", takeover="POSCTL")
        self.assertIn("Ctrl+C", self.show())
        self.assertNotIn("L 紧急", self.show())
        F.keyboard_active = False
        self.assertNotIn("X 强制", self.show())
        self.t.update(phase="cleanup")
        self.assertEqual("", self.show())


if __name__ == "__main__":
    unittest.main(verbosity=2)
