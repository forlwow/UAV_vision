# -*- coding: utf-8 -*-
"""检查终端的状态行与原有日志是否独立。运行 python3 tools/terminal_output_check.py。"""

import io
import logging
import os
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim" / "stubs"))

import rospy  # noqa: E402
from vb09.flight import terminal_output as terminal  # noqa: E402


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

    def test_disconnected_display_keeps_recording(self):
        self.assertTrue(terminal.configure_terminal_output())
        with patch.object(self.screen, "write", side_effect=BrokenPipeError):
            terminal.log_progress("状态仍记录")
        rospy.logwarn("事件仍显示")
        self.assertEqual(self.screen.getvalue(), "事件仍显示\n")
        self.assertEqual(self.recorded.getvalue(), "状态仍记录\n事件仍显示\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
