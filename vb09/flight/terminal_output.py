# -*- coding: utf-8 -*-
"""飞行终端中的单行进度显示。进度记录和事件都照常发送到 ROS 日志。"""

import logging
import os
import shutil
import sys
import unicodedata

import rospy


_PROGRESS_NAME = "flight_progress"
_PROGRESS_LOGGER = "rosout." + _PROGRESS_NAME
_ERASE_LINE = "\r\x1b[2K"


def log_progress(message):
    """周期性状态。控制台可用单行显示，rosout 和文件照常记录。"""
    rospy.loginfo(message, logger_name=_PROGRESS_NAME)


def _status_text(message, columns):
    """按终端列宽裁剪，避免状态占两行。"""
    text = []
    cells = 0
    for char in " ".join(message.split()):
        if not char.isprintable():
            continue
        width = (0 if unicodedata.combining(char) else
                 2 if unicodedata.east_asian_width(char) in "AFW" else 1)
        if cells + width >= columns:
            break
        text.append(char)
        cells += width
    return "".join(text)


class _ProgressConsole(logging.Handler):
    def __init__(self, console, stream):
        super().__init__(console.level)
        self.console = console
        self.stream = stream
        self._visible = False

    def _write(self, text):
        try:
            self.stream.write(text)
            self.stream.flush()
            return True
        except (OSError, ValueError):
            # SSH 断开时，状态行写失败不能打断控制循环或日志记录。
            return False

    def _clear(self):
        if self._visible:
            self._write(_ERASE_LINE)
            self._visible = False

    def emit(self, record):
        if record.name == _PROGRESS_LOGGER and record.levelno == logging.INFO:
            if self.console.filter(record):
                columns = shutil.get_terminal_size((80, 24)).columns or 80
                text = _status_text(record.getMessage(), columns)
                self._visible = self._write(_ERASE_LINE + text)
            return
        self._clear()
        self.console.handle(record)

    def close(self):
        self.acquire()
        try:
            self._clear()
        finally:
            self.release()
            super().close()


def configure_terminal_output():
    """在 rospy.init_node 后包装 ROS 控制台的处理器。"""
    term = os.environ.get("TERM", "dumb")
    if (os.environ.get("UAV_TERMINAL_VERBOSE") == "1"
            or term in ("", "dumb") or not (sys.stdin.isatty() and sys.stdout.isatty())):
        return False
    try:
        from rosgraph.roslogging import RosStreamHandler
    except ImportError:
        return False

    installed = False
    logger = logging.getLogger(_PROGRESS_LOGGER)
    while logger is not None:
        for handler in tuple(logger.handlers):
            if isinstance(handler, RosStreamHandler):
                logger.removeHandler(handler)
                logger.addHandler(_ProgressConsole(handler, sys.stdout))
                installed = True
        if not logger.propagate:
            break
        logger = logger.parent
    return installed
