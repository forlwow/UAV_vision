# -*- coding: utf-8 -*-
"""飞行终端底部状态区。进度记录和事件都照常发送到 ROS 日志。"""

import logging
import os
import select
import shutil
import sys
import time
import unicodedata

import rospy


_PROGRESS_NAME = "flight_progress"
_PROGRESS_LOGGER = "rosout." + _PROGRESS_NAME
_ERASE_LINE = "\r\x1b[2K"
_REDRAW = "\x1b[H\x1b[2J"  # 只清可见区域，不清滚动历史


def log_progress(message):
    """周期性状态。控制台可用单行显示，rosout 和文件照常记录。"""
    rospy.loginfo(message, logger_name=_PROGRESS_NAME)


def _fit_text(message, columns):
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
    return "".join(text), cells


def _status_text(message, columns):
    return _fit_text(message, columns)[0]


class _ProgressConsole(logging.Handler):
    def __init__(self, console, stream):
        super().__init__(console.level)
        self.console = console
        self.stream = stream
        self._visible = False
        self._rows = 0
        self._refresh_at = 0.
        self._panel = False
        self._last_content = None
        self._size = None
        self._widest = 0
        self._clipped_height = False

    def refresh(self, payload):
        """遥测线程刷新。不要等待正在输出普通事件的日志线程。"""
        now = time.monotonic()
        if now < self._refresh_at or not self.lock.acquire(False):
            return
        self._refresh_at = now + .18
        try:
            from vb09.flight.operator_panel import panel_rows
            # SSH 输出队列满时丢弃这次刷新，保留普通日志的原有处理。
            if self.stream is sys.__stdout__ and not select.select([], [self.stream], [], 0)[1]:
                return
            size = shutil.get_terminal_size((80, 24))
            lines = panel_rows(payload)
            if not lines:
                if self._panel:
                    self._clear(size)
                self._panel = False
                return
            if size.columns < 36 or size.lines < 10:
                # 保留当前阶段和紧急提示，不把截断的操作列表当成完整说明。
                lines = [lines[0], ("warn", "请放大至 36列 10行"), lines[-1]]
                if size.lines < 3:
                    lines = lines[-max(1, size.lines):]
            colors = {"warn": "33", "bad": "31", "ok": "32", "info": "36"}
            rendered = []
            widest = 0
            for tone, line in lines:
                text, cells = _fit_text(line, size.columns)
                widest = max(widest, cells)
                if tone and "NO_COLOR" not in os.environ:
                    text = f"\x1b[1;{colors[tone]}m{text}\x1b[0m"
                rendered.append(text)
            content = ("\r\n" + _ERASE_LINE).join(rendered)
            if self._rows and self._size == size and self._last_content == content:
                return
            self._last_content = content
            self._panel = self._write((self._erase(size) or _ERASE_LINE) + content)
            self._rows = len(lines) if self._panel else 0
            self._size, self._widest = size, widest
        except Exception:
            # 显示异常退回原来的单行进度，不能影响遥测和飞行。
            self._clear()
            self._panel = False
        finally:
            self.release()

    def _write(self, text):
        try:
            self.stream.write(text)
            self.stream.flush()
            return True
        except (OSError, ValueError):
            # SSH 断开时，状态行写失败不能打断控制循环或日志记录。
            return False

    def _erase(self, size=None):
        rows = self._rows
        self._rows = 0
        visible, self._visible = self._visible, False
        if rows or visible:
            size = size or shutil.get_terminal_size((80, 24))
            # 缩窗后旧行可能自动折行，减小高度还可能把面板顶部推入历史。
            # 只有原行数不再可靠时才整屏重画，平时保留上方的事件。
            shrunk = rows > size.lines
            restored = self._clipped_height and self._size and size.lines > self._size.lines
            if shrunk or restored or self._widest >= size.columns:
                self._clipped_height = shrunk
                return _REDRAW
        if rows:
            return _ERASE_LINE + ("\x1b[1A" + _ERASE_LINE) * (rows - 1)
        return _ERASE_LINE if visible else ""

    def _clear(self, size=None):
        erase = self._erase(size)
        if erase:
            self._write(erase)

    def emit(self, record):
        if record.name == _PROGRESS_LOGGER and record.levelno == logging.INFO:
            if not self._panel and self.console.filter(record):
                size = shutil.get_terminal_size((80, 24))
                text, cells = _fit_text(record.getMessage(), size.columns or 80)
                self._visible = self._write((self._erase(size) or _ERASE_LINE) + text)
                self._size, self._widest = size, cells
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
                installed = _ProgressConsole(handler, sys.stdout)
                logger.addHandler(installed)
        if not logger.propagate:
            break
        logger = logger.parent
    return installed
