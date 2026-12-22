# -*- coding: utf-8 -*-
"""sim 占位: diagnostic_msgs/msg（只用于离线测试 import）。"""
from _msgbase import Header


class KeyValue(object):
    def __init__(self):
        self.key = ""
        self.value = ""


class DiagnosticStatus(object):
    OK, WARN, ERROR, STALE = 0, 1, 2, 3

    def __init__(self):
        self.level = self.OK
        self.name = ""
        self.message = ""
        self.hardware_id = ""
        self.values = []


class DiagnosticArray(object):
    def __init__(self):
        self.header = Header()
        self.status = []
