# -*- coding: utf-8 -*-
"""北醒 TFmini Plus 的 UART 标准 9 字节帧（距离单位 cm）。"""

import struct
from dataclasses import dataclass, field
from typing import List, Optional


_HEADER = b"\x59\x59"
_FRAME_SIZE = 9
_SATURATED_STRENGTH = 65535

DEFAULT_BAUD = 115200
DEFAULT_READ_TIMEOUT_S = 0.1
HARDWARE_MIN_DISTANCE_CM = 10
HARDWARE_MAX_DISTANCE_CM = 1200
HARDWARE_MIN_STRENGTH = 100


@dataclass(frozen=True)
class TFminiPlusLimits:
    """现场可以收紧的测距窗口和信号强度门限。"""

    min_distance_cm: int = HARDWARE_MIN_DISTANCE_CM
    max_distance_cm: int = HARDWARE_MAX_DISTANCE_CM
    min_strength: int = HARDWARE_MIN_STRENGTH

    def __post_init__(self):
        if not HARDWARE_MIN_DISTANCE_CM <= self.min_distance_cm < self.max_distance_cm <= HARDWARE_MAX_DISTANCE_CM:
            raise ValueError(f"测距窗口须满足 {HARDWARE_MIN_DISTANCE_CM} <= min < max <= {HARDWARE_MAX_DISTANCE_CM} cm")
        if not HARDWARE_MIN_STRENGTH <= self.min_strength < _SATURATED_STRENGTH:
            raise ValueError(f"信号强度门限须满足 {HARDWARE_MIN_STRENGTH} <= min < {_SATURATED_STRENGTH}")


DEFAULT_LIMITS = TFminiPlusLimits()


@dataclass(frozen=True)
class TFminiPlusSample:
    distance_cm: int
    strength: int
    temperature_c: float
    limits: TFminiPlusLimits = field(default=DEFAULT_LIMITS, repr=False)

    @property
    def status(self) -> str:
        if self.strength == _SATURATED_STRENGTH:
            return "saturated"
        if self.strength < self.limits.min_strength:
            return "weak_signal"
        if not self.limits.min_distance_cm <= self.distance_cm <= self.limits.max_distance_cm:
            return "out_of_range"
        return "ok"

    @property
    def distance_m(self) -> Optional[float]:
        return self.distance_cm / 100.0 if self.status == "ok" else None


class TFminiPlusParser:
    """接收任意长度的串口数据块，对齐帧头并检查校验和。"""

    def __init__(self, limits: TFminiPlusLimits = DEFAULT_LIMITS):
        self._buffer = bytearray()
        self._limits = limits
        self.checksum_errors = 0

    def feed(self, data: bytes) -> List[TFminiPlusSample]:
        self._buffer.extend(data)
        samples = []
        offset = 0
        while True:
            start = self._buffer.find(_HEADER, offset)
            if start == -1:
                # 保留可能跨数据块的第一个帧头字节。
                if offset < len(self._buffer) and self._buffer[-1] == _HEADER[0]:
                    del self._buffer[:-1]
                else:
                    self._buffer.clear()
                break
            end = start + _FRAME_SIZE
            if end > len(self._buffer):
                del self._buffer[:start]
                break
            frame = self._buffer[start:end]
            if (sum(frame[:-1]) & 0xFF) != frame[-1]:
                self.checksum_errors += 1
                offset = start + 1
                continue
            distance, strength, temp = struct.unpack_from("<HHH", frame, 2)
            samples.append(TFminiPlusSample(distance, strength, temp / 8.0 - 256, self._limits))
            offset = end
        return samples
