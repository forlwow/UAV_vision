# -*- coding: utf-8 -*-
"""TFmini Plus 串口读取、连接状态和样本有效期。"""

from dataclasses import dataclass
from time import monotonic
from typing import Optional

from .tfmini_plus import DEFAULT_LIMITS, TFminiPlusParser, TFminiPlusSample


_MAX_READ_BYTES = 4096


@dataclass(frozen=True)
class ReceivedRange:
    sample: TFminiPlusSample
    received_at: float


@dataclass(frozen=True)
class RangeHealth:
    state: str
    latest: Optional[ReceivedRange]
    age_s: Optional[float]
    frames: int
    valid_frames: int
    checksum_errors: int
    discarded_backlogs: int
    last_error: str
    # 逐帧累计的可选诊断计数（2026-12-22，#39）：按每批里**每一帧**的 status 分类累加。
    # 末帧恢复正常也不会掩盖同一批里前面的弱信号/饱和/越界帧。旧的使用方不读这三个字段。
    weak_signal_frames: int = 0
    saturated_frames: int = 0
    out_of_range_frames: int = 0


class TFminiPlusReader:
    """由一个调用线程轮询。open_port 返回支持非阻塞读取的串口对象。"""

    def __init__(self, open_port, *, max_sample_age_s, reconnect_interval_s,
                 limits=DEFAULT_LIMITS, clock=monotonic):
        self._open_port = open_port
        self._max_age = max_sample_age_s
        self._retry_interval = reconnect_interval_s
        self._limits = limits
        self._clock = clock
        self._port = None
        self._retry_at = float('-inf')
        self._last_poll = None
        self._last_error = ''
        self._frames = self._valid_frames = self._checksum_errors = self._discarded_backlogs = 0
        self._weak_signal_frames = self._saturated_frames = self._out_of_range_frames = 0
        self._reset_stream()

    def _reset_stream(self):
        self._parser = TFminiPlusParser(self._limits)
        self._latest = None
        self._pending = None

    def close(self):
        port, self._port = self._port, None
        self._last_poll = None
        self._reset_stream()
        if port is not None:
            try:
                port.close()
            except OSError:
                pass

    def poll(self):
        """读完当前可用的一个数据块，返回其中最后一条通过校验的样本。"""
        now = self._clock()
        if self._port is None and now < self._retry_at:
            return None
        try:
            if self._port is None:
                self._port = self._open_port()
                self._port.reset_input_buffer()
                self._last_error = ''
                self._last_poll = self._clock()
                return None

            waiting = self._port.in_waiting
            if waiting > _MAX_READ_BYTES or now - self._last_poll > self._max_age:
                self._port.reset_input_buffer()
                self._reset_stream()
                self._discarded_backlogs += 1
                self._last_poll = self._clock()
                return None
            self._last_poll = now
            if not waiting:
                return None

            previous_errors = self._parser.checksum_errors
            samples = self._parser.feed(self._port.read(waiting))
            self._checksum_errors += self._parser.checksum_errors - previous_errors
            if samples:
                self._frames += len(samples)
                self._valid_frames += sum(sample.distance_m is not None for sample in samples)
                # 按这一批里的**每一帧**累计非 ok 状态（2026-12-22，#39）：
                # 一次读取中间有坏帧、末帧已恢复正常时，坏帧的计数也要留下。
                for sample in samples:
                    status = sample.status
                    if status == 'weak_signal':
                        self._weak_signal_frames += 1
                    elif status == 'saturated':
                        self._saturated_frames += 1
                    elif status == 'out_of_range':
                        self._out_of_range_frames += 1
                self._latest = ReceivedRange(samples[-1], self._clock())
                self._pending = self._latest if self._latest.sample.distance_m is not None else None
                return self._latest
        except OSError as exc:
            self.close()
            self._last_error = str(exc)
            self._retry_at = self._clock() + self._retry_interval
        return None

    def take_latest(self):
        """每个有效样本最多取走一次，超期样本直接丢弃。"""
        reading, self._pending = self._pending, None
        if reading is not None and self._clock() - reading.received_at <= self._max_age:
            return reading
        return None

    def health(self):
        latest = self._latest
        age = None if latest is None else self._clock() - latest.received_at
        if self._port is None:
            state = 'disconnected'
        elif latest is None:
            state = 'waiting'
        elif age > self._max_age:
            state = 'stale'
        else:
            state = latest.sample.status
        return RangeHealth(state, latest, age, self._frames, self._valid_frames,
                           self._checksum_errors, self._discarded_backlogs, self._last_error,
                           self._weak_signal_frames, self._saturated_frames,
                           self._out_of_range_frames)
