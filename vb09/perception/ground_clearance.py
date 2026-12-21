# -*- coding: utf-8 -*-
"""将带时间戳的下视斜距和机体姿态转换为离地观测。"""

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Optional, Tuple

from vb09.common.geom import quat_to_R, vdot


def range_in_window_m(value, lower, upper):
    """包含 ROS Range.float32 在 TFmini Plus 量程内的舍入误差。"""
    epsilon_m = 1e-6
    return value is not None and math.isfinite(value) and lower - epsilon_m <= value <= upper + epsilon_m


def _finite_vector(name, values, size):
    if not isinstance(values, (tuple, list)) or len(values) != size:
        raise ValueError(f'{name} 必须有 {size} 个分量')
    if not all(type(value) in (int, float) and math.isfinite(value) for value in values):
        raise ValueError(f'{name} 的分量必须是有限数值')
    return tuple(values)


def _unit_quaternion(quaternion):
    norm = math.hypot(*quaternion)
    if not math.isfinite(norm) or norm < 1e-9:
        return None
    return tuple(value / norm for value in quaternion)


@dataclass(frozen=True)
class GroundClearanceConfig:
    sensor_offset_flu_m: Tuple[float, float, float]
    sensor_to_body_quat_xyzw: Tuple[float, float, float, float]
    max_sample_age_s: float = 0.2
    max_attitude_skew_s: float = 0.05
    max_beam_tilt_deg: float = 35.0

    def __post_init__(self):
        offset = _finite_vector('sensor_offset_flu_m', self.sensor_offset_flu_m, 3)
        rotation = _finite_vector('sensor_to_body_quat_xyzw', self.sensor_to_body_quat_xyzw, 4)
        quaternion = _unit_quaternion(rotation)
        if quaternion is None:
            raise ValueError('sensor_to_body_quat_xyzw 需要有效的安装旋转')
        for name in ('max_sample_age_s', 'max_attitude_skew_s', 'max_beam_tilt_deg'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value < float('inf'):
                raise ValueError(f'{name} 必须是大于 0 的有限数值')
        if self.max_attitude_skew_s > self.max_sample_age_s:
            raise ValueError('max_attitude_skew_s 不得大于 max_sample_age_s')
        if self.max_beam_tilt_deg >= 90:
            raise ValueError('max_beam_tilt_deg 必须小于 90°')
        object.__setattr__(self, 'sensor_offset_flu_m', offset)
        object.__setattr__(self, 'sensor_to_body_quat_xyzw', quaternion)


@dataclass(frozen=True)
class GroundClearanceObservation:
    stamp_s: Optional[float] = None
    slant_m: Optional[float] = None
    clearance_m: Optional[float] = None
    age_s: Optional[float] = None
    attitude_skew_s: Optional[float] = None
    valid: bool = False
    reason: str = 'no_range'
    beam_down_cos: Optional[float] = None
    paired_attitude_age_s: Optional[float] = None
    latest_attitude_age_s: Optional[float] = None


@dataclass(frozen=True)
class _RangeSample:
    stamp_s: Optional[float]
    slant_m: Optional[float]
    received_s: float
    reason: Optional[str]


@dataclass(frozen=True)
class _AttitudeSample:
    stamp_s: float
    received_s: float
    up_in_body: Optional[Tuple[float, float, float]]


class GroundClearance:
    """按测距时间匹配姿态。两侧有相邻样本时插值机体系的竖直方向。"""

    def __init__(self, config, *, clock=time.monotonic):
        self._config = config
        self._clock = clock
        self._lock = threading.Lock()
        self._range = None
        self._attitudes = deque(maxlen=64)
        rotation = quat_to_R(*config.sensor_to_body_quat_xyzw)
        self._beam_in_body = tuple(row[0] for row in rotation)  # Range 光束沿传感器 +X
        self._min_down_cos = math.cos(math.radians(config.max_beam_tilt_deg))

    def add_range(self, stamp_s, slant_m, reason=None):
        if not math.isfinite(stamp_s) or stamp_s <= 0:
            stamp_s = None
            reason = reason or 'invalid_range_stamp'
        if not math.isfinite(slant_m) or slant_m <= 0:
            slant_m = None
            reason = reason or 'invalid_range'
        sample = _RangeSample(stamp_s, slant_m, self._clock(), reason)
        with self._lock:
            self._range = sample

    def add_attitude(self, stamp_s, quaternion_xyzw):
        if not math.isfinite(stamp_s) or stamp_s <= 0:
            return
        quaternion = _unit_quaternion(quaternion_xyzw) if quaternion_xyzw is not None else None
        up_in_body = tuple(quat_to_R(*quaternion)[2]) if quaternion is not None else None
        sample = _AttitudeSample(stamp_s, self._clock(), up_in_body)
        with self._lock:
            if self._attitudes and stamp_s < self._attitudes[-1].stamp_s:
                self._attitudes.clear()
            self._attitudes.append(sample)

    def _gap_reason(self, latest, now_s, age, reason):
        """只有当前姿态可用时才把失效归为测距缺口。绝不拿新姿态投影旧测距。"""
        if latest is None:
            return reason
        if latest.stamp_s - now_s > self._config.max_attitude_skew_s:
            return 'attitude_skew'
        if age > self._config.max_sample_age_s:
            return 'stale_attitude'
        if latest.up_in_body is None:
            return 'invalid_attitude'
        if -vdot(latest.up_in_body, self._beam_in_body) < self._min_down_cos:
            return 'beam_tilt'
        return reason

    def snapshot(self, now_s):
        """返回机体参考点与落点的垂直距离，失效时保留诊断字段。"""
        with self._lock:
            sample = self._range
            attitudes = tuple(self._attitudes)
        if sample is None:
            return GroundClearanceObservation()

        now_monotonic = self._clock()
        age_s = max(0.0, now_monotonic - sample.received_s)
        clock_valid = math.isfinite(now_s) and now_s > 0
        if clock_valid and sample.stamp_s is not None:
            age_s = max(age_s, now_s - sample.stamp_s)
        latest = attitudes[-1] if attitudes else None
        latest_age = (max(0., now_s - latest.stamp_s, now_monotonic - latest.received_s)
                      if latest is not None and clock_valid else None)
        observation = GroundClearanceObservation(
            stamp_s=sample.stamp_s, slant_m=sample.slant_m, age_s=age_s,
            latest_attitude_age_s=latest_age,
        )
        if sample.reason is not None:
            reason = sample.reason
            if reason == 'invalid_range' and clock_valid:
                reason = self._gap_reason(latest, now_s, latest_age, reason)
            return replace(observation, reason=reason)

        max_age = self._config.max_sample_age_s
        max_skew = self._config.max_attitude_skew_s
        if not clock_valid or sample.stamp_s - now_s > max_skew:
            return replace(observation, reason='invalid_range_stamp')
        if age_s > max_age:
            return replace(observation, reason=self._gap_reason(latest, now_s, latest_age, 'stale_range'))
        if not attitudes:
            return replace(observation, reason='no_attitude')

        index = min(range(len(attitudes)), key=lambda i: abs(attitudes[i].stamp_s - sample.stamp_s))
        attitude = attitudes[index]
        skew_s = abs(attitude.stamp_s - sample.stamp_s)
        paired_age = max(0., now_s - attitude.stamp_s, now_monotonic - attitude.received_s)
        observation = replace(observation, attitude_skew_s=skew_s, paired_attitude_age_s=paired_age)
        if skew_s > max_skew or attitude.stamp_s - now_s > max_skew:
            return replace(observation, reason='attitude_skew')
        if paired_age > max_age:
            # 0040：测距还差数毫秒过期，配对帧先过期。若仅接收时钟老化或
            # 最新姿态未越过测距时刻，仍按姿态异常处理。
            if (now_s - attitude.stamp_s > max_age and latest.stamp_s > sample.stamp_s
                    and attitude.up_in_body is not None):
                if -vdot(attitude.up_in_body, self._beam_in_body) < self._min_down_cos:
                    return replace(observation, reason='beam_tilt')
                return replace(observation, reason=self._gap_reason(latest, now_s, latest_age, 'stale_range'))
            return replace(observation, reason='stale_attitude')
        if attitude.up_in_body is None:
            return replace(observation, reason='invalid_attitude')

        up = attitude.up_in_body
        # 仅投影竖直分量。插值单位向量可跨越偏航 ±π，避免直接平均欧拉角。
        # 仅有单侧数据时沿用最近帧，不等待将来的姿态，也不外推。
        other_index = index + (1 if attitude.stamp_s < sample.stamp_s else -1)
        if skew_s > 0 and 0 <= other_index < len(attitudes):
            other = attitudes[other_index]
            dt = other.stamp_s - attitude.stamp_s
            if (0 < abs(dt) <= max_skew and other.stamp_s - now_s <= max_skew
                    and max(now_s - other.stamp_s, now_monotonic - other.received_s) <= max_age
                    and other.up_in_body is not None):
                fraction = (sample.stamp_s - attitude.stamp_s) / dt
                if 0 < fraction < 1:
                    if vdot(up, other.up_in_body) < math.cos(math.radians(12)):
                        return replace(observation, reason='invalid_attitude')
                    direction = tuple(a + fraction * (b - a) for a, b in zip(up, other.up_in_body))
                    norm = math.hypot(*direction)
                    up = tuple(x / norm for x in direction)
        down_cos = -vdot(up, self._beam_in_body)
        if down_cos < self._min_down_cos:
            return replace(observation, reason='beam_tilt')
        sensor_up_m = vdot(up, self._config.sensor_offset_flu_m)
        clearance_m = sample.slant_m * down_cos - sensor_up_m
        if not math.isfinite(clearance_m) or clearance_m <= 0:
            return replace(observation, reason='invalid_clearance')
        return replace(observation, clearance_m=clearance_m, valid=True, reason='ok', beam_down_cos=down_cos)
