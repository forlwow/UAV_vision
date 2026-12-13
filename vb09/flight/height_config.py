# -*- coding: utf-8 -*-
"""现场档案和飞行任务共用的离地高度配置。"""

from dataclasses import dataclass, fields, replace
from math import isfinite
from typing import Optional


PX4_HEIGHT_SOURCES = {"气压计": 0, "GPS": 1, "视觉": 3}


@dataclass(frozen=True)
class TakeoffBootstrap:
    """独立近距参考可用时，装机验证过的离地接入包络。"""

    max_vz_mps: float
    timeout_s: float
    max_clearance_m: float
    agreement_m: float

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"ground_clearance.bootstrap.{field.name} 须为有限正数")


@dataclass(frozen=True)
class HeightConfig:
    agl_mode: str = "关闭"
    agl_min_enable: str = "关闭"
    agl_max_enable: str = "关闭"
    agl_min_m: float = 0.60
    agl_max_m: float = 2.50
    agl_takeoff: str = "局部 Z"
    agl_landing: str = "局部 Z"
    agl_px4_height_source: str = "任一非测距"
    agl_takeoff_max_m: Optional[float] = None
    agl_land_handoff_m: float = 0.40
    agl_margin_m: float = 0.15
    agl_trigger_s: float = 0.15
    agl_hysteresis_m: float = 0.10
    agl_stable_s: float = 0.50
    agl_hold_s: float = 6.0
    agl_vz_max: float = 0.45
    agl_takeoff_vz_max: Optional[float] = None
    takeoff_max_s: Optional[float] = None

    @classmethod
    def from_knobs(cls, knobs):
        return cls(**{f.name: knobs[f.name] for f in fields(cls) if f.name in knobs})

    @property
    def lower(self):
        return self.agl_min_m if self.agl_min_enable == "启用" else None

    @property
    def upper(self):
        return self.agl_max_m if self.agl_max_enable == "启用" else None

    @property
    def laser_takeoff(self):
        return self.agl_takeoff == "激光辅助"

    @property
    def laser_landing(self):
        return self.agl_landing == "激光辅助"

    @property
    def active(self):
        return self.agl_mode == "启用" or self.laser_takeoff or self.laser_landing

    @property
    def takeoff_vz_max(self):
        return self.agl_vz_max if self.agl_takeoff_vz_max is None else self.agl_takeoff_vz_max

    def resolved_takeoff_max_m(self, height_m):
        if self.agl_takeoff_max_m is not None:
            return self.agl_takeoff_max_m
        return round(max(2.50, float(height_m) + self.agl_margin_m + 0.60), 3)

    def with_takeoff_defaults(self, height_m):
        if self.agl_takeoff_max_m is not None:
            return self
        return replace(self, agl_takeoff_max_m=self.resolved_takeoff_max_m(height_m))

    def takeoff_time_warning(self, height_m, reach_s, climb_budget_s):
        limit_s = climb_budget_s if self.takeoff_max_s is None else self.takeoff_max_s
        minimum_s = height_m / self.takeoff_vz_max + reach_s + 2.0
        if minimum_s >= limit_s:
            budget = "离地后爬升预算" if self.takeoff_max_s is None else "起飞总时限"
            return (f"受保护起飞限速可能无法在起飞时限内到位。"
                    f"目标升高 {height_m:g} m，爬升限速 {self.takeoff_vz_max:g} m/s，"
                    f"最低估算时间 {minimum_s:.2f} s，{budget} {limit_s:g} s。")
        return None

    # 兼容旧调用名
    takeoff_time_error = takeoff_time_warning

    def takeoff_fits_clearance(self, height_m, upper_m, *, baseline_m=0.0):
        target_with_margin = baseline_m + height_m + self.agl_margin_m
        return target_with_margin < min(upper_m, self.resolved_takeoff_max_m(height_m))

    def recovery(self):
        """返回恢复边界和修正目标，每对数值按下限、上限排列。"""
        low, high = self.lower, self.upper
        inner = self.agl_margin_m + self.agl_hysteresis_m
        low_edge = low + inner if low is not None else None
        high_edge = high - inner if high is not None else None
        inset = self.agl_hysteresis_m * 0.25
        low_target = low_edge + inset if low_edge is not None else None
        high_target = high_edge - inset if high_edge is not None else None
        if low_target is not None and high_target is not None:
            mid = 0.5 * (low + high)
            low_target = min(low_target, mid)
            high_target = max(high_target, mid)
        return (low_edge, high_edge), (low_target, high_target)

    def errors(self):
        errors = []
        if self.agl_mode == "启用" and self.lower is None and self.upper is None:
            errors.append("启用飞行净空保护时，请至少打开一侧净空限值")
        if self.lower is not None and self.upper is not None:
            gap = 2 * (self.agl_margin_m + self.agl_hysteresis_m)
            if self.upper - self.lower <= gap:
                errors.append(f"飞行净空上限须比下限高出超过 {gap:g} m，以容纳制动和恢复余量")
        if self.agl_hold_s <= self.agl_stable_s + self.agl_trigger_s:
            errors.append("保护保持超时须大于稳定窗口与触发时间之和")
        return errors


def _choice(key, label, choices):
    return dict(key=key, label=label, type="choice", unit="", choices=choices)


def _number(key, label, unit, lo, hi, adv=False):
    return dict(key=key, label=label, type="float", unit=unit, min=lo, max=hi, adv=adv)


HEIGHT_KNOBS = [
    _choice("agl_mode", "飞行净空保护", ["关闭", "只记录", "启用"]),
    _choice("agl_min_enable", "飞行净空下限", ["关闭", "启用"]),
    dict(_number("agl_min_m", "最低净空", "m", 0.05, 15.0),
         warn_lo=(0.15, "低于建议最低净空 0.15 m，请核对近距盲区与地效"),
         warn_hi=(10.0, "超过建议最低净空 10.0 m")),
    _choice("agl_max_enable", "飞行净空上限", ["关闭", "启用"]),
    dict(_number("agl_max_m", "最高净空", "m", 0.20, 20.0),
         warn_hi=(12.0, "超过 TFmini Plus 12.0 m 标称量程")),
    dict(_choice("agl_takeoff", "起飞高度参照", ["局部 Z", "激光辅助"]),
         help="局部 Z 是 PX4 估算的竖直位置。激光辅助使用下视测距提供的离地高度。"),
    dict(_choice("agl_landing", "降落高度参照", ["局部 Z", "激光辅助"]),
         help="局部 Z 是 PX4 估算的竖直位置。激光辅助使用下视测距提供的离地高度。"),
    _choice("agl_px4_height_source", "预期 PX4 主高度源", ["任一非测距", *PX4_HEIGHT_SOURCES]),
    dict(_number("agl_takeoff_max_m", "起飞净空上限", "m", 0.20, 20.0),
         warn_hi=(12.0, "超过 TFmini Plus 12.0 m 标称量程"),
         help="受保护起飞的离地高度上限。留空时自动按起飞高度 + 制动余量 + 0.6 m（最低 2.5 m）推导。"),
    dict(_number("agl_land_handoff_m", "降落交接净空", "m", 0.10, 3.0),
         warn_lo=(0.20, "低于建议降落交接净空 0.20 m"),
         warn_hi=(1.50, "高于建议降落交接净空 1.50 m")),
    _number("agl_margin_m", "制动余量", "m", 0.05, 1.50, True),
    _number("agl_trigger_s", "保护触发持续时间", "s", 0.0, 2.0, True),
    _number("agl_hysteresis_m", "恢复回差", "m", 0.02, 1.0, True),
    _number("agl_stable_s", "恢复稳定窗口", "s", 0.10, 5.0, True),
    dict(_number("agl_hold_s", "保护保持超时", "s", 0.5, 60.0, True),
         warn_hi=(20.0, "超过建议保护保持超时 20 s")),
    dict(_number("agl_vz_max", "降落与净空修正垂直限速", "m/s", 0.05, 2.0, True),
         warn_lo=(0.15, "低于建议垂直限速 0.15 m/s，可能导致爬升或降落过慢"),
         warn_hi=(0.60, "超过建议垂直限速 0.60 m/s，请核对降落与净空修正制动空间"),
         help="受保护起飞未单独配置爬升限速时，也使用此值。"),
    dict(_number("agl_takeoff_vz_max", "受保护起飞爬升限速", "m/s", 0.05, 3.0),
         warn_lo=(0.15, "低于建议起飞爬升限速 0.15 m/s，可能导致起飞过慢或超时"),
         warn_hi=(0.60, "超过原共用垂直限速上限 0.60 m/s，请核对装机爬升能力和制动空间"),
         help="只限制受保护起飞的上升速度。留空沿用原垂直限速。"),
]
for knob in HEIGHT_KNOBS:
    default = getattr(HeightConfig(), knob["key"])
    knob.update(group="离地高度保护", default=default)
    knob.setdefault("help", f"默认 {default}")
