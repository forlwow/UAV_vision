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
    agl_takeoff: str = "沿用预设"
    agl_landing: str = "沿用预设"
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
    agl_primary: str = "关闭"
    agl_manual: str = "沿用预设"
    agl_patrol: str = "沿用预设"
    agl_dock: str = "沿用预设"
    agl_surface: str = "硬地"
    agl_recovery: str = "自动续飞"
    agl_wait_s: float = 3.0
    agl_reacquire_s: float = 0.50
    agl_loss: str = "请求 PX4 降落"
    agl_cruise_vz: float = 0.35

    def __post_init__(self):
        # 档案保留未填写项，派生配置和飞行日志记录逐段解析后的实际值。
        for stage in ("takeoff", "landing", "manual", "patrol", "dock"):
            key = "agl_" + stage
            if getattr(self, key) == "沿用预设":
                enabled = (self.agl_primary == "全局"
                           or stage == "patrol" and self.agl_primary in ("仅巡逻", "巡逻和停靠")
                           or stage == "dock" and self.agl_primary in ("仅停靠", "巡逻和停靠"))
                laser = "激光辅助" if stage in ("takeoff", "landing") else "激光定高"
                object.__setattr__(self, key, laser if enabled else "局部 Z")

    @classmethod
    def from_knobs(cls, knobs):
        return cls(**{f.name: knobs[f.name] for f in fields(cls) if f.name in knobs})

    def primary_for(self, stage):
        return getattr(self, "agl_" + stage, None) == "激光定高"

    @property
    def has_hold(self):
        return "激光定高" in (self.agl_manual, self.agl_patrol, self.agl_dock)

    @property
    def hold_summary(self):
        return f"手动 {self.agl_manual} / 巡逻 {self.agl_patrol} / 定点停靠 {self.agl_dock}"

    @property
    def recovery_summary(self):
        if self.agl_recovery == "直接处置":
            return f"连续失效 0.5 s 后{self.agl_loss}"
        return (f"局部 Z 等待 ≤ {self.agl_wait_s:g} s，稳定 {self.agl_reacquire_s:g} s 后"
                f"{self.agl_recovery}，气压漂移须经 VINS 复核并先回高，超时{self.agl_loss}")

    def for_mission(self, patrol, fixed_dock):
        return replace(self, agl_patrol=self.agl_patrol if patrol else "局部 Z",
                       agl_dock=self.agl_dock if fixed_dock else "局部 Z")

    def patrol_range_error(self, route, limits, baseline):
        if not route or not self.primary_for("patrol"):
            return None
        lo, hi = limits
        if self.agl_mode == "启用":
            if self.lower is not None:
                lo = max(lo, self.lower + self.agl_margin_m)
            if self.upper is not None:
                hi = min(hi, self.upper - self.agl_margin_m)
        for point in route["outbound"]:
            target = point["z_m"] + baseline
            if not lo < target < hi:
                return (f"航点 {point['id']} 激光目标净空 {target:.2f} m 超出可用范围 "
                        f"({lo:.2f}, {hi:.2f}) m，含静置净空 {baseline:.2f} m")
        return None

    @property
    def requires_range(self):
        return self.active or self.has_hold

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

    def manual_handoff_error(self, height_m, upper_m, baseline_m):
        """普通局部 Z 起飞后立即接入手动激光。受保护起飞已有独立的上限检查。"""
        if self.active or not self.primary_for("manual"):
            return None
        target = height_m + baseline_m
        if target + self.agl_margin_m >= upper_m:
            return (f"手动激光接管目标净空 {target:g} m（升高 {height_m:g} m 加静置净空 {baseline_m:g} m）"
                    f"与制动余量 {self.agl_margin_m:g} m 之和须低于装机净空上限 {upper_m:g} m")
        return None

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
        if self.has_hold and self.agl_recovery != "直接处置" and self.agl_wait_s <= self.agl_reacquire_s + .3:
            errors.append("断流等待上限须比恢复稳定时间多出 0.3 s 以上，用于制动和重新采样")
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
    dict(_choice("agl_primary", "激光主高度预设", ["关闭", "全局", "巡逻和停靠", "仅巡逻", "仅停靠"]),
         help="全局启用下方五段。各段单独指定的值优先。视觉抵近、移动跟随、冲刺和制动保持原控制。重新生成脚本后下次启动生效。"),
    dict(_choice("agl_takeoff", "起飞高度参照", ["局部 Z", "激光辅助"]),
         help="激光辅助按静置净空以上的升高量控制。起降不等待断流续飞。"),
    dict(_choice("agl_manual", "键盘手动与悬停", ["局部 Z", "激光定高"]),
         help="R / F 调节高度，松键保持。"),
    dict(_choice("agl_patrol", "巡逻高度参照", ["局部 Z", "激光定高"]),
         help="包含航段移动、旋转扫视和人工复核。"),
    dict(_choice("agl_dock", "定点停靠高度参照", ["局部 Z", "激光定高"]),
         help="仅在抵近后的定点悬停生效，移动跟随仍用视觉。"),
    dict(_choice("agl_landing", "降落高度参照", ["局部 Z", "激光辅助"]),
         help="正常下降可用激光，近地交给 PX4。L 请求紧急降落，冲刺中延后至制动结束。"),
    dict(_choice("agl_surface", "定高地面", ["硬地", "短草地"]),
         help="仅用于手动、巡逻和定点停靠。硬地 3 帧中值、1.5 cm 死区，短草地 5 帧中值、3 cm 死区。"),
    dict(_choice("agl_recovery", "激光断流恢复", ["自动续飞", "恢复后转手动", "直接处置"]),
         help="手动、巡逻和定点停靠时暂停并保持局部位置，恢复后按所选方式继续。直接处置保留原 0.5 s 故障时限。"),
    dict(_number("agl_wait_s", "断流等待上限", "s", 1., 5.),
         help="含重新采样与稳定确认。气压漂移通过复核后另给最多 7 s 修正高度，期间任务仍暂停。"),
    dict(_number("agl_reacquire_s", "恢复稳定时间", "s", .3, 1.5),
         help="激光与局部高度增量相差 15–60 cm 时，须是气压主高度且有连续 VINS 佐证。至少复核 0.5 s，再以不超过 0.15 m/s 恢复原净空。"),
    dict(_choice("agl_loss", "超时或定高故障", ["请求 PX4 降落", "转手动"]),
         help="转手动需键盘和有效定位，超时后禁止自动重启。独立保护故障优先降落。"),
    _number("agl_cruise_vz", "激光定高垂直限速", "m/s", 0.15, 0.60, True),
    _choice("agl_mode", "飞行净空保护", ["关闭", "只记录", "启用"]),
    _choice("agl_min_enable", "飞行净空下限", ["关闭", "启用"]),
    dict(_number("agl_min_m", "最低净空", "m", 0.05, 15.0),
         warn_lo=(0.15, "低于建议最低净空 0.15 m，请核对近距盲区与地效"),
         warn_hi=(10.0, "超过建议最低净空 10.0 m")),
    _choice("agl_max_enable", "飞行净空上限", ["关闭", "启用"]),
    dict(_number("agl_max_m", "最高净空", "m", 0.20, 20.0),
         warn_hi=(12.0, "超过 TFmini Plus 12.0 m 标称量程")),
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
    default = HeightConfig.__dataclass_fields__[knob["key"]].default
    knob.update(group="离地高度保护", default=default)
    knob.setdefault("help", f"默认 {default}")
