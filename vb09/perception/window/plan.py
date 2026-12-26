"""单窗观测计划。网页、同机观察台和独立回放包共用，不依赖飞控或视觉库。"""
from dataclasses import asdict, dataclass
import json
import math


@dataclass(frozen=True)
class WindowPlan:
    window_handoff: str = "自动"
    window_handoff_min: float = 10.
    window_handoff_max: float = 15.
    window_handoff_frames: int = 5
    window_stable_s: float = 0.
    dock_dist: float = 4.

    def __post_init__(self):
        if self.window_handoff not in ("自动", "手动"):
            raise ValueError("窗户交接方式须为自动或手动")
        for key, v in vars(self).items():
            if key != "window_handoff" and (type(v) not in (int, float) or not math.isfinite(v)):
                raise ValueError("%s 须为有限数值" % key)
        if not 1. <= self.dock_dist <= 20.:
            raise ValueError("窗户停靠垂距须在 1–20 m 内")
        if not self.dock_dist <= self.window_handoff_min < self.window_handoff_max:
            raise ValueError("窗户距离须满足 停靠垂距 ≤ 交接下限 < 交接上限")
        if self.window_stable_s < 0.:
            raise ValueError("交接稳定时间不能为负数")
        if self.window_handoff_frames < 2 or int(self.window_handoff_frames) != self.window_handoff_frames:
            raise ValueError("交接帧数须为至少 2 的整数")
        object.__setattr__(self, "window_handoff_frames", int(self.window_handoff_frames))

    @classmethod
    def from_profile(cls, knobs, dock_dist):
        return cls(dock_dist=dock_dist, **{k: knobs[k] for k in vars(cls())
                                          if k.startswith("window_") and k in knobs})

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.keys() != asdict(cls()).keys():
            raise ValueError("请使用完整的窗户计划 JSON，核对字段名")
        return cls(**data)

    def summary(self):
        return (f"窗户{self.window_handoff}交接 · 平面垂距 {self.window_handoff_min:g}–"
                f"{self.window_handoff_max:g} m · 连续 ≥{self.window_handoff_frames} 帧"
                f"且 ≥{self.window_stable_s:g} s · 停靠垂距 {self.dock_dist:g} m · 仅观测")
