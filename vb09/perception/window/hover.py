"""单窗到位后的低速视觉修正。每次确认仅创建一个实例。"""
from math import exp

import numpy as np

from .guidance import _limit


class WindowHover:
    """在窗面坐标系分别判断前后、左右、上下和偏航，缺图时宿主直接停车。"""

    def __init__(self, settings):
        self.band = np.array([settings.hover_depth_m, settings.hover_offset_m,
                              settings.hover_offset_m, settings.hover_yaw_deg])
        self.speed = min(settings.max_speed_mps, settings.hover_speed_mps)
        self.rate = min(settings.max_yaw_dps, settings.hover_yaw_dps)
        self.active = np.zeros(4, dtype=bool)
        self.reset()

    def reset(self):
        self.filtered = self.previous = self.last_t = None
        self.active.fill(False)

    def step(self, t, error, forward, right, max_close, verified):
        """只接收已用当前位姿补偿、通过同窗精解与制动余量检查的观测。"""
        error = np.asarray(error, dtype=float)
        if self.last_t is None or t - self.last_t > .65:
            self.filtered = error.copy()
            self.active.fill(False)
        else:
            self.filtered += (1. - exp(-(t - self.last_t) / .45)) * (error - self.filtered)
            # 两次新测量同向超限才启动。误差换向、进入半宽或滤波方向冲突即停。
            direction = np.sign(error)
            start = ((self.previous * direction > self.band) & (abs(error) > self.band)
                     & (self.filtered * direction > self.band))
            keep = ((abs(error) > .5 * self.band) & (self.filtered * direction > .5 * self.band)
                    & (self.previous * direction > 0.))
            self.active = start | (self.active & keep)
        self.last_t, self.previous = t, error
        along, lateral, up, turn = np.where(self.active, self.filtered, 0.)
        desired = along * forward + lateral * right
        desired[1] = up
        # max_close 已考虑当前到保护面的余量，按合速度再保守限幅。
        velocity = _limit(1.25 * desired, min(self.speed, max_close))
        yaw_rate = float(np.clip(1.6 * turn, -self.rate, self.rate))
        correcting = bool(self.active.any())
        reason = "hover_correct" if correcting else ("verified" if verified else "await_verification")
        return dict(stage="maintain", reason=reason, v=velocity.tolist(), yaw_rate=yaw_rate,
                    arrived=bool(verified and not correcting), hover_error=error.tolist(),
                    hover_filtered=self.filtered.tolist(), hover_axes=self.active.tolist())
