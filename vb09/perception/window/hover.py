"""单窗到位后的低速视觉修正。每次确认仅创建一个实例。"""
from math import exp

import numpy as np

from .guidance import _axes, _limit, _same_plane, _wrap, _yaw


def landmark_hold(landmark, pose, guidance):
    """仅在到位、锁内、已通过本拍刹停检查时处理缺测。无投票或更新参照的副作用。"""
    cfg = landmark.settings
    if (not guidance.docked or not guidance.lock_valid(pose["t"]) or landmark.fixed is None
            or not landmark.trusted(cfg.hover_prediction_s) or np.linalg.norm(pose["v"]) > .20):
        return None
    stamp, center, normal = landmark.reference
    if (not _same_plane(center, normal, *guidance.lock[1:])
            or not _same_plane(center, normal, *landmark.fixed[1:])
            or not _same_plane(*guidance.lock[1:], *landmark.fixed[1:])
            or abs(_wrap(_yaw(-normal) - pose["yaw"])) > 3.):
        return None
    delta = center - pose["p"]
    if abs(float(-delta @ normal) - cfg.target_m) > .15:
        return None
    # 在最近实测窗面的切平面上重算，不能重复上一条指令或修正前后和偏航。
    right = _axes(_yaw(-normal))[1]
    axes = np.array([right, np.cross(right, normal)])
    errors = axes @ delta
    # 停靠目标与窗心同高。用法向倾角投影整个前向距离会在缺图时制造假高差。
    # 只用世界竖直误差决定是否修高，速度仍投在玻璃切平面上。
    errors[1] = delta[1]
    if np.max(abs(errors)) > .15 or np.max(abs(errors)) <= cfg.hover_offset_m:
        return None
    desired = np.where(abs(errors) > cfg.hover_offset_m, errors, 0.) @ axes
    speed = min(cfg.hover_prediction_mps, cfg.hover_speed_mps, cfg.max_speed_mps)
    velocity = _limit(desired, speed)
    # 与更新过的运动锁有分歧时，不能沿它的法向接近；保留刹停余量。
    _, c, n = guidance.lock
    if (velocity @ n < -1.e-9 or guidance._clearance(c - pose["p"], n, velocity,
                                                     pose["dt"], .15, 3.)[3] <= .05):
        return None
    return dict(stage="maintain", reason="landmark_hold", v=velocity.tolist(), yaw_rate=0.,
                arrived=False, anchor_seq=landmark.source_seq, anchor_t=stamp,
                anchor_age_s=landmark.age, anchor_normal=normal.tolist())


class WindowHover:
    """仅处理新图的前后、左右、上下和偏航修正。短时保持不改动滤波器。"""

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
