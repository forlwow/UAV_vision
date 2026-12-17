"""任务段的激光主高度外环。ENU 向上为正，只输出竖直速度。"""
from collections import deque
from math import exp, isfinite
from statistics import median


def matches_segment(stage, segment):
    if stage == "patrol":
        return segment in ("patrol_start", "patrol_transit", "patrol_scan", "patrol_review", "patrol_return")
    return (stage, segment) in (("check", "patrol_start"), ("manual", "manual"), ("dock", "hold"))


class LaserHold:
    """每次进入有效阶段后独立建窗。局部 Z 只用于坐标交接与独立保护。"""

    def __init__(self, config):
        self.config = config
        grass = config.agl_surface == "短草地"
        self.window = deque(maxlen=5 if grass else 3)
        self.tau, self.deadband = (.14, .03) if grass else (.08, .015)
        self.fault = None
        self.leave()

    def leave(self):
        self.ref = None
        self.window.clear()
        self.last_stamp = self.last_sample = self.last_good = None
        self.filtered = self.offset = self.last_median = self.datum = None
        self.motion = None
        self.target = self.error = None
        self.vz = 0.
        self.reason = "inactive"

    def snapshot(self):
        return dict(stage=self.ref[0] if self.ref else None, target_m=self.target,
                    filtered_m=self.filtered, error_m=self.error, vz=self.vz, datum_z=self.datum,
                    reason=self.fault or self.reason, fault=self.fault, stamp_s=self.last_stamp)

    def stop(self, reason):
        self.fault = self.fault or reason
        self.vz = 0.
        return self.vz

    def update(self, now, ref, nominal_z, baseline, obs, est, limits):
        if self.fault:
            return 0.
        if self.ref == ("check", ref[1]) and ref[0] == "patrol":
            self.ref = ref
        if ref != self.ref:
            self.leave()
            self.ref, self.last_good = ref, now
        if now - self.last_good >= .50:
            return self.stop("测距持续异常或断流")
        if self.last_sample is not None and now - self.last_sample > .10:
            self.window.clear()
            self.reason, self.vz = "等待新回波", 0.
        stamp, h = obs.stamp_s, obs.clearance_m
        if (not obs.valid or stamp is None or h is None or not isfinite(stamp) or not isfinite(h)
                or stamp <= 0 or h <= 0 or (obs.age_s is not None and obs.age_s > .10)):
            self.window.clear()
            self.reason, self.vz = "测距不可用", 0.
            return 0.
        if self.last_stamp is not None:
            if stamp < self.last_stamp:
                return self.stop("测距时戳回退")
            if stamp == self.last_stamp:
                return self.vz
            if stamp - self.last_stamp > .10:
                self.window.clear()
        self.last_sample, self.last_stamp = now, stamp
        self.window.append(h)
        if len(self.window) < self.window.maxlen:
            self.reason, self.vz = "等待稳定回波", 0.
            return 0.
        m = median(self.window)
        dt = min(.05, max(0., now - self.last_good))
        if self.last_median is not None and abs(m - self.last_median) > .15:
            self.reason, self.vz = "测距突变", 0.
            return 0.
        if self.filtered is None:
            if max(self.window) - min(self.window) > .10:
                self.reason, self.vz = "初始回波不稳", 0.
                return 0.
            self.filtered = m
            # 航线以起飞面为基准。视觉停靠、重新进入手动时就地接住当前净空。
            self.offset = baseline - ref[1] if ref[1] is not None else m - est.position[2]
            self.datum = baseline - self.offset
        self.filtered += (1. - exp(-dt / self.tau)) * (m - self.filtered)
        self.last_median, self.last_good = m, now
        self.target = self.filtered if ref[0] == "check" else nominal_z + self.offset
        lo, hi = limits
        if not lo < self.target < hi:
            return self.stop("目标高度超出测距范围")
        self.error = self.target - self.filtered
        # 回波戳仍在增长但读数卡死时，不能持续向同一方向发速度。
        if abs(self.vz) < .12:
            self.motion = None
        elif self.motion is None or self.vz * self.motion[2] < 0:
            self.motion = now, m, self.vz
        else:
            start, initial, direction = self.motion
            # 已在抑制持续扰动时净空可能暂时保持不变。只有飞控也报告了实际运动，
            # 激光却长期没有可辨变化，才判为卡值。
            if abs(m - initial) >= .025 or abs(est.velocity[2]) < .12:
                self.motion = now, m, direction
            elif now - start >= .85:
                return self.stop("持续升降指令下测距无进展")
        cap = self.config.agl_cruise_vz
        demand = max(-cap, min(cap, 1.6 * self.error)) if abs(self.error) > self.deadband else 0.
        # 限制速度指令变化。巡逻启动时先采样核对 A 点，不向旧高度追赶。
        self.vz = max(self.vz - dt, min(self.vz + dt, demand)) if ref[0] != "check" else 0.
        self.reason = "正常"
        return self.vz
