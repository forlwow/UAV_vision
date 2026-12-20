"""任务段的激光主高度外环和有时限的局部位置接管。ENU 向上为正。"""
from collections import deque
from math import exp, hypot, isfinite
from statistics import median


MAX_AGE = .10


def _fresh(obs):
    stamp, h = obs.stamp_s, obs.clearance_m
    return (obs.valid and stamp is not None and h is not None and isfinite(stamp) and isfinite(h)
            and stamp > 0 and h > 0 and (obs.age_s is None or 0 <= obs.age_s <= MAX_AGE))


def matches_segment(stage, segment):
    if stage == "patrol":
        return segment in ("patrol_start", "patrol_transit", "patrol_scan", "patrol_review", "patrol_return")
    return (stage, segment) in (("check", "patrol_start"), ("manual", "manual"), ("dock", "hold"))


class LaserHold:
    """只由设定值发布器推进。任务线程在同一把锁内确认恢复，避免重放旧的运动指令。"""

    def __init__(self, config):
        self.config = config
        grass = config.agl_surface == "短草地"
        self.window = deque(maxlen=5 if grass else 3)
        self.tau, self.deadband = (.14, .03) if grass else (.08, .015)
        self.timeout = .50 if config.agl_recovery == "直接处置" else config.agl_wait_s
        self.fault = None
        self.resumes = 0
        self.leave()

    def leave(self):
        self.ref = None
        self.window.clear()
        self.last_stamp = self.last_sample = self.last_good = None
        self.filtered = self.offset = self.last_median = self.datum = self.last_z = None
        self.motion = None
        self.target = self.error = None
        self.vz = 0.
        self.reason = "inactive"
        self.anchor = self.stable = None
        self.ready = False
        self.elapsed = 0.

    def snapshot(self):
        return dict(stage=self.ref[0] if self.ref else None, target_m=self.target,
                    filtered_m=self.filtered, error_m=self.error, vz=self.vz, datum_z=self.datum,
                    reason=self.fault or self.reason, fault=self.fault, stamp_s=self.last_stamp,
                    paused=self.anchor is not None, ready=self.ready, resumes=self.resumes,
                    wait_s=round(self.elapsed, 3), remaining_s=round(max(0., self.timeout - self.elapsed), 3))

    def stop(self, reason):
        self.fault = self.fault or reason
        self.ready = False
        self.vz = 0.
        return self.vz

    def can_bridge(self, now, est, obs):
        """只对带内的短时回波丢失提供等待窗口。已触发的保护不走此路径。"""
        if (self.last_median is None or self.fault or not est.valid or now - self.last_good >= self.timeout
                or self.config.agl_recovery == "直接处置"
                or obs.reason not in ("stale_range", "no_range", "invalid_range", "weak_signal", "saturated")):
            return False
        # 用两路增量及制动余量保守核对，不把外推高度用于定高。
        h = self.last_median
        projected = h + (est.position[2] - self.last_z)
        vz = est.velocity[2]
        braking = projected + vz * abs(vz)
        c = self.config
        return ((c.lower is None or min(h, projected, braking) > c.lower + c.agl_margin_m)
                and (c.upper is None or max(h, projected, braking) < c.upper - c.agl_margin_m))

    def _pause(self, now, est, reason):
        if self.anchor is None:
            # 只捕获一次，用局部坐标固定 XYZ 和航向。禁止逐拍跟着漂移重新设点。
            self.anchor = (*est.position, est.yaw)
        self.elapsed = now - self.last_good
        self.stable = self.motion = None
        self.ready = False
        self.reason, self.vz = reason, 0.
        return 0.

    def _settled_at_anchor(self, est):
        x, y = self.anchor[:2]
        return est.settled and hypot(est.position[0] - x, est.position[1] - y) <= .25

    def _consistent(self, est, m):
        # 跨间断比较高度增量，不要求激光与局部 Z 的绝对零点相同。
        return self.last_median is None or abs((m - self.last_median) - (est.position[2] - self.last_z)) <= .15

    def _recover(self, now, est, m, stamp):
        if not self._settled_at_anchor(est):
            return self._pause(now, est, "等待停稳")
        if not self._consistent(est, m):
            return self._pause(now, est, "激光与局部高度变化不一致")
        if max(self.window) - min(self.window) > .10:
            return self._pause(now, est, "回波波动过大")
        if self.stable is None or abs(m - self.stable[2]) > .06:
            self.stable = now, stamp, m
        start, first_stamp, _ = self.stable
        required = self.config.agl_reacquire_s
        self.ready = now - start >= required and stamp - first_stamp >= .8 * required
        self.reason = "等待任务恢复" if self.ready else "复核稳定回波"
        return 0.

    def resume(self, now, est, obs):
        """保持原离地目标与坐标基准，滤波器从恢复的实测值重启，速度从零限加速度接入。"""
        if (not self.ready or self.fault or self.anchor is None or not est.valid
                or now - self.last_good >= self.timeout):
            return False
        # 任务轮询与发布线程不同步。最后一次检查后若又失去回波或停稳条件，须重新累计稳定时间。
        m = median(self.window)
        if _fresh(obs) and obs.stamp_s < self.last_stamp:
            self.stop("测距时戳回退")
            return False
        if (not _fresh(obs) or now - self.last_sample > MAX_AGE or obs.stamp_s - self.last_stamp > MAX_AGE
                or abs(obs.clearance_m - m) > .10 or not self._settled_at_anchor(est)
                or not self._consistent(est, m)):
            self.window.clear()
            self._pause(now, est, "恢复前复核未通过")
            return False
        self.filtered = self.last_median = m
        self.last_good, self.last_z = now, est.position[2]
        self.anchor = self.stable = None
        self.ready = False
        self.elapsed = self.vz = 0.
        self.resumes += 1
        self.reason = "正常"
        self.error = self.target - self.filtered
        return True

    def update(self, now, ref, nominal_z, baseline, obs, est, limits):
        if self.fault:
            return 0.
        if self.ref == ("check", ref[1]) and ref[0] == "patrol":
            self.ref = ref
        if ref != self.ref:
            self.leave()
            self.ref, self.last_good = ref, now
        if self.anchor is not None:
            self.elapsed = now - self.last_good
        if now - self.last_good >= self.timeout:
            return self.stop("测距持续异常或断流")
        stamp, h = obs.stamp_s, obs.clearance_m
        if not _fresh(obs):
            self.window.clear()
            return self._pause(now, est, "测距不可用")
        if self.last_stamp is not None:
            if stamp < self.last_stamp:
                return self.stop("测距时戳回退")
            if now - self.last_sample > MAX_AGE or stamp - self.last_stamp > MAX_AGE:
                self.window.clear()
                self._pause(now, est, "等待新回波")
            if stamp == self.last_stamp:
                return self.vz
        self.last_sample, self.last_stamp = now, stamp
        self.window.append(h)
        if len(self.window) < self.window.maxlen:
            self.reason, self.vz = "等待稳定回波", 0.
            return 0.
        m = median(self.window)
        dt = min(.05, max(0., now - self.last_good))
        if self.last_median is None:
            if max(self.window) - min(self.window) > .10:
                return self._pause(now, est, "初始回波不稳")
            self.filtered = m
            self.offset = baseline - ref[1] if ref[1] is not None else m - est.position[2]
            self.datum = baseline - self.offset
        self.target = m if ref[0] == "check" else nominal_z + self.offset
        lo, hi = limits
        if not lo < self.target < hi:
            return self.stop("目标高度超出测距范围")
        if self.anchor is not None:
            # 可选的旧处置方式仅允许在原 0.5 s 时限内快速重获，不接受新的高度台阶。
            if self.config.agl_recovery == "直接处置":
                if self.last_median is None or abs(m - self.last_median) <= .15:
                    self.ready, self.reason = True, "等待任务恢复"
                else:
                    return self._pause(now, est, "测距突变")
                return 0.
            return self._recover(now, est, m, stamp)
        if self.last_median is not None and abs(m - self.last_median) > .12 + abs(est.velocity[2]) * dt:
            self.window.clear()
            return self._pause(now, est, "测距突变")
        self.filtered += (1. - exp(-dt / self.tau)) * (m - self.filtered)
        self.last_median, self.last_good, self.last_z = m, now, est.position[2]
        self.error = self.target - self.filtered
        # 回波戳仍在增长但读数卡死时，不能持续向同一方向发速度。
        if abs(self.vz) < .12:
            self.motion = None
        elif self.motion is None or self.vz * self.motion[2] < 0:
            self.motion = now, m, self.vz
        else:
            start, initial, direction = self.motion
            if abs(m - initial) >= .025 or abs(est.velocity[2]) < .12:
                self.motion = now, m, direction
            elif now - start >= .85:
                return self.stop("持续升降指令下测距无进展")
        cap = self.config.agl_cruise_vz
        demand = max(-cap, min(cap, 1.6 * self.error)) if abs(self.error) > self.deadband else 0.
        self.vz = max(self.vz - dt, min(self.vz + dt, demand)) if ref[0] != "check" else 0.
        self.reason = "正常"
        return self.vz
