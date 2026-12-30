"""任务段的激光主高度外环和有时限的局部位置接管。ENU 向上为正。"""
from collections import deque
from math import exp, hypot, isfinite
from statistics import median

from vb09.flight import config as C


MAX_AGE = .10
RANGE_GAPS = ("stale_range", "no_range", "invalid_range", "weak_signal", "saturated")


def fresh_range(obs):
    stamp, h = obs.stamp_s, obs.clearance_m
    return (obs.valid and stamp is not None and h is not None and isfinite(stamp) and isfinite(h)
            and stamp > 0 and h > 0 and (obs.age_s is None or 0 <= obs.age_s <= MAX_AGE))


def _matched_visual(est, stamp):
    sample = est.visual
    if (sample is not None and isfinite(sample.z)
            and abs(sample.stamp_s - stamp) <= C.LaserRecovery.VISUAL_AGE_S):
        return sample
    return None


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
        self.barometric = False  # 仅由 PX4 参数预检查确认
        self.fault = None
        self.resumes = 0
        self.leave()

    def leave(self):
        self.ref = None
        self.arrival_closed = False
        self.window.clear()
        self.last_stamp = self.last_sample = self.last_good = None
        self.filtered = self.offset = self.last_median = self.datum = self.last_z = None
        self.motion = None
        self.target = self.error = None
        self.vz = 0.
        self.reason = "inactive"
        self.last_visual = None
        self._clear_pause()

    def _clear_pause(self):
        self.anchor = self.stable = None
        self.ready = False
        self.elapsed = 0.
        self.gap = self.restoring = False
        self.visual_disputed = False
        self.restore_started = self.verified = self.progress = None
        self.local_diff = self.visual_diff = None

    # 旧回放断言保留只读别名。
    @property
    def last_vins(self):
        return self.last_visual

    @property
    def vins_disputed(self):
        return self.visual_disputed

    def _deadline(self):
        if self.restore_started is None:
            return self.last_good + self.timeout
        # 只有首次复核合格才能进入修正。中途再断流时两项时限取先到者。
        end = self.restore_started + C.LaserRecovery.MAX_S
        return end if self.restoring else min(end, self.verified[0] + self.timeout)

    def snapshot(self):
        remaining = self.timeout if self.anchor is None else self._deadline() - self.last_good - self.elapsed
        return dict(stage=self.ref[0] if self.ref else None, target_m=self.target,
                    filtered_m=self.filtered, error_m=self.error, vz=self.vz, datum_z=self.datum,
                    reason=self.fault or self.reason, fault=self.fault, stamp_s=self.last_stamp,
                    paused=self.anchor is not None, ready=self.ready, resumes=self.resumes,
                    restoring=self.restoring, drift_recovery=self.restore_started is not None,
                    laser_minus_local_m=self.local_diff, laser_minus_visual_m=self.visual_diff,
                    wait_s=round(self.elapsed, 3), remaining_s=round(max(0., remaining), 3))

    def stop(self, reason):
        self.fault = self.fault or reason
        self.ready = False
        self.vz = 0.
        return self.vz

    def prepare_takeoff(self, now, policy, obs, est):
        """只在激光到高稳定期预填。到高后冻结证据，不因轮询或切段延长等待。"""
        if self.arrival_closed:
            return
        target = policy.baseline + policy.takeoff_h
        if self.ref is not None:
            # 发布比起飞轮询快。到高锁存后仍须拒绝这几拍里的反证，不能重新授权。
            if ((not obs.valid and obs.reason not in RANGE_GAPS)
                    or (obs.valid and (obs.stamp_s < self.last_stamp
                        or abs(obs.clearance_m - target) > policy.takeoff_tolerance
                        or not self._in_band(obs.clearance_m, obs.clearance_m, est.velocity[2])))):
                self.leave()
                self.arrival_closed = True
            elif not fresh_range(obs):
                self.gap = True
            elif obs.stamp_s > self.last_stamp:
                # 记录来帧时序防止反序或重复，仍冻结 last_good 和断流前的高度证据。
                if now - self.last_sample > MAX_AGE or obs.stamp_s - self.last_stamp > MAX_AGE:
                    self.gap = True
                self.last_stamp, self.last_sample = obs.stamp_s, now
            return
        if (not fresh_range(obs) or not est.settled or not policy.takeoff_lifted
                or abs(obs.clearance_m - target) > policy.takeoff_tolerance):
            self.leave()
            return
        stamp = obs.stamp_s
        if self.last_stamp is not None and (stamp < self.last_stamp or stamp - self.last_stamp > MAX_AGE
                                           or now - self.last_sample > MAX_AGE):
            self.leave()
        if stamp != self.last_stamp:
            self.last_stamp, self.last_sample = stamp, now
            self.window.append(obs.clearance_m)
            self.last_good = now - (obs.age_s or 0.)
            self.last_z, self.last_visual = est.position[2], _matched_visual(est, stamp)
        if (policy.takeoff_z is None or len(self.window) < self.window.maxlen
                or max(self.window) - min(self.window) > .10
                or not self._in_band(obs.clearance_m, obs.clearance_m, est.velocity[2])):
            return
        self.datum = policy.takeoff_z - policy.takeoff_h
        self.ref = ("manual", self.datum)
        self.offset = policy.baseline - self.datum
        self.filtered = self.last_median = median(self.window)
        self.target, self.error = target, target - self.filtered
        self.reason = "正常"

    def transfer(self, ref, baseline):
        """在净空保护判定之前移交，不重置回波时戳、暂停锚点和恢复时限。"""
        if self.ref is None or self.fault:
            return
        if self.ref[0] == "manual" and ref[0] == "check":
            self.ref, self.datum, self.offset = ref, ref[1], baseline - ref[1]
            self.motion, self.vz = None, 0.
            if self.anchor is None:
                # 只继承可信证据，不用旧的手动帧直接通过巡逻核高。
                self.window.clear()
                self.reason = "等待巡逻核高"
        elif self.ref == ("check", ref[1]) and ref[0] == "patrol":
            self.ref = ref

    def can_bridge(self, now, est, obs):
        """只对带内的短时回波丢失提供等待窗口。已触发的保护不走此路径。"""
        if (self.last_median is None or self.fault or not est.valid or now >= self._deadline()
                or self.config.agl_recovery == "直接处置"
                or obs.reason not in RANGE_GAPS):
            return False
        # 用两路增量及制动余量保守核对，不把外推高度用于定高。
        _, h, z = self.verified or (self.last_good, self.last_median, self.last_z)
        projected = h + (est.position[2] - z)
        return self._in_band(h, projected, est.velocity[2])

    def _in_band(self, h, projected, vz):
        braking = projected + vz * abs(vz)
        c = self.config
        return ((c.lower is None or min(h, projected, braking) > c.lower + c.agl_margin_m)
                and (c.upper is None or max(h, projected, braking) < c.upper - c.agl_margin_m))

    def _pause(self, now, est, reason):
        if self.anchor is None:
            # 只捕获一次，用局部坐标固定 XYZ 和航向。禁止逐拍跟着漂移重新设点。
            self.anchor = (*est.position, est.yaw)
        elif self.restoring:
            # 缓慢回高期间再丢失测距，锁住此刻的局部 Z，不能退回修正前的高度。
            x, y, _, yaw = self.anchor
            self.anchor = (x, y, est.position[2], yaw)
            self.restoring = False
            self.window.clear()
        self.elapsed = now - self.last_good
        self.stable = self.motion = None
        self.ready = False
        self.reason, self.vz = reason, 0.
        return 0.

    def _settled_at_anchor(self, est, vz_limit=.15):
        x, y = self.anchor[:2]
        return (hypot(*est.velocity[:2]) <= .35 and abs(est.velocity[2]) <= vz_limit
                and est.tilt_deg <= 15. and hypot(est.position[0] - x, est.position[1] - y) <= .25)

    def _reference(self, est, m, stamp):
        """只比较断流前后的增量。原始视觉不作为控制设定值，也不改写 PX4 原点。"""
        if self.last_median is None:
            return "local"
        dh = m - self.last_median
        self.local_diff = dh - (est.position[2] - self.last_z)
        self.visual_diff = None
        if self.barometric and self.gap and self.config.agl_recovery != "直接处置":
            before, after = self.last_visual, _matched_visual(est, stamp)
            if before and after and before.epoch == after.epoch and after.stamp_s > before.stamp_s:
                self.visual_diff = dh - (after.z - before.z)
                self.visual_disputed = abs(self.visual_diff) > C.LaserRecovery.VISUAL_ERROR_M
            # 一旦出现反证，即使随后视觉暂时缺测，也不能当作两路一致放行。
            if self.visual_disputed:
                return None
        if self.restore_started is None and abs(self.local_diff) <= .15:
            return "local"
        if (self.ref[0] != "check" and self.visual_diff is not None
                and abs(self.local_diff) <= C.LaserRecovery.DRIFT_MAX_M
                and abs(self.target - m) <= C.LaserRecovery.DRIFT_MAX_M + .05):
            return "visual"
        return None

    def _recover(self, now, est, m, stamp):
        if not self._settled_at_anchor(est):
            return self._pause(now, est, "等待停稳")
        ref = self._reference(est, m, stamp)
        if ref is None:
            if self.visual_disputed:
                return self._pause(now, est, "激光与视觉高度变化不一致")
            if self.barometric and self.gap and self.visual_diff is None:
                return self._pause(now, est, "高度分歧，缺少连续视觉复核")
            return self._pause(now, est, "激光与局部高度变化不一致")
        if max(self.window) - min(self.window) > .10:
            return self._pause(now, est, "回波波动过大")
        drift = ref == "visual"
        if (self.stable is None or abs(m - self.stable[2]) > .06 or self.stable[3] != ref
                or drift and abs(self.local_diff - self.stable[4]) > .06):
            self.stable = now, stamp, m, ref, self.local_diff
        start, first_stamp = self.stable[:2]
        required = self.config.agl_reacquire_s
        if drift:
            required = max(.50, required)
        verified = now - start >= required and stamp - first_stamp >= .8 * required
        if drift:
            self.ready = False
            self.reason = "视觉复核高度变化"
            if verified:
                if self.restore_started is None:
                    self.restore_started = now
                self.restoring = True
                self.verified = (now, m, est.position[2])
                self.stable = self.progress = None
                self.filtered, self.error = m, self.target - m
                self.reason = "缓慢恢复原高度"
            return 0.
        self.ready = verified
        self.reason = "等待任务恢复" if self.ready else "复核稳定回波"
        return 0.

    def _at_target(self, est, m):
        return (self._settled_at_anchor(est, .08)
                and abs(self.target - m) <= .05 and abs(self.vz) <= .01)

    def _restore(self, now, est, m, stamp):
        """保持原 XY 和航向。修正以原净空为目标，独立计时，直到停稳才放行任务。"""
        last, previous, _ = self.verified
        if not self._settled_at_anchor(est, .35):
            return self._pause(now, est, "修正中机体未稳")
        if (max(self.window) - min(self.window) > .10 or abs(m - previous) > .08
                or self._reference(est, m, stamp) != "visual"):
            return self._pause(now, est, "修正中高度复核未通过")
        self.verified = (now, m, est.position[2])
        dt = min(.05, max(0., now - last))
        self.filtered += (1. - exp(-dt / self.tau)) * (m - self.filtered)
        self.error = self.target - self.filtered
        distance = abs(self.target - m)
        if distance <= .05:
            self.progress = None
        elif self.progress is None or distance < self.progress[1] - .025:
            self.progress = (now, distance)
        elif distance > self.progress[1] + .10 or now - self.progress[0] >= 1.25:
            return self.stop("激光高度修正反向或无进展")
        cap = min(C.LaserRecovery.VZ_MAX, self.config.agl_cruise_vz)
        demand = max(-cap, min(cap, self.error)) if abs(self.error) > self.deadband else 0.
        step = dt * C.LaserRecovery.ACCEL
        self.vz = max(self.vz - step, min(self.vz + step, demand))
        if not self._at_target(est, m):
            self.stable = None
        elif self.stable is None:
            self.stable = (now, stamp)
        self.ready = (self.stable is not None and now - self.stable[0] >= .30
                      and stamp - self.stable[1] >= .24)
        self.reason = "等待任务恢复" if self.ready else "缓慢恢复原高度"
        return self.vz

    def resume(self, now, est, obs):
        """保持原离地目标与坐标基准，滤波器从恢复的实测值重启，速度从零限加速度接入。"""
        if (not self.ready or self.fault or self.anchor is None or not est.valid
                or now >= self._deadline()):
            return False
        # 任务轮询与发布线程不同步。最后一次检查后若又失去回波或停稳条件，须重新累计稳定时间。
        m = median(self.window)
        if fresh_range(obs) and obs.stamp_s < self.last_stamp:
            self.stop("测距时戳回退")
            return False
        if (not fresh_range(obs) or now - self.last_sample > MAX_AGE or obs.stamp_s - self.last_stamp > MAX_AGE
                or abs(obs.clearance_m - m) > .10 or not self._settled_at_anchor(est)
                or self._reference(est, m, obs.stamp_s) != ("visual" if self.restoring else "local")
                or self.restoring and not self._at_target(est, obs.clearance_m)):
            self.window.clear()
            self._pause(now, est, "恢复前复核未通过")
            return False
        self.filtered = self.last_median = m
        self.last_good, self.last_z = now, est.position[2]
        self.last_visual = _matched_visual(est, obs.stamp_s)
        self._clear_pause()
        self.vz = 0.
        self.resumes += 1
        self.reason = "正常"
        self.error = self.target - self.filtered
        return True

    def _range_stalled(self, now, m, measured_vz):
        """只在新回波上累计位移，保留原 0.12 m/s 持续 0.85 s 的高速判据。"""
        if not self.vz:
            self.motion = None
            return False
        direction = 1 if self.vz > 0 else -1
        if self.motion is None or self.motion[0] != direction:
            self.motion = direction, m, 0.
            return False
        _, initial, travel = self.motion
        if direction * (m - initial) >= .025:
            self.motion = direction, m, 0.
            return False
        # 低速也累计。按上一拍指令和实测速度中较小者限幅，速度抖动按符号抵消。
        # 反向回波不算进展。停发、换向、暂停和切段都会清空旧证据。
        rate = min(.12, abs(self.vz))
        dt = min(MAX_AGE, max(0., now - self.last_good))
        travel += max(-rate, min(rate, measured_vz)) * dt
        self.motion = direction, initial, travel
        return abs(travel) >= .12 * .85

    def update(self, now, ref, nominal_z, baseline, obs, est, limits):
        if self.fault:
            return 0.
        if ref != self.ref:
            self.leave()
            self.ref, self.last_good = ref, now
        if self.anchor is not None:
            self.elapsed = now - self.last_good
        if now >= self._deadline():
            if self.restore_started is not None:
                return self.stop("激光高度修正或再次复核超时")
            return self.stop("测距持续异常或断流")
        stamp, h = obs.stamp_s, obs.clearance_m
        if not fresh_range(obs):
            self.window.clear()
            if obs.reason in RANGE_GAPS or (obs.valid and obs.age_s is not None and obs.age_s > MAX_AGE):
                self.gap = True
            return self._pause(now, est, "测距不可用")
        if self.last_stamp is not None:
            if stamp < self.last_stamp:
                return self.stop("测距时戳回退")
            if ((self.gap and self.anchor is None) or now - self.last_sample > MAX_AGE
                    or stamp - self.last_stamp > MAX_AGE):
                self.window.clear()
                # 已因姿态无效、量程异常或单纯阶跃暂停时，不把重建测距窗当成新断流。
                if self.anchor is None:
                    self.gap = True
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
        if (self.last_median is None or ref[0] == "check") and max(self.window) - min(self.window) > .10:
            return self._pause(now, est, "初始回波不稳")
        if self.last_median is None:
            self.filtered = m
            self.offset = baseline - ref[1] if ref[1] is not None else m - est.position[2]
            self.datum = baseline - self.offset
        # 暂停后冻结断流前的任务高度，尤其不能追赶尚未执行的航段插值或按键。
        if self.anchor is None or self.last_median is None or ref[0] == "check":
            self.target = m if ref[0] == "check" else nominal_z + self.offset
        lo, hi = limits
        if not lo < self.target < hi:
            return self.stop("目标高度超出测距范围")
        if self.anchor is not None:
            if self.restoring:
                return self._restore(now, est, m, stamp)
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
        if self._range_stalled(now, m, est.velocity[2]):
            return self.stop("持续升降指令下测距无进展")
        self.filtered += (1. - exp(-dt / self.tau)) * (m - self.filtered)
        self.last_median, self.last_good, self.last_z = m, now, est.position[2]
        self.last_visual = _matched_visual(est, stamp)
        self.error = self.target - self.filtered
        cap = self.config.agl_cruise_vz
        demand = max(-cap, min(cap, 1.6 * self.error)) if abs(self.error) > self.deadband else 0.
        self.vz = max(self.vz - dt, min(self.vz + dt, demand)) if ref[0] != "check" else 0.
        self.reason = "正常"
        return self.vz
