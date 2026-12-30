# -*- coding: utf-8 -*-
"""分阶段的离地保护策略。只处理观测和决策，可脱离 ROS 回放。"""

from dataclasses import dataclass, replace
from math import hypot, sqrt
from typing import Optional, Tuple

from vb09.perception.ground_clearance import range_in_window_m


OBSERVE_SEGMENTS = frozenset(("commit", "dash", "brake"))
_LIFTOFF_CONFIRM_S = 0.15
_TAKEOFF_DISAGREEMENT_S = 0.20
_TAKEOFF_RANGE_PROGRESS_M = 0.05
_STABLE_RANGE_M = 0.08


@dataclass(frozen=True)
class VisualHeight:
    """原始视觉源的世界系 Z，仅用同一连续段的增量复核回波。"""
    stamp_s: float
    z: float
    epoch: int


VinsHeight = VisualHeight  # 兼容旧回放导入


@dataclass(frozen=True)
class Estimate:
    position: Tuple[float, float, float]
    velocity: Tuple[float, float, float]
    yaw: float
    tilt_deg: float
    valid: bool
    reset_count: int
    vins: Optional[VisualHeight] = None  # 保留旧回放的构造、dataclasses.replace 关键字

    @property
    def visual(self):
        return self.vins

    @property
    def settled(self):
        vx, vy, vz = self.velocity
        return hypot(vx, vy) <= 0.35 and abs(vz) <= 0.15 and self.tilt_deg <= 15.0


@dataclass(frozen=True)
class Decision:
    state: str = "idle"
    reason: str = "inactive"
    vz: Optional[float] = None
    blocks_mission: bool = False


class HeightPolicy:
    def __init__(self, config, takeoff_h, takeoff_tolerance, takeoff_dwell, takeoff_timeout=None,
                 *, takeoff_liftoff_dz=0.10, takeoff_climb_timeout=None):
        self.config = config
        self.takeoff_h = takeoff_h
        self.takeoff_tolerance = min(takeoff_tolerance, 0.12)
        self.takeoff_dwell = takeoff_dwell
        self.takeoff_timeout = takeoff_timeout
        # 离地后爬升段的独立预算；None 时退回 takeoff_timeout（老调用方行为不变）。
        self.takeoff_climb_timeout = takeoff_climb_timeout
        self.takeoff_liftoff_dz = takeoff_liftoff_dz
        self.decision = Decision()
        self.baseline = None
        self.takeoff_z = None
        self.reset_count = 0
        self._stable = None
        self._violation = None
        self._holding = None
        self._rearm = None
        self._stage = None
        self._assist_reference = None
        self._correction = None
        self._takeoff_progress = None
        self._ground_slant_limits = None
        self._bootstrap = None
        self._takeoff_start = None
        self._liftoff_sample = None
        self._lifted_at = None
        self._takeoff_disagreement_since = None
        self.motion_fault_details = None
        self._recheck_stamp = self._recheck_good = None
        self.takeoff_sample = None
        self.takeoff_comparison = self._takeoff_pair = None
        self._sensor_floor = None
        self._sensor_slant_min = None

    def initialize(self, estimate, baseline, *, ground_slant_limits=None, bootstrap=None,
                   sensor_floor=None, sensor_slant_min=None):
        self.reset_count = estimate.reset_count
        self.baseline = baseline
        self._ground_slant_limits = ground_slant_limits
        self._bootstrap = bootstrap
        self._sensor_floor = sensor_floor
        self._sensor_slant_min = sensor_slant_min

    @property
    def bootstrap_pending(self):
        return self._bootstrap is not None

    @property
    def takeoff_lifted(self):
        return self._lifted_at is not None

    @property
    def liftoff_timeout_s(self):
        base = self.takeoff_timeout
        if base is None:
            return None
        c = self.config
        wait = base
        if c.takeoff_vz_max < 0.15:
            slow_wait = 6.0 + max(self.takeoff_liftoff_dz, 0.15) / max(c.takeoff_vz_max, 0.05) + 3.0
            wait = max(wait, slow_wait)
        if c.takeoff_max_s is not None and c.takeoff_max_s > base and base >= 10.0:
            wait = max(wait, min(c.takeoff_max_s, 0.5 * c.takeoff_max_s))
        return wait

    def fault(self, reason):
        if self.decision.state != "fault":
            self.decision = Decision("fault", reason, 0.0, True)
        return self.decision

    def restart(self):
        if self.decision.state != "ready":
            return False
        self._holding = self._violation = self._stable = self._correction = None
        self.decision = Decision("ready_local_z", "fresh_mission_target")
        return True

    def _window(self, now, obs, value, eligible, seconds, tolerance=_STABLE_RANGE_M):
        if not eligible:
            self._stable = None
            return False
        if (self._stable is None or abs(value - self._stable[1]) > tolerance
                or obs.stamp_s < self._stable[2]):
            self._stable = (now, value, obs.stamp_s)
        started, _, stamp = self._stable
        return now - started >= seconds and obs.stamp_s - stamp >= seconds * 0.8

    def update(self, now, phase, segment, obs, estimate, reference=None, *, range_wait=False):
        if self.decision.state == "fault":
            return self.decision
        c = self.config
        stage = (phase, segment in OBSERVE_SEGMENTS)
        if stage != self._stage:
            prev_phase = self._stage[0] if self._stage is not None else None
            if phase == "gate" and self._stage == ("gate", True):
                self._rearm = now
            if prev_phase == "gate" and phase != "gate":
                self._holding = self._rearm = None
            self._stage = stage
            self._stable = self._violation = self._assist_reference = self._correction = None
            self._takeoff_progress = None
            if phase == "takeoff":
                self._liftoff_sample = self._lifted_at = self._takeoff_disagreement_since = None
                self.takeoff_comparison = self._takeoff_pair = None
                self._recheck_stamp = self._recheck_good = None

        reset_guarded = (
            (phase in ("takeoff", "descend") and c.active)
            or (phase == "gate" and c.agl_mode == "启用" and (not stage[1] or self._holding is not None))
        )
        if reset_guarded and estimate.reset_count != self.reset_count:
            return self.fault("suspected_local_reset")

        if phase == "takeoff" and c.active:
            self.decision = self._takeoff(now, obs, estimate, reference)
        elif phase == "descend" and c.active:
            if not estimate.valid:
                return self.fault("estimate_invalid")
            self.decision = (self._land(now, obs, estimate) if c.laser_landing
                             else Decision("local_z", "local_z_descent"))
        elif phase == "gate" and c.agl_mode != "关闭":
            decision = self._cruise(now, obs, estimate, stage[1], range_wait=range_wait)
            self.decision = decision if c.agl_mode == "启用" else replace(
                decision, vz=None, blocks_mission=False)
        else:
            self.decision = Decision("local_z", "phase_exempt")
        return self.decision

    def _takeoff(self, now, obs, estimate, reference):
        c = self.config
        if not estimate.valid:
            return self.fault("estimate_invalid")
        if self.decision.state == "takeoff_reached":
            return self.decision
        boot = self._bootstrap
        source = reference if boot is not None else obs
        if source is None or not source.valid:
            reason = source.reason if source is not None else "no_bootstrap_reference"
            return self.fault("range_" + reason)
        height = source.clearance_m
        z = estimate.position[2]
        upward = max(0.0, estimate.velocity[2])
        takeoff_max = c.resolved_takeoff_max_m(self.takeoff_h)
        if height + upward ** 2 >= takeoff_max - c.agl_margin_m:
            return self.fault("takeoff_upper_limit")

        if self._assist_reference is None:
            ground_slant = self._ground_slant_limits
            if (self.baseline is None or abs(height - self.baseline) > 0.08
                    or (boot is None and ground_slant is not None
                        and not range_in_window_m(obs.slant_m, *ground_slant))):
                return self.fault("takeoff_baseline_changed")
            self._assist_reference = (z, self.baseline)
            # 有独立近距参考时也从地面开始计增量，不能在主光束接入时重新取零点。
            if c.laser_takeoff and self.takeoff_sample is not None:
                self._takeoff_pair = (source.stamp_s, *self.takeoff_sample(source.stamp_s))
            self._takeoff_start = now
        elapsed = now - self._takeoff_start
        # 两段独立计时：等待离地用 liftoff_timeout_s（按低限速/显式总时限弹性放宽），
        # 离地后的爬升段用按可达爬升率推导的 takeoff_climb_timeout（未提供时退回同一个值）。
        climb_budget = (self.takeoff_climb_timeout if self.takeoff_climb_timeout is not None
                        else self.takeoff_timeout)
        liftoff_limit = self.liftoff_timeout_s
        if liftoff_limit is not None and self._lifted_at is None and elapsed >= liftoff_limit:
            return self.fault("takeoff_no_liftoff")
        if c.takeoff_max_s is not None:
            if elapsed >= c.takeoff_max_s:
                return self.fault("takeoff_total_timeout")
        elif climb_budget is not None and self._lifted_at is not None and now - self._lifted_at >= climb_budget:
            return self.fault("protected_takeoff_timeout")
        start_z, start_height = self._assist_reference

        self._check_liftoff(now, source, start_height)
        if boot is not None:
            if elapsed >= boot.timeout_s:
                return self.fault("takeoff_range_acquire_timeout")
            if height + upward ** 2 >= boot.max_clearance_m:
                return self.fault("takeoff_bootstrap_ceiling")
            fault = self._motion_fault(1, z, height, independent_range=True)
            if fault is not None:
                return self.fault(fault)
            # 两路须同时有效。独立参考先证明已越过主测距的装机近端，再校验主测距。
            aligned = obs.valid and obs.beam_down_cos is not None and abs(obs.stamp_s - source.stamp_s) <= 0.05
            agreement = obs.clearance_m - height if aligned else 0.0
            # 用参考净空与主光束的投影反推实际斜距下界，防止盲区稳定假值提前接入。
            slant_lower = obs.slant_m - (agreement + boot.agreement_m) / obs.beam_down_cos if aligned else 0.0
            eligible = (aligned and height - boot.agreement_m > self._sensor_floor
                        and slant_lower >= self._sensor_slant_min
                        and abs(agreement) <= boot.agreement_m and hypot(*estimate.velocity[:2]) <= 0.35)
            pair = replace(source, stamp_s=min(source.stamp_s, obs.stamp_s)) if aligned else source
            if not self._window(now, pair, agreement, eligible, c.agl_stable_s, tolerance=boot.agreement_m):
                if self._check_reversal(now, 1, z, height):
                    return self.fault("height_motion_reversed")
                if self._range_stalled(now, height, estimate.velocity[2], boot.max_vz_mps):
                    return self.fault("takeoff_range_stalled")
                return Decision("takeoff_bootstrap", "waiting_for_verified_range", boot.max_vz_mps)
            self._bootstrap = self._stable = self._correction = self._takeoff_progress = None
            height = obs.clearance_m
            if height + upward ** 2 >= takeoff_max - c.agl_margin_m:
                return self.fault("takeoff_upper_limit")

        check_z = z
        if c.laser_takeoff and self._takeoff_pair is not None and boot is None:
            check_z = self._takeoff_check_z(obs, z, start_z, height - start_height)
        fault = self._motion_fault(1, check_z, height, now=now if c.laser_takeoff and self.takeoff_lifted else None)
        if fault is not None:
            return self.fault(fault)
        if self._takeoff_disagreement_since is not None:
            self._recheck_stamp = max(self._recheck_stamp or obs.stamp_s, obs.stamp_s)
            self._recheck_good = None
        elif self._recheck_stamp is not None:
            # 单帧回窗或同一帧重复发布均不足以重新给油。保持原分歧保护的独立计时。
            if not estimate.settled:
                self._recheck_good = None
            elif obs.stamp_s > self._recheck_stamp:
                self._recheck_stamp = obs.stamp_s
                if self._recheck_good is None or abs(height - self._recheck_good) > _STABLE_RANGE_M:
                    self._recheck_good = height
                else:
                    self._recheck_stamp = self._recheck_good = None
        error = self.takeoff_h - ((height - start_height) if c.laser_takeoff else (z - start_z))
        if self._window(now, obs, height,
                        self.takeoff_lifted and self._recheck_stamp is None
                        and abs(error) <= self.takeoff_tolerance and estimate.settled,
                        self.takeoff_dwell):
            self.takeoff_z = z
            return Decision("takeoff_reached", "target_reached", 0.0)
        if error < -2 * self.takeoff_tolerance:
            return self.fault("takeoff_overshoot")
        vz = max(-min(0.20, c.agl_vz_max), min(c.takeoff_vz_max, 2.0 * error))
        # 原有反向与卡死保护按爬升需求判定，避免减速至零时清空证据。
        if self._check_reversal(now, 1 if vz > 0.0 else 0, z, height):
            return self.fault("height_motion_reversed")
        if self._range_stalled(now, height, estimate.velocity[2], vz):
            return self.fault("takeoff_range_stalled")
        braking = False
        if c.laser_takeoff and vz > 0.0:
            # 沿用上面的制动距离 v² 和原比例控制所需距离 v/2。
            # 先扣除测距滞后期间已经上升的距离，再解 v² + v/2 <= 剩余距离。
            # 硬保护仍使用实际速度，绝不用减速后的指令替代。
            room = min(error, takeoff_max - c.agl_margin_m - height)
            remaining = max(0.0, room - upward * max(0.0, obs.age_s or 0.0))
            approach = sqrt(remaining + 0.25 ** 2) - 0.25
            braking = approach < vz
            vz = min(vz, approach)
        state = "laser_takeoff" if c.laser_takeoff else "local_z_takeoff"
        if self._recheck_stamp is not None:
            return Decision("laser_takeoff", "checking_height_motion", 0.0)
        reason = "waiting_for_liftoff" if not self.takeoff_lifted else ("rising" if vz >= 0.0 else "settling")
        if braking and self.takeoff_lifted:
            reason = "braking"
        return Decision(state, reason, vz)

    def _check_liftoff(self, now, obs, baseline):
        if self.takeoff_lifted:
            return
        if obs.clearance_m - baseline < self.takeoff_liftoff_dz:
            self._liftoff_sample = None
        elif self._liftoff_sample is None or obs.stamp_s < self._liftoff_sample[1]:
            self._liftoff_sample = (now, obs.stamp_s)
        else:
            since, stamp = self._liftoff_sample
            if now - since >= _LIFTOFF_CONFIRM_S and obs.stamp_s - stamp >= _LIFTOFF_CONFIRM_S:
                self._lifted_at = now

    @staticmethod
    def _motion_tolerance(dz, dh):
        return max(0.25, 0.20 * max(abs(dz), abs(dh)))

    def _takeoff_check_z(self, obs, z, start_z, dh):
        # 只校对运动增量。制动、反向、停稳和交接仍读取最新估计。
        local, vision, epoch = self.takeoff_sample(obs.stamp_s)
        origin, local0, vision0, first_epoch = self._takeoff_pair
        if (local0 is None or vision0 is None) and first_epoch == epoch:
            # 首帧测距可能先于同刻位姿抵达，只允许回填同一时间点。
            ref_z, ref_visual, ref_epoch = self.takeoff_sample(origin)
            if ref_epoch == first_epoch:
                local0 = local0 if local0 is not None else ref_z
                vision0 = vision0 if vision0 is not None else ref_visual
                self._takeoff_pair = (origin, local0, vision0, first_epoch)
        paired = visual = None
        if epoch == first_epoch and obs.stamp_s is not None and origin is not None and obs.stamp_s >= origin:
            if local is not None and local0 is not None:
                paired = local - local0
            if vision is not None and vision0 is not None:
                visual = vision - vision0
        raw = z - start_z
        limit = self._motion_tolerance(raw, dh)
        # 只有两路同刻增量均支持激光时，才允许解释一般性的时间错位。
        # 不得掩盖原先的立刻触发、反向运动或未确认离地时的分歧。
        use_pair = (self.takeoff_lifted and paired is not None and raw >= -.10
                    and abs(raw - dh) < 2. * limit
                    and (abs(raw - dh) <= limit or
                         (visual is not None and visual >= -.10
                          and abs(visual - dh) <= self._motion_tolerance(visual, dh)
                          and abs(visual - paired) <= self._motion_tolerance(visual, paired))))
        self.takeoff_comparison = dict(stamp_s=obs.stamp_s, latest_dz_m=raw, paired_dz_m=paired,
                                       visual_dz_m=visual, range_dh_m=dh, used_pair=use_pair,
                                       vins_dz_m=visual)  # 旧日志读取器
        return start_z + paired if use_pair else z

    def _motion_fault(self, direction, z, height, *, now=None, independent_range=False):
        start_z, start_height = self._assist_reference
        dz, dh = z - start_z, height - start_height
        disagreement = abs(dz - dh)
        tolerance = self._motion_tolerance(dz, dh)
        over_limit_s = None
        reason = "height_motion_disagrees"
        if direction * dz < -0.10 or direction * dh < (-0.10 if direction > 0 else -0.15):
            reason = "height_motion_reversed"
            trigger = "reversed"
        elif disagreement <= tolerance:
            self._takeoff_disagreement_since = None
            return None
        elif now is None:
            trigger = "single_sample"
        elif disagreement >= 2.0 * tolerance:
            trigger = "immediate"
            tolerance *= 2.0
        else:
            if self._takeoff_disagreement_since is None:
                self._takeoff_disagreement_since = now
            over_limit_s = now - self._takeoff_disagreement_since
            if over_limit_s < _TAKEOFF_DISAGREEMENT_S:
                return None
            trigger = "sustained"
        self.motion_fault_details = {
            "reason": reason, "trigger": trigger,
            "estimated_height_change_m": dz, "range_height_change_m": dh,
            "difference_m": disagreement, "limit_m": tolerance, "over_limit_s": over_limit_s,
            "independent_range": independent_range,
            "takeoff_lifted": self.takeoff_lifted if direction > 0 else None,
        }
        return reason

    def _range_stalled(self, now, height, measured_vz, command_vz):
        """PX4 已报告上升时，检测净空读数是否停在平台。"""
        if command_vz <= 0.0:
            self._takeoff_progress = None
            return False
        if self._takeoff_progress is None:
            self._takeoff_progress = (now, height, 0.0)
            return False
        last, start_height, travelled = self._takeoff_progress
        # 有实际测距进展后重新计量，避免把起飞初期的滞后累计到后续爬升。
        if self._bootstrap is None and height - start_height >= _TAKEOFF_RANGE_PROGRESS_M:
            self._takeoff_progress = (now, height, 0.0)
            return False
        travelled = max(0.0, travelled + measured_vz * min(max(now - last, 0.0), 0.2))
        self._takeoff_progress = (now, start_height, travelled)
        return travelled - (height - start_height) > max(0.15, self.config.agl_margin_m)

    def _land(self, now, obs, estimate):
        c = self.config
        if self.decision.state == "land_handoff":
            return self.decision
        if not obs.valid:
            if self._assist_reference is None and obs.reason == "above_calibrated_range":
                return Decision("land_handoff", "above_laser_range", 0.0)
            return self.fault("range_" + obs.reason)
        height, z = obs.clearance_m, estimate.position[2]
        if self._assist_reference is None:
            self._assist_reference = (z, height)
        fault = self._motion_fault(-1, z, height)
        if fault is not None:
            return self.fault(fault)

        remaining = height - c.agl_land_handoff_m
        near_ground = remaining <= 0.02
        if self._window(now, obs, height, near_ground and estimate.settled, 0.20, tolerance=0.05):
            return Decision("land_handoff", "near_ground", 0.0)
        descent = max(0.0, -estimate.velocity[2])
        if remaining <= 0.02 + descent ** 2:
            self._correction = None
            return Decision("land_settling", "confirming_near_ground", 0.0)
        vz = -min(c.agl_vz_max, max(0.08, remaining))
        if self._check_reversal(now, -1, z, height):
            return self.fault("height_motion_reversed")
        return Decision("laser_landing", "descending", vz)

    def _check_reversal(self, now, direction, z, height):
        if direction == 0:
            self._correction = None
            return False
        if self._correction is None or direction != self._correction[0]:
            self._correction = (direction, now, z, height)
            return False
        _, started, ref_z, ref_height = self._correction
        # 随同向运动推进参考极值，以便捕获爬升/下降中段的反向运动
        extreme = max if direction > 0 else min
        ref_z = extreme(ref_z, z)
        ref_height = height if height is None or ref_height is None else extreme(ref_height, height)
        self._correction = (direction, started, ref_z, ref_height)
        if now - started < 0.60:
            return False
        return (direction * (z - ref_z) < -0.10
                or (height is not None and direction * (height - ref_height) < -0.15))

    def _cruise(self, now, obs, estimate, excluded, *, range_wait=False):
        c = self.config
        running = c.agl_mode == "启用"
        if excluded and (self._holding is None or not running):
            if not running:
                self._holding = self._violation = self._stable = self._correction = None
            return Decision("observe", "commit_dash_brake")
        if c.lower is None and c.upper is None:
            return Decision("observe", "no_limits")
        if self._rearm is not None:
            ready = self._window(now, obs, obs.clearance_m, obs.valid and estimate.valid and estimate.settled,
                                 c.agl_stable_s)
            if not ready:
                if running and now - self._rearm >= c.agl_hold_s:
                    return self.fault("rearm_timeout")
                return Decision("rearming", "waiting_for_stable_range")
            self._rearm = self._stable = None
        if not obs.valid or not estimate.valid:
            reason = "range_" + obs.reason if not obs.valid else "estimate_invalid"
            if (running and range_wait and estimate.valid and not obs.valid
                    and self._holding is None and self._violation is None):
                return Decision("range_wait", reason)
            if running:
                return self.fault(reason)
            self._holding = self._violation = self._stable = self._correction = None
            return Decision("observe", reason)

        height = obs.clearance_m
        low, high = c.lower, c.upper
        vz = estimate.velocity[2]
        # 瞬时越界或直逼边界时立即制动。带内预警要求持续观测。
        predicted = height + vz * abs(vz)  # 0.5 m/s² 保守估算
        side = ("below_min" if low is not None and min(height, predicted) <= low + c.agl_margin_m
                else "above_max" if high is not None and max(height, predicted) >= high - c.agl_margin_m
                else None)
        if self._holding is None:
            if side is None:
                self._violation = None
                return Decision("local_z", "within_limits")
            if self._violation is None or self._violation[0] != side:
                self._violation = (side, now)
            breached = (low is not None and min(height, predicted) <= low
                        or high is not None and max(height, predicted) >= high)
            if not breached and now - self._violation[1] < c.agl_trigger_s:
                return Decision("pending", side)
            self._holding = (now, side)
            self._stable = None

        start, original_side = self._holding
        if now - start >= c.agl_hold_s:
            if running:
                return self.fault("hold_timeout")
            self._holding = self._violation = self._stable = self._correction = None
            return Decision("observe", "would_timeout")
        (low_edge, high_edge), (low_target, high_target) = c.recovery()
        if low_edge is not None and height <= low_edge:
            speed = min(c.agl_vz_max, max(0.05, 1.5 * (low_target - height)))
        elif high_edge is not None and height >= high_edge:
            speed = -min(c.agl_vz_max, max(0.05, 1.5 * (height - high_target)))
        else:
            speed = 0.0
        direction = 1 if speed > 0.0 else -1 if speed < 0.0 else 0
        # 横移尚未刹住时，净空可能因光斑扫过台阶而变化。此时用 Z 判定反向。
        height_for_reversal = height if hypot(*estimate.velocity[:2]) <= 0.35 and estimate.tilt_deg <= 15 else None
        if self._check_reversal(now, direction, estimate.position[2], height_for_reversal):
            if running:
                return self.fault("height_motion_reversed")
            self._holding = self._violation = self._stable = self._correction = None
            return Decision("observe", "height_motion_reversed")
        if self._window(now, obs, height, speed == 0.0 and estimate.settled, c.agl_stable_s):
            if running:
                return Decision("ready", original_side, 0.0, True)
            self._holding = self._violation = self._stable = None
            return Decision("observe", "would_resume")
        return Decision("holding", original_side, speed, True)
