# -*- coding: utf-8 -*-
"""分阶段的离地保护策略。只处理观测和决策，可脱离 ROS 回放。"""

from dataclasses import dataclass, replace
from math import hypot
from typing import Optional, Tuple


OBSERVE_SEGMENTS = frozenset(("commit", "dash", "brake"))


@dataclass(frozen=True)
class Estimate:
    position: Tuple[float, float, float]
    velocity: Tuple[float, float, float]
    yaw: float
    tilt_deg: float
    valid: bool
    reset_count: int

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
    def __init__(self, config, takeoff_h, takeoff_tolerance, takeoff_dwell):
        self.config = config
        self.takeoff_h = takeoff_h
        self.takeoff_tolerance = min(takeoff_tolerance, 0.12)
        self.takeoff_dwell = takeoff_dwell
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

    def initialize(self, estimate, baseline):
        self.reset_count = estimate.reset_count
        self.baseline = baseline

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

    def _window(self, now, obs, value, eligible, seconds, tolerance=0.08):
        if not eligible:
            self._stable = None
            return False
        if (self._stable is None or abs(value - self._stable[1]) > tolerance
                or obs.stamp_s < self._stable[2]):
            self._stable = (now, value, obs.stamp_s)
        started, _, stamp = self._stable
        return now - started >= seconds and obs.stamp_s - stamp >= seconds * 0.8

    def update(self, now, phase, segment, obs, estimate):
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

        reset_guarded = (
            (phase == "takeoff" and c.laser_takeoff)
            or (phase == "descend" and c.laser_landing)
            or (phase == "gate" and c.agl_mode == "启用" and (not stage[1] or self._holding is not None))
        )
        if reset_guarded and estimate.reset_count != self.reset_count:
            return self.fault("suspected_local_reset")

        if phase == "takeoff" and c.laser_takeoff:
            self.decision = self._assist(now, obs, estimate, takeoff=True)
        elif phase == "descend" and c.laser_landing:
            self.decision = self._assist(now, obs, estimate, takeoff=False)
        elif phase == "gate" and c.agl_mode != "关闭":
            decision = self._cruise(now, obs, estimate, stage[1])
            self.decision = decision if c.agl_mode == "启用" else replace(
                decision, vz=None, blocks_mission=False)
        else:
            self.decision = Decision("local_z", "phase_exempt")
        return self.decision

    def _assist(self, now, obs, estimate, *, takeoff):
        c = self.config
        if not estimate.valid:
            return self.fault("estimate_invalid")
        if self.decision.state == ("takeoff_reached" if takeoff else "land_handoff"):
            return self.decision
        if not obs.valid:
            return self.fault("range_" + obs.reason)
        height = obs.clearance_m
        z = estimate.position[2]
        if self._assist_reference is None:
            self._assist_reference = (z, height)
            if takeoff and (self.baseline is None or abs(height - self.baseline) > 0.08):
                return self.fault("takeoff_baseline_changed")
        start_z, start_height = self._assist_reference
        if (takeoff and (z < start_z - 0.10 or height < start_height - 0.10)
                or not takeoff and (z > start_z + 0.10 or height > start_height + 0.15)):
            return self.fault("height_motion_reversed")
        disagree_tol = max(0.25, 0.20 * max(abs(z - start_z), abs(height - start_height)))
        if abs((z - start_z) - (height - start_height)) > disagree_tol:
            return self.fault("height_motion_disagrees")

        if takeoff:
            if height >= c.agl_takeoff_max_m - c.agl_margin_m:
                return self.fault("takeoff_upper_limit")
            error = self.baseline + self.takeoff_h - height
            if self._window(now, obs, height, abs(error) <= self.takeoff_tolerance and estimate.settled,
                            self.takeoff_dwell):
                self.takeoff_z = z
                return Decision("takeoff_reached", "target_reached", 0.0)
            if error < -2 * self.takeoff_tolerance:
                return self.fault("takeoff_overshoot")
            vz = max(-min(0.20, c.agl_vz_max), min(c.agl_vz_max, 2.0 * error))
            if self._check_reversal(now, 1 if vz > 0.08 else 0, z, height):
                return self.fault("height_motion_reversed")
            return Decision("laser_takeoff", "rising" if vz >= 0.0 else "settling", vz)

        remaining = height - c.agl_land_handoff_m
        near_ground = remaining <= 0.02
        if self._window(now, obs, height, near_ground and estimate.settled, 0.20, tolerance=0.05):
            return Decision("land_handoff", "near_ground", 0.0)
        if near_ground:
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
        if direction > 0:
            ref_z = max(ref_z, z)
            ref_height = max(ref_height, height)
        else:
            ref_z = min(ref_z, z)
            ref_height = min(ref_height, height)
        self._correction = (direction, started, ref_z, ref_height)
        if now - started < 0.60:
            return False
        return (direction * (z - ref_z) < -0.10
                or direction * (height - ref_height) < -0.15)

    def _cruise(self, now, obs, estimate, excluded):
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
        inner = c.agl_margin_m + c.agl_hysteresis_m
        inset = c.agl_hysteresis_m * 0.25
        low_target = low + inner + inset if low is not None else None
        high_target = high - inner - inset if high is not None else None
        if low_target is not None and high_target is not None:
            mid = 0.5 * (low + high)
            low_target = min(low_target, mid)
            high_target = max(high_target, mid)
        if low is not None and height <= low + inner:
            speed = min(c.agl_vz_max, max(0.05, 1.5 * (low_target - height)))
        elif high is not None and height >= high - inner:
            speed = -min(c.agl_vz_max, max(0.05, 1.5 * (height - high_target)))
        else:
            speed = 0.0
        direction = 1 if speed > 0.08 else -1 if speed < -0.08 else 0
        if direction == 0:
            self._correction = None
        elif self._correction is None or direction != self._correction[0]:
            self._correction = (direction, now, estimate.position[2])
        elif now - self._correction[1] >= 0.60 and direction * (estimate.position[2] - self._correction[2]) < -0.10:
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
