# -*- coding: utf-8 -*-
"""离地策略在飞行主流程中的适配与唯一设定值仲裁。"""

import math
import threading
import time
from collections import deque
from dataclasses import asdict, replace

import rospy
from mavros_msgs.msg import PositionTarget

from vb09.flight import config as C
from vb09.flight.devices import height_velocity_msg
from vb09.flight.height_config import PX4_HEIGHT_SOURCES
from vb09.flight.height_policy import HeightPolicy
from vb09.perception.ground_clearance import GroundClearanceObservation, range_in_window_m
from vb09.perception.tfmini_plus import HARDWARE_MIN_DISTANCE_CM


PX4_HEIGHT_PARAMS = ("EKF2_HGT_MODE", "EKF2_RNG_AID", "MPC_ALT_MODE", "COM_OBL_RC_ACT", "COM_OF_LOSS_T")


class HeightFault(RuntimeError):
    pass


class RestartMission(Exception):
    pass


def _finite(val):
    return val if isinstance(val, (int, float)) and math.isfinite(val) else None


def _packet(msg, mode):
    if msg is None:
        return {"mode": "WITHHELD"}
    mask = msg.type_mask
    result = {"mode": mode, "type_mask": mask, "stamp": _finite(msg.header.stamp.to_sec())}
    for prefix, vector in (("p", msg.position), ("v", msg.velocity), ("a", msg.acceleration_or_force)):
        for axis in "xyz":
            field = "AF" if prefix == "a" else prefix.upper()
            ignore = getattr(PositionTarget, "IGNORE_" + field + axis.upper())
            result[prefix + axis] = None if mask & ignore else _finite(getattr(vector, axis))
    result["yaw"] = None if mask & PositionTarget.IGNORE_YAW else _finite(msg.yaw)
    result["yaw_rate"] = None if mask & PositionTarget.IGNORE_YAW_RATE else _finite(msg.yaw_rate)
    return result


class HeightControl:
    def __init__(self, config, read_ground_clearance, estimate):
        self.config = config
        self.read_ground_clearance = read_ground_clearance
        self.estimate = estimate
        self.limits = getattr(read_ground_clearance, "control_limits", None)
        self.ground_slant_limits = getattr(read_ground_clearance, "ground_slant_limits", None)
        self.reliable_slant_min = getattr(read_ground_clearance, "reliable_slant_min", HARDWARE_MIN_DISTANCE_CM / 100)
        self.bootstrap = getattr(read_ground_clearance, "bootstrap", None)
        self.policy = HeightPolicy(config, C.TAKEOFF_HEIGHT, C.TAKEOFF_REACH_TOL,
                                   C.TAKEOFF_REACH_S, C.TAKEOFF_TIMEOUT,
                                   takeoff_liftoff_dz=C.TAKEOFF_LIFTOFF_DZ,
                                   takeoff_climb_timeout=C.takeoff_climb_budget_for(C.TAKEOFF_HEIGHT))
        self._lock = threading.Lock()
        self._anchor = None
        self._stage_anchor = None
        self._handoff = None
        self.px4 = {}
        self.effective = None
        self.latest = None
        self.records = deque(maxlen=8192)

    def observe(self, *, allow_ground_baseline=False):
        if self.read_ground_clearance is None:
            return GroundClearanceObservation(reason="sensor_disabled")
        try:
            obs = self.read_ground_clearance()
        except Exception:
            return GroundClearanceObservation(reason="read_error")
        if obs.valid:
            if not range_in_window_m(obs.slant_m, self.reliable_slant_min, math.inf):
                return replace(obs, valid=False, reason="below_reliable_slant")
            if self.limits is not None:
                lo, hi = self.limits
                # 静置机体净空受投影和安装位置影响，可略低于传感器的可靠斜距下限。
                # 若装机另外设了更高的控制下限，仍需满足该下限。
                at_ground = (allow_ground_baseline and self.ground_slant_limits is not None
                             and lo <= self.reliable_slant_min
                             and range_in_window_m(obs.slant_m, *self.ground_slant_limits))
                if not at_ground and not range_in_window_m(obs.clearance_m, lo, math.inf):
                    return replace(obs, valid=False, reason="below_calibrated_range")
                if not range_in_window_m(obs.clearance_m, 0.0, hi):
                    return replace(obs, valid=False, reason="above_calibrated_range")
        return obs

    def _observe_bootstrap(self):
        try:
            if self.bootstrap.primary_ready():
                return self.bootstrap.snapshot()
            return GroundClearanceObservation(reason="tfmini_diagnostics_stale")
        except Exception:
            return GroundClearanceObservation(reason="bootstrap_reference_error")

    def preflight(self, vals):
        self.px4 = {k: vals.get(k) for k in (*PX4_HEIGHT_PARAMS, "COM_OBL_ACT")}
        c = self.config
        if not c.active:
            self.records.append({
                "event": "preflight", "stamp": _finite(rospy.Time.now().to_sec()),
                "config": asdict(c), "px4_preflight": dict(self.px4),
                "control_limits": list(self.limits) if self.limits is not None else None,
                "baseline": None,
            })
            return
        errors = c.errors()
        if errors:
            raise HeightFault("; ".join(errors))
        if (vals.get("EKF2_HGT_MODE") not in (0, 1, 3) or vals.get("EKF2_RNG_AID") != 0
                or vals.get("MPC_ALT_MODE") != 0):
            raise HeightFault("PX4 高度参照未与测距解耦，检查 EKF2_HGT_MODE、EKF2_RNG_AID、MPC_ALT_MODE")
        expected_source = PX4_HEIGHT_SOURCES.get(c.agl_px4_height_source)
        if expected_source is not None and vals.get("EKF2_HGT_MODE") != expected_source:
            raise HeightFault(f"PX4 主高度源与档案期望的 {c.agl_px4_height_source} 不一致")
        if vals.get("COM_OBL_ACT") not in (0, 1) or vals.get("COM_OBL_RC_ACT") not in (0, 4, 5):
            raise HeightFault("PX4 Offboard 丢失动作须为降落、保持或 RC 位置控制")
        loss_timeout = _finite(vals.get("COM_OF_LOSS_T"))
        if loss_timeout is None or not 0 <= loss_timeout <= 60:
            raise HeightFault("须核对 PX4 Offboard 失联超时 COM_OF_LOSS_T")
        if self.read_ground_clearance is None or self.limits is None:
            raise HeightFault("主动离地控制要求启用离地观测并提供装机实测 control_limits_m")
        lo, hi = self.limits
        if c.agl_mode == "启用":
            _, targets = c.recovery()
            for side, bound, target in zip(("下限", "上限"), (c.lower, c.upper), targets):
                if bound is None:
                    continue
                if not lo + c.agl_margin_m < bound < hi - c.agl_margin_m:
                    raise HeightFault("飞行净空限值与制动余量超出装机可靠测距范围")
                if not lo < target < hi:
                    raise HeightFault(f"飞行净空{side}恢复目标 {target:.3f} m 须位于装机可靠测距范围"
                                      f" ({lo:.3f}, {hi:.3f}) m 内")
        if c.laser_landing and not lo + 0.15 <= c.agl_land_handoff_m < hi - 0.10:
            raise HeightFault("降落交接净空须高于近距盲区至少 0.15 m，并留有远端测距余量")
        time_error = c.takeoff_time_error(C.TAKEOFF_HEIGHT, C.TAKEOFF_REACH_S, C.TAKEOFF_TIMEOUT)
        if time_error:
            raise HeightFault(time_error)

        ground_slant = self.ground_slant_limits
        if ground_slant is None:
            raise HeightFault("主动离地控制需要静置实测的 ground_slant_limits_m")
        boot = None
        if ground_slant[0] < self.reliable_slant_min:
            if self.bootstrap is None:
                raise HeightFault("静置距离进入近端盲区，自动离地需已验证的独立近距参考")
            boot = self.bootstrap.config
            if (not lo + boot.agreement_m < boot.max_clearance_m < min(hi, c.agl_takeoff_max_m - c.agl_margin_m)
                    or boot.max_vz_mps > c.takeoff_vz_max
                    or not c.agl_stable_s < boot.timeout_s < min(
                        C.TAKEOFF_TIMEOUT, c.takeoff_max_s if c.takeoff_max_s is not None else math.inf)):
                raise HeightFault("盲区接入的速度、净空包络或超时与起飞配置不相容")

        samples = deque()
        reset_count = None
        end = time.monotonic() + max(4.0, c.agl_stable_s * 2.0)
        while time.monotonic() < end and not rospy.is_shutdown():
            obs = self._observe_bootstrap() if boot is not None else self.observe(allow_ground_baseline=True)
            estimate = self.estimate(rospy.Time.now())
            trusted = (obs.valid and estimate.valid and estimate.settled and
                       (boot is not None or range_in_window_m(obs.slant_m, *ground_slant)))
            if not trusted or reset_count != estimate.reset_count:
                reset_count = estimate.reset_count
                samples.clear()
            if trusted:
                if not samples or obs.stamp_s > samples[-1][0]:
                    samples.append((obs.stamp_s, obs.clearance_m))
                elif obs.stamp_s < samples[-1][0]:
                    samples.clear()
                while len(samples) >= 2 and samples[-1][0] - samples[1][0] >= c.agl_stable_s:
                    samples.popleft()
                if len(samples) >= 3 and samples[-1][0] - samples[0][0] >= c.agl_stable_s:
                    heights = [sample[1] for sample in samples]
                    if max(heights) - min(heights) <= 0.05:
                        baseline = sum(heights) / len(heights)
                        target = baseline + C.TAKEOFF_HEIGHT
                        if ((boot is not None and not baseline + boot.agreement_m < boot.max_clearance_m < target)
                                or not target + c.agl_margin_m < min(hi, c.agl_takeoff_max_m)
                                or not C.TAKEOFF_HEIGHT + c.agl_margin_m < C.MAX_HEIGHT):
                            raise HeightFault("起飞面或激光起飞目标超出装机净空限值或局部 Z 硬顶")
                        self.policy.initialize(estimate, baseline, ground_slant_limits=ground_slant,
                                               bootstrap=boot, sensor_floor=lo,
                                               sensor_slant_min=self.reliable_slant_min)
                        self.records.append({
                            "event": "preflight", "stamp": _finite(rospy.Time.now().to_sec()),
                            "config": asdict(c), "px4_preflight": dict(self.px4),
                            "control_limits": list(self.limits), "baseline": baseline,
                            "ground_slant_limits": list(ground_slant),
                            "bootstrap": asdict(boot) if boot is not None else None,
                        })
                        return
            time.sleep(0.02)
        raise HeightFault("预检未取得与装机距离相符的稳定净空、可信位姿与速度")

    def prepare_stage(self, anchor):
        with self._lock:
            self._stage_anchor = anchor

    def takeoff_z(self):
        with self._lock:
            return self.policy.takeoff_z

    def takeoff_lifted(self):
        with self._lock:
            return self.policy.takeoff_lifted

    def decision(self):
        with self._lock:
            decision = self.policy.decision
            if decision.state == "fault":
                raise HeightFault(decision.reason)
            return decision

    def hold_for_handoff(self, reason):
        with self._lock:
            if self._handoff is None:
                self._handoff = {"state": "requested", "reason": reason}

    def handoff_result(self, state):
        with self._lock:
            if self._handoff is not None:
                self._handoff = dict(self._handoff, state=state)
                self.records.append(dict(self._handoff, event="handoff", stamp=rospy.Time.now().to_sec()))

    def fault(self, reason):
        with self._lock:
            self.policy.fault(reason)

    def restart_mission(self, setpoint):
        with self._lock:
            estimate = self.estimate(rospy.Time.now())
            if not estimate.valid or estimate.reset_count != self.policy.reset_count:
                self.policy.fault("estimate_invalid_at_restart")
                raise HeightFault("estimate_invalid_at_restart")
            if self.policy.decision.state != "ready":
                return False
            setpoint.set_zhold_mode(*estimate.position, estimate.yaw)
            self._anchor = None
            self.policy.restart()
            self.records.append({"event": "mission_restart", "stamp": rospy.Time.now().to_sec(),
                                 "position": estimate.position, "yaw": estimate.yaw})
            return True

    def publish(self, pub, setpoint, phase, segment, takeover, land_requested, local_ceiling):
        with self._lock:
            requested, mode = setpoint.build_msg(with_mode=True)
            passive = not self.config.active
            if passive:
                pub.publish(requested)
            estimate = self.estimate(requested.header.stamp)
            checking_ground = phase == "takeoff" and not self.policy.takeoff_lifted
            obs = self.observe(allow_ground_baseline=checking_ground)
            reference = None
            if not passive and land_requested and phase in ("takeoff", "descend") and self._handoff is None:
                self._handoff = {"state": "requested", "reason": "land_requested"}
            if self._handoff is not None:
                decision = self.policy.decision
            else:
                if phase == "takeoff" and self.policy.bootstrap_pending:
                    reference = self._observe_bootstrap()
                decision = self.policy.update(time.monotonic(), phase, segment, obs, estimate, reference)
            if (decision.vz is not None and decision.vz > 0.0
                    and estimate.position[2] >= local_ceiling - self.config.agl_margin_m):
                decision = self.policy.fault("local_z_ceiling_margin")
            if decision.state == "fault" and self._handoff is None:
                self._handoff = {"state": "requested", "reason": decision.reason}
            request_packet = _packet(requested, mode)
            msg = requested
            if ((self.config.active and takeover)
                    or (self._handoff and self._handoff["state"] in ("confirmed", "pilot_takeover"))):
                msg = None
            elif self._handoff or decision.vz is not None:
                if not estimate.valid or estimate.reset_count != self.policy.reset_count:
                    msg = None
                else:
                    if self._anchor is None:
                        self._anchor = (*estimate.position[:2], estimate.yaw)
                    assisting = decision.state in ("laser_takeoff", "local_z_takeoff", "takeoff_bootstrap",
                                                   "takeoff_reached", "laser_landing", "land_settling", "land_handoff")
                    anchor = (self._stage_anchor if assisting else self._anchor) or self._anchor
                    vz = 0.0 if self._handoff or land_requested else decision.vz
                    msg = height_velocity_msg(requested, anchor, vz)
                    mode = "XY_HOLD_VZ"
            else:
                self._anchor = None
            if msg is not None and not passive:
                pub.publish(msg)
            self.effective = _packet(msg, mode)
            self.latest = {"stamp": request_packet["stamp"], "phase": phase, "segment": segment,
                           "decision": asdict(decision), "ground_clearance": asdict(obs),
                           "estimate_valid": estimate.valid, "suspected_resets": estimate.reset_count,
                           "handoff": self._handoff, "requested": request_packet, "effective": self.effective}
            if reference is not None:
                self.latest["bootstrap_reference"] = asdict(reference)
            self.records.append(self.latest)

    def telemetry(self):
        with self._lock:
            return {"config": asdict(self.config), "px4_preflight": dict(self.px4), "px4_fusion": None,
                    "latest": self.latest, "handoff": self._handoff}
