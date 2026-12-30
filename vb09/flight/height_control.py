# -*- coding: utf-8 -*-
"""离地策略在飞行主流程中的适配与唯一设定值仲裁。"""

import math
import threading
import time
from collections import deque
from dataclasses import asdict, replace
from statistics import median

import rospy
from mavros_msgs.msg import PositionTarget

from vb09.flight import config as C
from vb09.flight.devices import height_velocity_msg
from vb09.flight.height_config import PX4_HEIGHT_SOURCES
from vb09.flight.height_policy import HeightPolicy
from vb09.flight.laser_hold import MAX_AGE, LaserHold, fresh_range, matches_segment
from vb09.perception.ground_clearance import GroundClearanceObservation, range_in_window_m
from vb09.perception.tfmini_plus import HARDWARE_MIN_DISTANCE_CM


PX4_HEIGHT_PARAMS = ("EKF2_HGT_MODE", "EKF2_RNG_AID", "MPC_ALT_MODE", "COM_OBL_RC_ACT", "COM_OF_LOSS_T")


class HeightFault(RuntimeError):
    _POSSIBLE_CAUSES = {
        "takeoff_no_liftoff": "推力不足、起飞油门爬升较慢、测距静置值未离开地面基准，或飞控未响应速度指令",
        "protected_takeoff_timeout": "实际爬升速度低于预期、目标高度偏高、或起飞爬升限速设置过低",
        "takeoff_total_timeout": "档案显式设置的 takeoff_max_s 偏短、等待离地耗时较长或爬升偏慢",
        "takeoff_range_stalled": "下视激光测距读数冻结、贴地进入近距盲区、下方遮挡，或飞控垂直速度估计漂移",
        "takeoff_baseline_changed": "飞机移动、地面有反光/杂物、或装机 ground_slant_limits_m 与当前停机面不符",
        "takeoff_range_acquire_timeout": "近距参考离地后主激光测距未按预期进入有效量程或两路读数未达成一致",
        "takeoff_upper_limit": "起飞高度叠加静置净空与制动余量已触及 agl_takeoff_max_m，或爬升速度过快",
        "local_z_ceiling_margin": "PX4 局部 Z 高度接近 MAX_HEIGHT 安全硬顶的制动余量区",
        "takeoff_overshoot": "爬升过冲超过起飞目标高度允许误差",
        "estimate_invalid": "MAVROS 位姿/速度/EKF 状态中断、时间戳过期或 EKF 标志位失效",
        "suspected_local_reset": "视觉/EKF 发生局部坐标跳变或时间戳倒退，触发局部坐标重置保护",
        "height_motion_disagrees": "桨叶下洗扰动气压计/EKF 高度估计、下视测距照到台阶/反光面，或两路参考系不同步（尚未确认单一根因）",
        "height_motion_reversed": "传感器符号/安装方向异常、测距照到非水平障碍，或飞机被外力/风扰压低",
        "laser_landing_timeout": "降落限速过低、下降高度过大或未满足近地稳定交接条件",
        "hold_timeout": "高度保护介入后未能在 agl_hold_s 内回到安全净空带并稳定",
        "rearm_timeout": "冲刺/制动结束后净空观测未在时限内重新稳定",
    }

    def __init__(self, reason, comparison=None, diagnostics=None):
        super().__init__(reason)
        self.comparison = comparison
        self.diagnostics = dict(diagnostics) if isinstance(diagnostics, dict) else {}

    def terminal_message(self):
        reason = str(self)
        descriptions = {
            "takeoff_no_liftoff": "等待离地超时。未在等待时限内检测到可靠的离地信号",
            "protected_takeoff_timeout": "起飞阶段超时。请检查离地后的实际爬升速度和目标高度",
            "takeoff_total_timeout": "起飞总时限已到，飞机尚未达到目标高度",
            "takeoff_range_stalled": "飞控报告飞机正在上升，但测得的离地高度没有相应增加",
            "takeoff_baseline_changed": "起飞前测距读数与预检时记录的地面基准不一致",
            "takeoff_range_acquire_timeout": "离地后未在时限内取得经验证的激光测距数据",
            "takeoff_upper_limit": "当前离地高度与按上升速度估算的制动距离已触及起飞净空上限",
            "local_z_ceiling_margin": "PX4 估算高度已进入飞行高度上限的制动余量区",
            "takeoff_overshoot": "实际升高量已超出目标起飞高度的允许误差",
            "estimate_invalid": "PX4 输出的位置或速度估计当前不可用",
            "suspected_local_reset": "检测到 PX4 局部高度或位姿发生疑似重置",
            "height_motion_disagrees": "PX4 估算高度与测距高度的变化不一致",
            "height_motion_reversed": "至少一路高度变化与当前指令方向相反",
            "laser_landing_timeout": "激光辅助降落未在时限内达到交接条件",
            "hold_timeout": "净空保护保持超时，未能恢复到安全净空带",
            "rearm_timeout": "冲刺/制动后净空保护重整超时",
        }
        summary = descriptions.get(reason, reason)
        if reason.startswith("range_"):
            summary = f"当前阶段需要的离地测距数据不可用（测距状态：{reason[6:]}）"
        if not self.comparison:
            return f"{summary}（{reason}）" if summary != reason else summary
        d = self.comparison
        sensor = "独立近距参考" if d["independent_range"] else "下视激光测距"
        parts = [
            summary,
            f"PX4 估算高度（局部 Z，飞控在局部坐标系中估算的竖直位置）"
            f"比本段起点变化 {d['estimated_height_change_m']:+.2f} m",
            f"{sensor}的离地高度比本段起点变化 {d['range_height_change_m']:+.2f} m",
        ]
        if d["trigger"] != "reversed":
            parts.append(f"两路高度变化之差为 {d['difference_m']:.2f} m，"
                         f"本次判定门限为 {d['limit_m']:.2f} m")
            if d["trigger"] == "sustained":
                parts.append(f"两路高度变化之差连续超过判定门限 {d['over_limit_s']:.2f} s")
            else:
                parts.append("本次观测已满足立即触发条件")
        if d["takeoff_lifted"] is not None:
            parts.append("已确认离地" if d["takeoff_lifted"] else "尚未确认离地")
        return "。".join(parts) + f"（{reason}）"

    def format_report(self, *, action=None, log_dir=None):
        """生成统一结构的终端任务异常报告（区分观测事实、尚未确认的可能原因与系统当前处理）。"""
        reason = str(self)
        diag = self.diagnostics
        phase = diag.get("phase") or "未上报"
        segment = diag.get("segment")
        stage = f"{phase} / {segment}" if segment else str(phase)
        source = diag.get("source") or "PX4 EKF2 局部 Z 估计 + 下视激光测距（非原始气压计读数）"

        obs_parts = []
        if self.comparison:
            d = self.comparison
            obs_parts.append(f"局部 Z 变化 {d['estimated_height_change_m']:+.2f} m")
            obs_parts.append(f"测距变化 {d['range_height_change_m']:+.2f} m")
            if d.get("trigger") != "reversed":
                obs_parts.append(f"差值 {d['difference_m']:.2f} m（门限 {d['limit_m']:.2f} m）")
                if d.get("over_limit_s") is not None:
                    obs_parts.append(f"持续 {d['over_limit_s']:.2f} s")
        if diag.get("clearance_m") is not None:
            obs_parts.append(f"当前净空 {diag['clearance_m']:.3f} m")
        if diag.get("slant_m") is not None:
            obs_parts.append(f"激光斜距 {diag['slant_m']:.3f} m")
        if diag.get("local_z") is not None:
            obs_parts.append(f"局部 Z {diag['local_z']:+.3f} m")
        if diag.get("vz") is not None:
            obs_parts.append(f"估算 vz {diag['vz']:+.2f} m/s")
        if diag.get("tilt_deg") is not None:
            obs_parts.append(f"倾角 {diag['tilt_deg']:.1f}°")
        if diag.get("baseline") is not None:
            obs_parts.append(f"地面基准 {diag['baseline']:.3f} m")
        obs_text = "，".join(obs_parts) if obs_parts else "无可用数值快照"

        valid_parts = []
        if diag.get("range_valid") is not None:
            r_why = diag.get("range_reason") or "ok"
            valid_parts.append(f"测距={'有效' if diag['range_valid'] else '无效'}({r_why})")
        if diag.get("estimate_valid") is not None:
            valid_parts.append(f"估计={'有效' if diag['estimate_valid'] else '无效'}")
        if diag.get("estimate_issues"):
            valid_parts.append("估计细节=" + "；".join(diag["estimate_issues"]))
        if diag.get("stamp") is not None:
            valid_parts.append(f"记录时刻={diag['stamp']:.2f}s")
        valid_text = "；".join(valid_parts) if valid_parts else "未上报"

        if reason.startswith("range_"):
            possible = "尚未确认：测距串口断流、测距超出可靠量程（近端盲区/超远）、信号弱或姿态倾角过大"
        else:
            raw_cause = self._POSSIBLE_CAUSES.get(reason)
            possible = (f"尚未确认：{raw_cause}" if raw_cause
                        else "尚未确认：请结合下方观测记录与高度控制日志核对具体触发条件")

        action_text = action or diag.get("action") or "已中止当前高度阶段并按安全流程接管"
        log_text = (f"{log_dir}/height_control.jsonl 与 {log_dir}/events.log"
                    if log_dir else "见本次飞行日志目录 height_control.jsonl 与 events.log")
        bar = "━" * 52
        return "\n".join([
            bar,
            "任务异常报告（高度保护 / 预检）",
            bar,
            f"错误编号       {reason}",
            f"发生阶段       {stage}",
            f"异常摘要       {self.terminal_message()}",
            f"数据来源       {source}",
            f"观测记录       {obs_text}",
            f"数据有效性     {valid_text}",
            f"可能原因       {possible}",
            f"当前处理       {action_text}",
            f"详细日志       {log_text}",
            bar,
        ])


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
    def __init__(self, config, read_ground_clearance, estimate, *, visual_source="vins"):
        self.visual_source = visual_source
        self.config = config
        self.read_ground_clearance = read_ground_clearance
        self.estimate = estimate
        self.limits = getattr(read_ground_clearance, "control_limits", None)
        self.ground_slant_limits = getattr(read_ground_clearance, "ground_slant_limits", None)
        self.reliable_slant_min = getattr(read_ground_clearance, "reliable_slant_min", HARDWARE_MIN_DISTANCE_CM / 100)
        self.bootstrap = getattr(read_ground_clearance, "bootstrap", None)
        self.takeoff_climb_timeout = C.takeoff_climb_budget_for(
            C.TAKEOFF_HEIGHT, vz_max=config.takeoff_vz_max)
        self.policy = HeightPolicy(config, C.TAKEOFF_HEIGHT, C.TAKEOFF_REACH_TOL,
                                   C.TAKEOFF_REACH_S, C.TAKEOFF_TIMEOUT,
                                   takeoff_liftoff_dz=C.TAKEOFF_LIFTOFF_DZ,
                                   takeoff_climb_timeout=self.takeoff_climb_timeout)
        self._lock = threading.Lock()
        self._anchor = None
        self._stage_anchor = None
        self._handoff = None
        self.px4 = {}
        self.effective = None
        self.latest = None
        self.records = deque(maxlen=8192)
        self.laser = LaserHold(config)
        self.laser_released = False
        # 手动用局部 Z、巡逻用激光时也需要可信的 A 点净空。独立采样，不授权定高或续飞。
        self._manual_ranges = deque(maxlen=self.laser.window.maxlen)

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

    def preflight(self, vals, *, manual_start=True):
        self.px4 = {k: vals.get(k) for k in (*PX4_HEIGHT_PARAMS, "COM_OBL_ACT")}
        try:
            self._check_preflight(vals, manual_start=manual_start)
            self.laser.barometric = self.px4["EKF2_HGT_MODE"] == PX4_HEIGHT_SOURCES["气压计"]
        except HeightFault as error:
            self.records.append({
                "event": "preflight_failed", "stamp": _finite(rospy.Time.now().to_sec()),
                "reason": str(error), "config": asdict(self.config), "px4_preflight": dict(self.px4),
                "control_limits": self.limits, "ground_slant_limits": self.ground_slant_limits,
            })
            raise

    def _check_preflight(self, vals, *, manual_start):
        c = self.config
        if not c.requires_range:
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
            raise HeightFault("离地保护需要 PX4 高度估计与下视测距相互独立。"
                              f"当前 EKF2_HGT_MODE={vals.get('EKF2_HGT_MODE')}，"
                              f"EKF2_RNG_AID={vals.get('EKF2_RNG_AID')}，"
                              f"MPC_ALT_MODE={vals.get('MPC_ALT_MODE')}")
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
        time_warn = c.takeoff_time_warning(C.TAKEOFF_HEIGHT, C.TAKEOFF_REACH_S, self.takeoff_climb_timeout)
        if c.active and time_warn:
            rospy.logwarn(f"    ⚠️ {time_warn}")

        ground_slant = self.ground_slant_limits
        if ground_slant is None:
            raise HeightFault("主动离地控制需要静置实测的 ground_slant_limits_m")
        boot = None
        if ground_slant[0] < self.reliable_slant_min:
            if not c.active:
                raise HeightFault("分段激光主高度需要有效的静置测距基准")
            if self.bootstrap is None:
                raise HeightFault("静置距离进入近端盲区，自动离地需已验证的独立近距参考")
            boot = self.bootstrap.config
            takeoff_max = c.resolved_takeoff_max_m(C.TAKEOFF_HEIGHT)
            if (not lo + boot.agreement_m < boot.max_clearance_m < min(hi, takeoff_max - c.agl_margin_m)
                    or boot.max_vz_mps > c.takeoff_vz_max
                    or not c.agl_stable_s < boot.timeout_s < min(
                        C.TAKEOFF_TIMEOUT, c.takeoff_max_s if c.takeoff_max_s is not None else math.inf)):
                raise HeightFault("盲区接入的速度、净空包络或超时与起飞配置不相容")

        samples = deque()
        obs = estimate = None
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
                        if manual_start:
                            problem = c.manual_handoff_error(C.TAKEOFF_HEIGHT, hi, baseline)
                            if problem:
                                raise HeightFault(problem)
                        if ((boot is not None and not baseline + boot.agreement_m < boot.max_clearance_m < target)
                                or not c.takeoff_fits_clearance(C.TAKEOFF_HEIGHT, hi, baseline_m=baseline)
                                or not C.TAKEOFF_HEIGHT + c.agl_margin_m < C.MAX_HEIGHT) and c.active:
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
        if obs is None:
            detail = "未采集到静置测距样本"
        elif not obs.valid:
            detail = f"下视测距样本无效（测距状态：{obs.reason}）"
        elif boot is None and not range_in_window_m(obs.slant_m, *ground_slant):
            detail = (f"静置激光斜距 {obs.slant_m:.3f} m 超出装机标定范围 "
                      f"{ground_slant[0]:.3f}–{ground_slant[1]:.3f} m")
        elif not estimate.valid:
            detail = "PX4 输出的位置或速度估计不可用"
        elif not estimate.settled:
            detail = (f"机体尚未稳定，PX4 估算竖直速度 {estimate.velocity[2]:+.2f} m/s，"
                      f"倾角 {estimate.tilt_deg:.1f}°")
        else:
            detail = f"静置测距未满足连续 {c.agl_stable_s:g} s 的稳定采样要求"
        raise HeightFault(f"预检未取得与装机距离相符的稳定净空、可信位姿与速度。{detail}。")

    def prepare_stage(self, anchor):
        with self._lock:
            self._stage_anchor = anchor

    def takeoff_z(self):
        with self._lock:
            return self.policy.takeoff_z

    def takeoff_lifted(self):
        with self._lock:
            return self.policy.takeoff_lifted

    def _fault_diagnostics_locked(self, phase=None, segment=None, obs=None, estimate=None):
        latest = self.latest or {}
        gc = asdict(obs) if obs is not None else (latest.get("ground_clearance") or {})
        diag = {
            "phase": phase if phase is not None else latest.get("phase"),
            "segment": segment if segment is not None else latest.get("segment"),
            "stamp": latest.get("stamp"),
            "clearance_m": _finite(gc.get("clearance_m")),
            "slant_m": _finite(gc.get("slant_m")),
            "range_valid": gc.get("valid"),
            "range_reason": gc.get("reason"),
            "baseline": _finite(self.policy.baseline),
            "estimate_valid": estimate.valid if estimate is not None else latest.get("estimate_valid"),
        }
        est = estimate if estimate is not None else getattr(self, "_last_estimate", None)
        if est is not None:
            diag["local_z"] = _finite(est.position[2])
            diag["vz"] = _finite(est.velocity[2])
            diag["tilt_deg"] = _finite(est.tilt_deg)
        return diag

    def decision(self):
        with self._lock:
            decision = self.policy.decision
            if decision.state == "fault":
                diag = self._fault_diagnostics_locked()
                raise HeightFault(decision.reason, self.policy.motion_fault_details, diagnostics=diag)
            return decision

    def enrich_fault(self, error):
        """为阶段级抛出的 HeightFault 补齐最新传感器与估计快照。"""
        with self._lock:
            if not getattr(error, "diagnostics", None):
                error.diagnostics = self._fault_diagnostics_locked()
            if getattr(error, "comparison", None) is None and self.policy.motion_fault_details is not None:
                error.comparison = self.policy.motion_fault_details
        return error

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
                raise HeightFault("estimate_invalid_at_restart",
                                  diagnostics=self._fault_diagnostics_locked(phase="gate", estimate=estimate))
            if self.policy.decision.state != "ready":
                return False
            setpoint.set_zhold_mode(*estimate.position, estimate.yaw)
            self._anchor = None
            self.policy.restart()
            self.records.append({"event": "mission_restart", "stamp": rospy.Time.now().to_sec(),
                                 "position": estimate.position, "yaw": estimate.yaw})
            return True

    def laser_status(self):
        with self._lock:
            return self.laser.snapshot()

    def _sample_manual_range(self, now, obs, estimate, decision):
        samples = self._manual_ranges
        if (not fresh_range(obs) or not estimate.valid or not estimate.settled
                or estimate.reset_count != self.policy.reset_count or decision.vz is not None
                or (self.config.agl_mode == "启用" and decision.state != "local_z")
                or (self.config.primary_for("manual") and
                    (not self.laser.ref or self.laser.ref[0] != "manual" or self.laser.anchor is not None))):
            samples.clear()
            return
        if samples:
            last, stamp, _ = samples[-1]
            if now - last > MAX_AGE or not 0 <= obs.stamp_s - stamp <= MAX_AGE:
                samples.clear()
            elif obs.stamp_s == stamp:
                return
        samples.append((now, obs.stamp_s, obs.clearance_m))

    def patrol_anchor_clearance(self):
        """V 只读已发布的稳定窗口。按键时新读到的回波只能否决，不能直接写入 A。"""
        with self._lock:
            samples = self._manual_ranges
            obs = self.observe()
            if (self._handoff or self.laser_released or self.laser.fault or self.laser.anchor is not None
                    or len(samples) < samples.maxlen or not fresh_range(obs)
                    or time.monotonic() - samples[-1][0] > MAX_AGE
                    or not 0 <= obs.stamp_s - samples[-1][1] <= MAX_AGE):
                raise ValueError("请等激光恢复并稳定后再按 V")
            heights = [h for _, _, h in samples]
            if self.config.primary_for("manual"):
                h = self.laser.filtered
                if h is None or self.laser.target is None or abs(self.laser.target - h) > .10:
                    raise ValueError("请等激光定高停稳后再按 V")
            else:
                h = median(heights)
            heights.extend((h, obs.clearance_m))
            if max(heights) - min(heights) > .10:
                raise ValueError("激光净空波动过大，请稳定后再按 V")
            return h

    def resume_laser(self, setpoint, ref):
        """任务线程确认已暂停。新设定值生效前发布器始终锁住原地位置。"""
        with self._lock:
            if (self._handoff or self.laser_released or self.policy.decision.blocks_mission
                    or (self.config.agl_mode == "启用" and self.policy.decision.state in (
                        "pending", "rearming", "range_wait"))
                    or self.laser.ref != ref or not self.laser.ready):
                return False
            est = self.estimate(rospy.Time.now())
            if not est.valid or est.reset_count != self.policy.reset_count:
                raise HeightFault("estimate_invalid_at_restart")
            corrected = self.laser.restoring
            if not self.laser.resume(time.monotonic(), est, self.observe()):
                return False
            # 清除旧 XY 速度前馈、转头目标。巡逻下一拍从实测位置重算剩余航段。
            h = self.laser.filtered if ref[0] in ("patrol", "check") else self.laser.target
            setpoint.set_zhold_mode(*est.position[:2], h - self.laser.offset, est.yaw, laser_ref=ref)
            self.records.append(dict(event="laser_resumed", stage=ref[0], stamp=rospy.Time.now().to_sec(),
                                     position=est.position, clearance_m=self.laser.filtered,
                                     drift_recovery=corrected, target_m=self.laser.target))
            return True

    def release_laser(self, setpoint, estimate):
        with self._lock:
            self.laser_released = True
            self.laser.leave()
            setpoint.set_zhold_mode(*estimate.position, estimate.yaw)

    def publish(self, pub, setpoint, phase, segment, takeover, land_requested, local_ceiling):
        with self._lock:
            ref = None
            if self.config.has_hold:
                requested, mode, ref = setpoint.build_msg(with_reference=True)
            else:
                requested, mode = setpoint.build_msg(with_mode=True)
            passive = not self.config.requires_range
            if passive:
                pub.publish(requested)
            estimate = self.estimate(requested.header.stamp)
            self._last_estimate = estimate
            checking_ground = phase == "takeoff" and not self.policy.takeoff_lifted
            obs = self.observe(allow_ground_baseline=checking_ground)
            reference = None
            if self.config.active and land_requested and phase in ("takeoff", "descend") and self._handoff is None:
                self._handoff = {"state": "requested", "reason": "land_requested"}
            now = time.monotonic()
            # 任务线程先切段再写设定值。只在两处明确的交接间隙接受已建立的手动参考。
            previous = self.laser.ref
            changing = (ref is not None and previous is not None and previous[0] == "manual" and (
                (ref == previous and (segment == "" or (segment == "patrol_start" and self.config.primary_for("patrol"))))
                or (ref[0] == "check" and segment == "manual")))
            laser_active = (ref is not None and phase == "gate" and not self.laser_released and not self._handoff
                            and not land_requested and not takeover and (changing or matches_segment(ref[0], segment))
                            and self.config.primary_for("patrol" if ref[0] == "check" else ref[0]))
            if self._handoff is not None:
                decision = self.policy.decision
            else:
                if phase == "takeoff" and self.policy.bootstrap_pending:
                    reference = self._observe_bootstrap()
                if laser_active:
                    self.laser.transfer(ref, self.policy.baseline)
                bridge = (laser_active and not obs.valid and self.laser.ref == ref
                          and self.laser.can_bridge(now, estimate, obs))
                decision = self.policy.update(now, phase, segment, obs, estimate, reference, range_wait=bridge)
            laser_vz = None
            if laser_active and decision.vz is None:
                if not estimate.valid or estimate.reset_count != self.policy.reset_count:
                    decision = self.policy.fault("estimate_invalid" if not estimate.valid else "suspected_local_reset")
                else:
                    laser_vz = self.laser.update(now, ref, requested.position.z,
                                                 self.policy.baseline, obs, estimate, self.limits)
                    if ((laser_vz > 0 or self.laser.anchor is not None)
                            and estimate.position[2] >= local_ceiling - self.config.agl_margin_m):
                        decision = self.policy.fault("local_z_ceiling_margin")
                    if self.laser.fault and self.config.agl_loss == "请求 PX4 降落":
                        decision = self.policy.fault("激光主高度失效：" + self.laser.fault)
            elif (phase == "takeoff" and self.config.laser_takeoff and self.config.primary_for("manual")
                  and decision.state in ("laser_takeoff", "takeoff_reached")
                  and not takeover and not land_requested and not self._handoff):
                self.laser.prepare_takeoff(now, self.policy, obs, estimate)
            else:
                self.laser.leave()
            if (decision.vz is not None and decision.vz > 0.0
                    and estimate.position[2] >= local_ceiling - self.config.agl_margin_m):
                decision = self.policy.fault("local_z_ceiling_margin")
            elif (decision.state == "laser_takeoff" and decision.vz == 0.0 and obs.valid
                  and obs.clearance_m < self.policy.baseline + self.policy.takeoff_h
                  and estimate.position[2] >= local_ceiling - self.config.agl_margin_m):
                # 仍有上升需求时，暂时降至零指令不能取消原有的局部硬顶保护。
                decision = self.policy.fault("local_z_ceiling_margin")
            if decision.state == "fault" and self._handoff is None:
                self._handoff = {"state": "requested", "reason": decision.reason}

            if (phase == "gate" and segment == "manual" and not takeover and not land_requested
                    and not self._handoff and not self.laser_released
                    and (self.config.primary_for("patrol") or self.config.primary_for("manual"))):
                self._sample_manual_range(now, obs, estimate, decision)
            else:
                self._manual_ranges.clear()
            request_packet = _packet(requested, mode)
            msg = requested
            if ((self.config.requires_range and takeover)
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
            elif laser_vz is not None and self.laser.anchor is not None and not self.laser.fault:
                # 暂停全程锁 XY 和航向。只有复核通过后才允许单独修正竖直速度。
                x, y, z, yaw = self.laser.anchor
                msg = height_velocity_msg(requested, (x, y, yaw), laser_vz)
                if self.laser.restoring:
                    mode = "LASER_RESTORE"
                else:
                    msg.type_mask = (msg.type_mask | PositionTarget.IGNORE_VZ) & ~PositionTarget.IGNORE_PZ
                    msg.position.z = z
                    mode = "LASER_WAIT"
            elif laser_vz is not None:
                # 保留航段 XY 位置、速度前馈和偏航。绝不能复用固定 XY 的起降指令。
                msg.type_mask = (msg.type_mask | PositionTarget.IGNORE_PZ) & ~PositionTarget.IGNORE_VZ
                msg.position.z, msg.velocity.z = 0., laser_vz
                mode = "LASER_VZ"
                if self.laser.fault:
                    if self._anchor is None:
                        self._anchor = (*estimate.position[:2], estimate.yaw)
                    msg = height_velocity_msg(requested, self._anchor, 0.)
                    mode = "XY_HOLD_VZ"
                else:
                    self._anchor = None
            elif ref and phase == "gate" and estimate.valid:
                # 切段期间如读到上个阶段的标记，不可将航线名义 Z 当成当前局部高度。
                msg.position.z = estimate.position[2]
                if land_requested:
                    msg = height_velocity_msg(requested, (*estimate.position[:2], estimate.yaw), 0.)
                    mode = "XY_HOLD_VZ"
            else:
                self._anchor = None
            if msg is not None and not passive:
                pub.publish(msg)
            self.effective = _packet(msg, mode)
            self.latest = {"stamp": request_packet["stamp"], "phase": phase, "segment": segment,
                           "decision": asdict(decision), "ground_clearance": asdict(obs),
                           "estimate_valid": estimate.valid, "suspected_resets": estimate.reset_count,
                           "visual_source": self.visual_source,
                           "visual_epoch": estimate.visual.epoch if estimate.visual else None,
                           "handoff": self._handoff, "requested": request_packet, "effective": self.effective}
            if phase == "takeoff" and self.config.laser_takeoff:
                self.latest["takeoff_motion"] = {
                    "local_z_m": _finite(estimate.position[2]), "vz_mps": _finite(estimate.velocity[2]),
                    "brake_boundary_m": self.config.resolved_takeoff_max_m(self.policy.takeoff_h)
                                        - self.config.agl_margin_m,
                }
            if reference is not None:
                self.latest["bootstrap_reference"] = asdict(reference)
            if self.config.has_hold:
                laser = self.laser.snapshot()
                if self.visual_source == "vins":  # 兼容旧回放字段
                    laser["laser_minus_vins_m"] = laser["laser_minus_visual_m"]
                self.latest["laser_hold"] = laser
            if decision.state == "fault" and self.policy.motion_fault_details is not None:
                self.latest["height_comparison"] = self.policy.motion_fault_details
            if phase == "takeoff" and self.policy.takeoff_comparison is not None:
                comparison = dict(self.policy.takeoff_comparison)
                if self.visual_source != "vins":
                    comparison.pop("vins_dz_m", None)
                self.latest["takeoff_comparison"] = comparison
            self.records.append(self.latest)

    def telemetry(self):
        with self._lock:
            return {"config": asdict(self.config), "px4_preflight": dict(self.px4), "px4_fusion": None,
                    "latest": self.latest, "handoff": self._handoff}
