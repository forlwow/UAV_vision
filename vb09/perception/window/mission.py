"""窗户离线任务状态机。只处理像素结果和位姿，不打开设备或接收网络指令。"""
from collections import deque
from math import cos, radians

import numpy as np

from .guidance import _limit, _number, _vec
from .guidance_boxes import _iou
from .guidance_link import Approach, _stop
from .hover import WindowHover


_CONFLICTS = ("slant_conflict", "stereo_line_conflict")


def plane_distance(obs):
    """有多视图解时用窗面，否则只用实测粗深度、相机姿态和斜视角估算垂距。"""
    if not obs or not obs.get("seen"):
        return None
    if obs.get("center") is not None and obs.get("normal") is not None:
        return float((np.asarray(obs["p"]) - obs["center"]) @ obs["normal"])
    z, angle = _number(obs.get("z")), _number(obs.get("angle"))
    ray = _vec(obs.get("box_ray"), True)
    axis = _vec(obs.get("optical"), True)
    if (ray is None or axis is None or z is None or angle is None or abs(angle) >= 70.
            or ray @ axis <= .5):
        return None
    return float(z * np.hypot(ray[0], ray[2]) * cos(radians(angle)) / (ray @ axis))


class PatrolEvidence:
    """每次只记一张新图。同一个候选必须在本帧出现，跳过的整批候选随视野移动。"""

    def __init__(self, settings):
        self.cfg = settings
        self.history = deque(maxlen=settings.patrol_frames)
        self.ignored = []

    def skip(self, boxes):
        self.ignored = [np.asarray(b) for b in boxes]
        self.history.clear()

    def update(self, stamp, boxes):
        while self.history and stamp - self.history[0][0] > self.cfg.patrol_span_s:
            self.history.popleft()
        skipped, current = [], []
        for b in boxes:
            dest = skipped if any(_iou(np.asarray(b), q) >= .45 for q in self.ignored) else current
            dest.append(np.asarray(b))
        self.ignored = skipped
        self.history.append((stamp, current))
        return max((sum(any(_iou(b, q) >= .50 for q in previous)
                        for _, previous in self.history) for b in current), default=0)


class WindowMission:
    """先选窗，再允许一次手动确认。失效、换窗、接管后旧图与授权一起作废。"""

    def __init__(self, settings, *, dry_run):
        if dry_run is not True:
            raise ValueError("offline_only")
        self.cfg = settings
        self.patrol = PatrolEvidence(settings)
        self.stage, self.reason = "PATROL", "search"
        self.hits = 0
        self.control = None
        self.confirmed = self.last_seen = self.ready_at = None
        self.ready_point = None
        self.ranges = deque(maxlen=3)
        self.origin = None
        self.attempt = 1
        self.last_packet = None
        self.failures = 0
        self.conflict_at = None

    def hold(self, reason):
        self.stage, self.reason = "HOLD", reason
        self.control = None
        self.confirmed = self.ready_at = None
        return _stop(reason)

    def select(self, stamp):
        if self.stage != "SELECT":
            raise ValueError("not_selecting")
        self.stage, self.reason = "OBSERVE", "selected"
        self.last_seen = stamp
        self.last_packet = (-1, stamp)
        self.failures = 0
        self.conflict_at = None
        self.ranges.clear()

    def operator(self, keys, pose, boxes):
        """按接管优先级处理同批按键。返回 True 时，宿主必须清空旧关联和在途包。"""
        keys = keys.lower()
        if set(keys).intersection("m wasdrfqejlx"):
            self.hold("operator_takeover")
            self.stage = "MANUAL"
        elif ("n" in keys and self.stage in ("SELECT", "OBSERVE", "READY", "HOLD")
              or "t" in keys and self.stage == "MANUAL"):
            self.patrol.skip(boxes if "n" in keys else [])
            self.stage, self.reason = "PATROL", "resume_patrol"
        elif "c" in keys and (self.stage in ("SELECT", "OBSERVE", "READY", "HOLD", "DOCKED")
                              or self.control and self.control.rechecking):
            self.stage, self.reason = "BRAKE", "reselect"
        else:
            if ("k" in keys and self.stage == "READY" and self.cfg.mode == "visual"
                    and pose["t"] - self.ready_at <= self.cfg.max_age_s + 1.e-8):
                # 只有确认后新拍的图才有资格开始这一段。
                self.stage, self.reason = "PENDING", "await_confirmation_frame"
                self.confirmed = pose["t"]
            return False
        self.control = self.confirmed = self.ready_at = self.last_seen = None
        self.ranges.clear()
        self.attempt += 1
        self.hits = 0
        self.origin = None
        return True

    def _fresh(self, frame, t):
        """复核仅消费独立的新曝光。输出队列空拍、重发和迟到包均不投票。"""
        if frame is None:
            return False
        seq, stamp = frame.get("seq"), _number(frame.get("t"))
        if (type(seq) is not int or stamp is None or not 0. <= t - stamp <= self.cfg.max_age_s + 1.e-9
                or self.last_packet is not None and (seq <= self.last_packet[0] or stamp <= self.last_packet[1])):
            return False
        if (frame.get("via") == "yolo" and frame.get("obs")
                and _number(frame["obs"].get("t")) != stamp):
            return False
        return True

    def _unsafe(self, obs):
        z = _number(obs.get("z"))
        if z is not None and z <= self.cfg.safety_min_m:
            return "short_range"
        d = plane_distance(obs)
        if d is not None and d <= self.cfg.safety_min_m:
            return "safety_distance"
        return None

    @staticmethod
    def _stereo_point(obs):
        p = _vec(obs.get("p"))
        ray, axis = _vec(obs.get("box_ray"), True), _vec(obs.get("optical"), True)
        z = _number(obs.get("z"))
        if p is None or ray is None or axis is None or ray @ axis <= .5 or z is None or z <= 0.:
            return None
        return p + ray * (z / (ray @ axis))

    def _auxiliary_seen(self, pose, frame, auxiliary):
        """同拍中较早的同格实测只能补丢失时钟，不能覆盖新帧、复核、授权或驱动。"""
        pending = self.stage == "PENDING"
        if self.stage not in ("APPROACH", "PENDING", "DOCKED") or frame["via"] not in ("flow", "lost"):
            return
        if pending:
            if self.ready_point is None or self.conflict_at is not None:
                return
        elif self.control.rechecking or (self.stage == "DOCKED" and self.control.control.lock is None):
            return
        for other in reversed(auxiliary):
            if (not self._fresh(other, pose["t"]) or other["seq"] >= frame["seq"]
                    or other["t"] >= frame["t"] or other["t"] <= self.confirmed
                    or other["t"] - self.last_seen > self.cfg.lost_timeout + 1.e-8):
                continue
            if (other["via"] in ("ambiguous", "tentative")
                    or other.get("fit_reason") in _CONFLICTS + ("current_view_conflict",)):
                return
            obs = other.get("obs")
            if (other["via"] != "yolo" or other.get("raw_quad") is None
                    or not obs or not obs.get("seen") or _number(obs.get("z")) is None):
                continue
            unsafe = self._unsafe(obs)
            if unsafe:
                raise ValueError(unsafe)
            if pending:
                # 未启动时没有精解锁。只核对按 K 前的最后就绪位置，不把该包
                # 加入测距队列，也不延长 K 的硬时限。仍需更新的独立曝光启动。
                point, distance = self._stereo_point(obs), plane_distance(obs)
                consistent = (other.get("fit_reason") in ("collect", "fit")
                              and obs.get("pose_ok") is True and not obs.get("reset")
                              and (obs.get("world_id"), obs.get("reset_id")) == self.origin
                              and distance is not None and self.cfg.handoff_min_m <= distance <= self.cfg.handoff_max_m
                              and point is not None and np.linalg.norm(point - self.ready_point) <= .15)
            else:
                if self.stage == "DOCKED" and (other.get("fit_reason") != "fit" or not obs.get("precise")):
                    return
                consistent = self.control.corroborates(obs, pose)
            if consistent:
                self.last_seen = max(self.last_seen, other["t"])
            return

    def valid_pose(self, pose):
        t = _number(pose.get("t"))
        stamp = _number(pose.get("pose_t", t))
        quality = _number(pose.get("quality", 1.))
        dt = _number(pose.get("dt"))
        ids = pose.get("world_id"), pose.get("reset_id")
        if self.origin is None:
            self.origin = ids
        try:
            rot = np.asarray(pose.get("R"), dtype=float)
        except (TypeError, ValueError):
            return False
        return (pose.get("pose_ok") is True and not pose.get("reset") and ids == self.origin
                and t is not None and stamp is not None and -1.e-6 <= t - stamp <= .12
                and quality is not None and quality >= .65 and dt is not None and 0. < dt <= .5
                and _vec(pose.get("p")) is not None and _vec(pose.get("v")) is not None
                and _number(pose.get("yaw")) is not None and rot.shape == (3, 3)
                and np.allclose(rot.T @ rot, np.eye(3), atol=1.e-5) and np.linalg.det(rot) < 0)

    def update(self, pose, frame, *, visible_pane=True, visible_conflict=False, auxiliary=()):
        """frame 为刚送达的新采集帧或 None。每个控制周期重新计算，缺测不可沿用速度。"""
        t, cfg = pose["t"], self.cfg
        if self.stage in ("MANUAL", "HOLD"):
            return _stop(self.reason)
        if self.stage in ("PATROL", "BRAKE", "SELECT"):
            if self.stage == "PATROL" and frame:
                self.hits = self.patrol.update(frame["t"], frame["boxes"])
                if self.hits >= cfg.patrol_hits:
                    self.stage, self.reason = "BRAKE", "stable_candidate"
            elif self.stage == "BRAKE" and frame and np.linalg.norm(pose["v"]) <= .16:
                self.stage, self.reason = "SELECT", "click_in_camera"
            return _stop(self.reason)
        visible_pane = visible_pane and not visible_conflict
        if self._fresh(frame, t):
            if auxiliary and not visible_conflict:
                try:
                    self._auxiliary_seen(pose, frame, auxiliary)
                except ValueError as exc:
                    return self.hold(str(exc))
            self.last_packet = (frame["seq"], frame["t"])
        else:
            frame = None
        obs = frame["obs"] if frame else None
        via = frame["via"] if frame else None
        measured = bool(obs and obs["seen"] and via == "yolo")
        measured_quad = measured and frame.get("raw_quad") is not None
        if self.stage == "PENDING" and t - self.confirmed > cfg.confirm_timeout_s + 1.e-9:
            return self.hold("confirmation_expired")
        if t - self.last_seen > cfg.lost_timeout + 1.e-8:
            if self.stage == "PENDING":
                return self.hold("confirmation_expired")
            return self.hold("recheck_timeout" if self.control and self.control.rechecking else "target_timeout")
        conflict = frame is not None and frame.get("fit_reason") in _CONFLICTS
        if measured and (self.stage == "PENDING" or conflict or visible_conflict
                         or self.control and self.control.rechecking):
            unsafe = self._unsafe(obs)
            if unsafe:
                return self.hold(unsafe)
        if self.stage == "PENDING":
            # 迟到的 K 前或同拍结果不能授权、续期、投票或触发换窗。明确越界仍须停车。
            if visible_conflict:
                # 即使冲突帧本身在传输时丢失，冲突前的好帧也不能在下一拍启动。
                self.conflict_at = t
                self.ranges.clear()
                self.reason = "await_pane"
            z = _number(obs.get("z")) if measured else None
            if not frame or frame["t"] <= self.confirmed:
                return _stop(self.reason)
            if (self.conflict_at is not None and frame["t"] <= self.conflict_at
                    and via != "ambiguous" and not conflict):
                self.reason = "await_pane"
                return _stop(self.reason)
            if measured and not conflict and (not measured_quad or z is None
                                              or frame.get("fit_reason") == "current_view_conflict"):
                self.reason = "await_stereo_range" if measured_quad else "await_pane"
                return _stop(self.reason)
        if conflict:
            # 透视方向或左右边线冲突时，禁止降级为粗引导。
            via, measured, measured_quad = "ambiguous", False, False
        if self.control is not None and visible_conflict:
            # 当前画面只可否决。复核从冲突后的曝光开始，失败次数由送达帧独立累计。
            self.conflict_at = t
            if not self.control.suspend():
                return self.hold("ambiguous_target")
        if (self.conflict_at is not None and frame and frame["t"] <= self.conflict_at
                and via not in ("ambiguous", "tentative")):
            frame, measured, measured_quad = None, False, False
        if via in ("ambiguous", "tentative"):
            if self.stage in ("OBSERVE", "READY"):
                self.stage, self.ready_at = "OBSERVE", None
                self.reason = "await_pane" if via == "tentative" else "ambiguous_wait"
                self.ranges.clear()
                return _stop(self.reason)
            if self.control is None or not self.control.suspend():
                # 尚无可比较的原窗参照，禁止凭新候选自行换窗。
                if via == "ambiguous":
                    return self.hold("ambiguous_target")
        if measured and not (self.control and self.control.rechecking):
            self.last_seen = t
        if self.stage in ("OBSERVE", "READY", "PENDING"):
            d = plane_distance(obs) if measured else None
            if d is not None:
                self.ranges.append((frame["t"], d))
            while self.ranges and t - self.ranges[0][0] > cfg.max_age_s + .65:
                self.ranges.popleft()
            reason = None
            if cfg.mode != "visual":
                reason = "observe_only"
            elif d is None or len(self.ranges) < 2:
                reason = "await_stereo_range"
            else:
                median = float(np.median([m for _, m in self.ranges]))
                if not (cfg.handoff_min_m <= median <= cfg.handoff_max_m
                        and cfg.handoff_min_m <= d <= cfg.handoff_max_m):
                    reason = "outside_handoff"
                elif abs(d - median) > max(.5, .10 * median):
                    reason = "unstable_range"
            if reason:
                if self.confirmed is not None:
                    if reason == "await_stereo_range":
                        self.reason = reason
                        return _stop(reason)
                    return self.hold(reason)
                self.stage, self.reason = "OBSERVE", reason
                return _stop(reason)
            if self.confirmed is None:
                # 网络队列可能刚送到上一张好图，而操作者已看见歧义或丢角。
                # 画面只能否决提示，不能代替送达帧提供交接证据。
                if not visible_pane or not measured_quad or frame.get("fit_reason") == "current_view_conflict":
                    self.stage, self.reason, self.ready_at = "OBSERVE", "await_pane", None
                    return _stop(self.reason)
                self.stage, self.reason, self.ready_at = "READY", "press_k_in_terminal", t
                self.ready_point = self._stereo_point(obs)
                return _stop(self.reason)
            # K 后首条引导还需当下画面能唯一指认已选格。旧好帧不能跨过当前歧义启动。
            if not visible_pane:
                self.reason = "await_pane"
                return _stop(self.reason)
            self.control = Approach(dry_run=True, switch_m=cfg.target_m, safety_m=cfg.safety_min_m,
                                    max_age_s=cfg.max_age_s, geometry=cfg.geometry(),
                                    brake_mps2=cfg.brake_mps2, arrival_tol_m=cfg.arrival_tol_m,
                                    hover=WindowHover(cfg))
            self.stage = "APPROACH"
        if frame and (not measured or frame.get("fit_reason") == "current_view_conflict"):
            self.control.control.reset_arrival()
            if self.control.rechecking and not measured:
                self.control.suspend()
        delivered = [(frame["seq"], obs)] if measured else []
        pending = self.control.rechecking
        identifiable = measured_quad and frame.get("fit_reason") != "current_view_conflict"
        cmd, _, _ = self.control.step(pose, delivered, measured_quad=identifiable)
        self.reason = cmd["reason"]
        if self.control.invalid or self.reason in ("lock_conflict", "safety_distance", "short_range",
                                                  "braking_margin", "recheck_timeout", "fit_depth_conflict",
                                                  "fit_direction_conflict"):
            return self.hold(self.reason)
        if self.control.rechecking:
            if frame:
                self.failures = 0 if self.reason == "recheck_once" else self.failures + 1
            if self.failures >= 3:
                return self.hold("ambiguous_target")
            self.reason = "recheck_once" if self.control.first_match is not None else "ambiguous_wait"
            return _stop(self.reason)
        if pending:
            self.failures = 0
            self.last_seen = t
        if self.stage == "DOCKED":
            # 到位后只允许新精解触发低速修正。缺帧、重新取景等分支不得驱动飞机。
            if "hover_axes" in cmd:
                return cmd
            self.reason = "await_verification"
            return _stop(self.reason)
        if cmd["arrived"]:
            self.stage = "DOCKED"
            return dict(_stop(self.reason), stage="maintain", arrived=True)
        cmd["v"] = _limit(np.asarray(cmd["v"]), cfg.max_speed_mps).tolist()
        cmd["yaw_rate"] = float(np.clip(cmd["yaw_rate"], -cfg.max_yaw_dps, cfg.max_yaw_dps))
        return cmd
