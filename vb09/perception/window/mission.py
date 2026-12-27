"""窗户离线任务状态机。只处理像素结果和位姿，不打开设备或接收网络指令。"""
from collections import deque
from math import cos, radians

import numpy as np

from .guidance import _VOTE_SPAN_S, _limit, _number, _same_plane, _vec
from .guidance_boxes import _iou
from .guidance_link import Approach, _stop, compensate
from .hover import WindowHover


_CONFLICTS = ("slant_conflict", "stereo_line_conflict")
# 左右边线有歧义时冻结身份。下列冲突只否决本次运动，不能当作新的平面。
_REJECT_FIT = ("current_view_conflict", "disparity_conflict")
_VALID_FIT = ("fit", "collect")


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
        self.last_visible = self.last_identity = self.last_supported = None
        self.ready_point = None
        self.ranges = deque(maxlen=3)
        self.origin = None
        self.attempt = 1
        self.last_packet = None
        self.failures = 0
        self.conflict_at = None
        self.review_until = None
        self.approach_late = False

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
        self.last_visible = self.last_identity = self.last_supported = None
        self.last_packet = (-1, stamp)
        self.failures = 0
        self.conflict_at = None
        self.review_until = None
        self.approach_late = False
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
                              or self.control and (self.control.rechecking or self.control.control.relocking)):
            self.stage, self.reason = "BRAKE", "reselect"
        else:
            if ("k" in keys and self.stage == "READY" and self.cfg.mode == "visual"
                    and pose["t"] - self.ready_at <= self.cfg.max_age_s + 1.e-8):
                # 只有确认后新拍的图才有资格开始这一段。
                self.stage, self.reason = "PENDING", "await_confirmation_frame"
                self.confirmed = pose["t"]
            return False
        self.control = self.confirmed = self.ready_at = self.last_seen = None
        self.last_visible = self.last_identity = self.last_supported = None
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
        if (frame.get("via") in ("yolo", "stereo") and frame.get("obs")
                and _number(frame["obs"].get("t")) != stamp):
            return False
        return True

    def _stereo_follow(self, frame):
        """仅已确认原窗可在短暂缺框时使用当帧两目实测边，不允许交接或盲推。"""
        if (self.stage not in ("APPROACH", "DOCKED") or self.control is None
                or self.last_supported is None
                or not 0. < frame["t"] - self.last_supported <= min(1., self.cfg.lost_timeout) + 1.e-9
                or frame.get("stereo_only") is not True or frame.get("followed_edges") is not True
                or frame.get("corner_source") != "stereo_lines" or frame.get("fit_reason") not in ("fit", "collect")
                or not self.control.matches_identity(frame["obs"])):
            return False
        return self._stereo_measurement(frame)

    def _stereo_measurement(self, frame):
        try:
            quads = np.asarray([frame.get("raw_quad"), frame.get("right_quad")], dtype=float)
            disp = np.asarray(frame.get("disp"), dtype=float)
        except (TypeError, ValueError):
            return False
        if quads.shape != (2, 4, 2) or not np.isfinite(quads).all() or disp.shape != (4,):
            return False
        # 与图像端的极线及角点视差复核一致，最多一个角缺测。
        dx, dy = (quads[0] - quads[1]).T
        cfg = self.control.control.cfg
        edges = np.roll(quads, -1, axis=1) - quads
        step = np.roll(edges, -1, axis=1)
        if (np.min(np.linalg.norm(edges, axis=2)) < cfg.min_edge_px
                or np.any(edges[:, :, 0] * step[:, :, 1] <= edges[:, :, 1] * step[:, :, 0])):
            return False
        valid = np.isfinite(disp) & (disp >= cfg.min_disp_px)
        return (np.min(dx) >= cfg.min_disp_px and np.max(np.abs(dy)) <= min(2., cfg.max_y_px)
                and valid.sum() >= 3 and np.all(np.abs(disp[valid] - dx[valid]) <= 1.6))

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

    def _matches_ready(self, obs, *, strict=True):
        """比较按 K 前的同格参考。正常交接容许轴向噪声，冲突后严格核对三维中心。"""
        point = self._stereo_point(obs)
        if (self.ready_point is None or point is None or obs.get("pose_ok") is not True
                or obs.get("reset") or (obs.get("world_id"), obs.get("reset_id")) != self.origin):
            return False
        diff = point - self.ready_point
        if strict:
            return np.linalg.norm(diff) <= .15
        ray = _vec(obs["box_ray"], True)
        along = float(diff @ ray)
        return abs(along) <= max(.30, .10 * obs["z"]) and np.linalg.norm(diff - along * ray) <= .15

    def _evidence_timeout(self):
        return self.cfg.hover_recovery_s if self.stage == "DOCKED" else self.cfg.lost_timeout

    def _approach_in_flight(self, pose, frame, requests):
        """已刹停且仍在原锁内，仅等已提交的、上次歧义后且截止前的曝光。"""
        deadline = self.last_seen + self.cfg.lost_timeout
        if (self.stage != "APPROACH" or not self.control.rechecking or self.review_until is not None
                or self.control.first_match is not None or not self.control.control.lock_valid(pose["t"])
                or self.conflict_at is None or self.conflict_at <= self.last_seen
                or np.linalg.norm(pose["v"]) > .14 or pose["t"] > deadline + self.cfg.max_age_s + 1.e-9):
            return False
        # 只允许空拍或已经在屏幕上否决过的旧歧义继续原地等。旧歧义仍计失败。
        waiting = frame is None or (frame["via"] == "ambiguous" and frame["t"] <= self.conflict_at
                                    and frame.get("fit_reason") not in _CONFLICTS + _REJECT_FIT)
        for seq, stamp in requests:
            if (self.conflict_at < stamp <= deadline + 1.e-9
                    and 0. <= pose["t"] - stamp <= self.cfg.max_age_s + 1.e-9):
                if waiting and seq > self.last_packet[0] and stamp > self.last_packet[1]:
                    return True
                if frame and frame["via"] == "yolo" and (seq, stamp) == (frame["seq"], frame["t"]):
                    return True
        return False

    def _late_first(self, pose, frame, in_flight):
        """截止前曝光的首张精解可在传输后原地验票，抵近还需有对应在途请求。"""
        deadline = self.last_seen + self._evidence_timeout()
        return ((self.stage == "DOCKED" or in_flight) and self.control.rechecking
                and self.control.first_match is None and self.review_until is None
                and self.control.control.lock_valid(pose["t"])
                and pose["t"] < deadline + _VOTE_SPAN_S
                and self.last_seen < frame["t"] <= deadline + 1.e-9
                and (self.conflict_at is None or frame["t"] > self.conflict_at)
                and self._boxed_fit(frame) and self.control.matches_identity(frame["obs"]))

    def _boxed_fit(self, frame):
        obs = frame.get("obs") or {}
        return (frame.get("via") == "yolo" and frame.get("corner_source") == "stereo_lines"
                and frame.get("stereo_only") is not True and frame.get("fit_reason") == "fit"
                and obs.get("seen") and obs.get("precise") and self._stereo_measurement(frame))

    def _approach_second(self, pose, previous, auxiliary, frame):
        """迟到首票后，同拍较旧实测只可否决，不替最新曝光投票或修改原锁。"""
        t = pose["t"]
        if np.linalg.norm(pose["v"]) > .14 or not self.control.control.lock_valid(t):
            return False
        if frame is None:
            return not auxiliary
        if frame["t"] <= self.last_seen + self.cfg.lost_timeout + 1.e-9 or not self._boxed_fit(frame):
            return False
        # 各自贴合首票仍可能落在相反的容差边界，同批新曝光也须彼此相容。
        center, normal = _vec(frame["obs"].get("center")), _vec(frame["obs"].get("normal"), True)
        if center is None or normal is None:
            return False
        peers = [(center, normal)]
        for item in auxiliary:
            if (not self._boxed_fit(item) or not previous[0] < item["seq"] < frame["seq"]
                    or not previous[1] < item["t"] < frame["t"]
                    or not 0. <= t - item["t"] <= self.cfg.max_age_s + 1.e-9
                    or _number(item["obs"].get("t")) != item["t"]):
                return False
            obs = item["obs"]
            unsafe = self._unsafe(obs)
            if unsafe:
                raise ValueError(unsafe)
            if not self.control.matches_identity(obs):
                return False
            current = compensate(obs, pose)
            if not self.control.matches_identity(current):
                return False
            plane = self.control.control.verify_reference(current, self.control.first_match)
            if plane is None or not all(_same_plane(*peer, *plane) for peer in peers):
                return False
            peers.append(plane)
            previous = (item["seq"], item["t"])
        return True

    def _delayed_pair(self, pose, previous, auxiliary, frame, deadline):
        """仅到位后，一批两张截止前曝光的双目证据可触发原地重锁，不投票。"""
        if (self.stage != "DOCKED" or not auxiliary or not frame or self.control.rechecking
                or not self.control.control.lock_valid(pose["t"])
                or pose["t"] > deadline + self.cfg.max_age_s + 1.e-9
                or any(f.get("via") in ("ambiguous", "tentative")
                       or f.get("fit_reason") in _CONFLICTS + _REJECT_FIT for f in auxiliary)):
            return False
        ref = self.control.control.identity[1]
        last = None
        for item in (auxiliary[-1], frame):
            obs = item.get("obs") or {}
            if (item.get("via") != "yolo" or item.get("corner_source") != "stereo_lines"
                    or item.get("fit_reason") != "collect" or not obs.get("seen")
                    or obs.get("precise") or obs.get("center") is not None or obs.get("normal") is not None
                    or type(item.get("seq")) is not int or _number(item.get("t")) is None
                    or item["seq"] <= previous[0] or item["t"] <= max(self.last_seen, previous[1])
                    or item["t"] > deadline + 1.e-9 or _number(obs.get("t")) != item["t"]
                    or not 0. <= pose["t"] - item["t"] <= self.cfg.max_age_s + 1.e-9
                    or not self._stereo_measurement(item) or not self.control.matches_identity(obs)
                    or self._unsafe(obs)):
                return False
            point = self._stereo_point(obs)
            if np.linalg.norm(point - ref) > .15 or last is not None and np.linalg.norm(point - last) > .15:
                return False
            previous, last = (item["seq"], item["t"]), point
        return True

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
                    or other.get("fit_reason") in _CONFLICTS + _REJECT_FIT):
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
                distance = plane_distance(obs)
                consistent = (other.get("fit_reason") in _VALID_FIT and self._matches_ready(obs)
                              and distance is not None and self.cfg.handoff_min_m <= distance <= self.cfg.handoff_max_m)
            else:
                if other.get("fit_reason") not in _VALID_FIT + ("few_matches",):
                    return
                if self.stage == "DOCKED" and (other.get("fit_reason") != "fit" or not obs.get("precise")):
                    return
                consistent = self.control.corroborates(obs, pose)
            if consistent:
                self.last_seen = max(self.last_seen, other["t"])
                self.last_identity = self.last_seen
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

    def update(self, pose, frame, *, visible_pane=True, visible_conflict=False, auxiliary=(), requests=()):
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
        previous = self.last_packet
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
        visible = bool(obs and obs["seen"] and via in ("yolo", "stereo"))
        measured = visible and (via == "yolo" or self._stereo_follow(frame))
        measured_quad = measured and frame.get("raw_quad") is not None
        if visible:
            self.last_visible = t
        if self.stage == "PENDING" and t - self.confirmed > cfg.confirm_timeout_s + 1.e-9:
            return self.hold("confirmation_expired")
        deadline = self.last_seen + self._evidence_timeout()
        if self.control and self.control.rechecking:
            first = self.control.first_match_at
            if first is not None and first <= deadline + 1.e-8:
                # 即使下一拍无包也给首票一次完整复核窗口。原有几何参照仍须有效。
                deadline = max(deadline, first + _VOTE_SPAN_S)
            if self.review_until is not None:
                deadline = max(deadline, self.review_until)
        overdue = t > deadline + 1.e-8
        in_flight = (overdue and visible_pane and not auxiliary and requests
                     and self._approach_in_flight(pose, frame, requests))
        late_first = (overdue and visible_pane and measured_quad
                      and not auxiliary and self._late_first(pose, frame, in_flight))
        waiting = in_flight and (frame is None or via == "ambiguous")
        if overdue and not (late_first or waiting):
            if self.stage == "PENDING":
                return self.hold("confirmation_expired")
            if not visible_pane or not self._delayed_pair(pose, previous, auxiliary, frame, deadline):
                return self.hold("recheck_timeout" if self.control and self.control.rechecking else "target_timeout")
            # 两张旧曝光只证明同格身份。立即撤掉运动锁，必须由后续精解重新取得。
            self.last_seen = self.last_identity = self.last_supported = frame["t"]
            self.control.control.lock = None
            self.control.control.suspend()
            frame, measured, measured_quad = None, False, False
        if self.approach_late:
            try:
                if not visible_pane or not self._approach_second(pose, previous, auxiliary, frame):
                    return self.hold("recheck_timeout")
            except ValueError as exc:
                return self.hold(str(exc))
        conflict = frame is not None and frame.get("fit_reason") in _CONFLICTS
        if visible and (self.stage == "PENDING" or self.control is not None
                        or conflict or visible_conflict):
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
            if measured_quad and frame.get("fit_reason") == "slant_conflict" and self._matches_ready(obs):
                # 同一格的瞬时斜角不自洽只允许原地等候，绝不拿冲突帧的距离交接。
                # 清除旧证据，K 的截止时间不变。多格歧义和左右边线冲突仍直接退出。
                self.conflict_at = max(self.conflict_at or frame["t"], frame["t"])
                self.ranges.clear()
                self.last_identity = self.last_seen = max(self.last_seen, frame["t"])
                self.reason = "await_pane"
                return _stop(self.reason)
            if measured and not conflict and (not measured_quad or z is None
                                              or frame.get("fit_reason") not in _VALID_FIT):
                self.reason = "await_stereo_range" if measured_quad else "await_pane"
                return _stop(self.reason)
            if measured and not conflict and not self._matches_ready(obs, strict=self.conflict_at is not None):
                self.conflict_at = frame["t"]
                self.ranges.clear()
                self.reason = "await_pane"
                return _stop(self.reason)
        if conflict:
            # 透视方向或左右边线冲突时，禁止降级为粗引导。
            via, measured, measured_quad = "ambiguous", False, False
        if (self.stage == "DOCKED" and not self.control.rechecking
                and t - self.last_seen > cfg.lost_timeout + 1.e-8
                and not self.control.control.relocking):
            # 普通同格时限后只允许原地等待，两张新实测一致才重新授权。
            if not self.control.suspend():
                return self.hold("recheck_timeout")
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
        rejected_fit = frame is not None and frame.get("fit_reason") not in _VALID_FIT
        if measured and self.control is None:
            self.last_seen = t
        if (measured_quad and _number(obs.get("z")) is not None
                and not (self.control and (self.control.rechecking
                         or self.control.control.before_expiry(t, frame["t"])))):
            # 匹配框只能说明当前可见。多帧拟合冲突时，只有独立双目中心与冻结
            # 参照重合，才有资格保留原窗身份。这类观测始终不投到位票，不续精锁。
            needs_check = self.control and (rejected_fit or self.control.control.identity is not None
                                            or self.control.coarse is not None)
            if not needs_check or self.control.matches_identity(obs):
                if not rejected_fit or self.control and frame.get("fit_reason") == "current_view_conflict":
                    self.last_identity = self.last_seen = t
                if via == "yolo" and not rejected_fit:
                    self.last_supported = frame["t"]
        if self.stage in ("OBSERVE", "READY", "PENDING"):
            # 明确冲突或被拒绝的几何不能把待确认状态滚动成 READY。
            if rejected_fit and frame.get("fit_reason") in _REJECT_FIT:
                self.ranges.clear()
            d = plane_distance(obs) if measured and not rejected_fit else None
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
        if frame and (not measured or rejected_fit):
            self.control.control.reset_arrival()
            # 当帧四角和独立双目中心仍对得上时，多帧残差超限只算空拍。
            # 上一票最多保留 0.65 s，不能用本拍完成、延长或更新它。
            if not measured_quad or self.last_identity != t:
                self.control.control.relock_vote = None
            if self.control.rechecking and (self.stage != "DOCKED" or via not in ("lost", "flow")):
                self.control.suspend()
        delivered = [(frame["seq"], obs)] if measured and not rejected_fit else []
        pending = self.control.rechecking
        identifiable = measured_quad and not rejected_fit
        if (pending and self.stage == "DOCKED" and identifiable
                and self.control.first_match_at is not None
                and self.control.first_match_at > self.last_seen + self._evidence_timeout() + 1.e-8
                and (not visible_pane or frame["t"] <= self.last_seen + self._evidence_timeout() + 1.e-8)):
            # 迟到首票后，两个截止前的包不能共同恢复旧锁。还要当前屏幕可见，
            # 且第二张照片确实来自截止后。明确的几何冲突仍交给控制器否决。
            identifiable = False
        cmd, _, _ = self.control.step(pose, delivered, measured_quad=identifiable)
        self.reason = cmd["reason"]
        if self.control.invalid or self.reason in ("lock_conflict", "safety_distance", "short_range",
                                                  "braking_margin", "recheck_timeout", "fit_depth_conflict",
                                                  "fit_direction_conflict"):
            return self.hold(self.reason)
        if late_first and (not self.control.rechecking or self.reason != "recheck_once"):
            # 只能成为首票，不能在过期时直接授权运动或因复核失败而延期。
            return self.hold("recheck_timeout")
        if late_first and self.stage == "APPROACH":
            self.approach_late = True
        elif self.approach_late and frame and self.control.rechecking:
            # 这次第二票未通过，不能再拿它作新首票。
            return self.hold("recheck_timeout")
        if self.control.rechecking:
            if frame:
                # 抵近沿用连续三次失败撤销。悬停时普通缺测、拟合不足或框歧义
                # 不证明已换窗，只能零速等到固定截止；明确几何矛盾仍累计。
                count = self.stage != "DOCKED" or conflict
                self.failures = self.failures + 1 if count and self.reason != "recheck_once" else 0
                boxed_vote = (self.reason == "recheck_once" and via == "yolo" and identifiable
                              and obs.get("precise") and self.control.first_match_at == t)
                if (self.stage == "DOCKED" and boxed_vote and frame.get("corner_source") == "stereo_lines"
                        and frame.get("stereo_only") is not True and self._stereo_measurement(frame)):
                    # 首张 YOLO 支持的双目实测已通过冻结窗位核对，可证明下一张
                    # 独立跟边的来源。只记曝光时刻，既不续锁也不延长身份时限。
                    self.last_supported = frame["t"]
                if boxed_vote and self.control.control.lock_valid(t):
                    # 新歧义清空票数。保留已核实精解争取的原地等待时间，不能
                    # 改写 last_seen 或续锁。再获首票也受原截止加一轮复核的硬上限。
                    self.review_until = min(t, self.last_seen + self._evidence_timeout()) + _VOTE_SPAN_S
            if self.failures >= 3:
                return self.hold("ambiguous_target")
            self.reason = "recheck_once" if self.control.first_match is not None else "ambiguous_wait"
            return _stop(self.reason)
        if pending:
            if self.stage == "DOCKED" and via == "yolo" and identifiable:
                self.last_supported = frame["t"]
            self.failures = 0
            self.review_until = None
            self.approach_late = False
            self.last_identity = self.last_seen = t
        if self.control.control.relocking:
            self.reason = "await_relock"
            return _stop(self.reason)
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
