"""窗户离线任务状态机。只处理像素结果和位姿，不打开设备或接收网络指令。"""
from collections import deque
from math import cos, radians

import numpy as np

from .guidance import _VOTE_SPAN_S, _fit_conflict, _guard_plane, _limit, _number, _same_plane, _vec, _wrap, _yaw
from .guidance_boxes import _iou
from .guidance_link import Approach, FarConsensus, _far_support_valid, _range_only, _stop, compensate
from .hover import WindowHover, landmark_hold
from .landmark import WindowLandmark
from .review_wait import ReviewWait


_CONFLICTS = ("slant_conflict", "stereo_line_conflict", "stereo_bias")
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


def _limited_evidence(frame):
    """只支持身份或粗取景的观测不能给原窗精复核提供独立证据。"""
    obs = frame.get("obs") or {}
    return bool(frame.get("partial_review") or obs.get("coarse_only") or obs.get("identity_only"))


def _handoff_distance(obs, cfg):
    """远距拟合只能否决交接，不能把区间外的单拍测距改成合格。"""
    distance = plane_distance(obs)
    if obs and obs.get("far_guide"):
        if distance is None or not cfg.handoff_min_m <= distance <= cfg.handoff_max_m:
            return None
        distance = plane_distance(dict(obs, center=None, normal=None))
    return distance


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
        self.landmark = WindowLandmark(settings)
        self.prediction_after = self.motion_after = self.advance_after = -np.inf
        self.stage, self.reason = "PATROL", "search"
        self.hits = 0
        self.control = None
        self.confirmed = self.last_seen = self.ready_at = None
        self.last_visible = self.last_identity = self.last_supported = None
        self.identity_capture = None
        self.ready_point = None
        self.ranges = deque(maxlen=3)
        self.origin = None
        self.attempt = 1
        self.last_packet = None
        self.failures = 0
        self.conflict_at = None
        self.review_until = None
        self.approach_late = False
        self._reset_recovery()

    def _reset_recovery(self):
        self.review_wait = ReviewWait(self.cfg)
        self.far_consensus = FarConsensus(self.cfg.geometry(), self.cfg.max_age_s)
        self._brake_until = None
        self._resume_last = self._partial_vote = None
        self.resume_limited = False

    @property
    def brake_waiting(self):
        return bool(self._brake_until is not None and self.stage == "APPROACH"
                    and self.control is not None and self.control.rechecking)

    def hold(self, reason):
        self._reset_recovery()
        self.landmark.invalidate()
        self.stage, self.reason = "HOLD", reason
        self.control = None
        self.confirmed = self.ready_at = None
        return _stop(reason)

    def select(self, stamp):
        if self.stage != "SELECT":
            raise ValueError("not_selecting")
        self._reset_recovery()
        self.stage, self.reason = "OBSERVE", "selected"
        self.landmark = WindowLandmark(self.cfg)
        self.prediction_after = self.motion_after = self.advance_after = stamp
        self.last_seen = stamp
        self.last_visible = self.last_identity = self.last_supported = None
        self.identity_capture = None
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
        self._reset_recovery()
        self.landmark.invalidate()
        self.last_visible = self.last_identity = self.last_supported = None
        self.identity_capture = None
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
        # 刹停复核中的首票只在本轮配对时临时支持第二张，不能写回常规跟踪时钟。
        supported = self.control.first_capture if self.brake_waiting else self.last_supported
        if (self.stage not in ("APPROACH", "DOCKED") or self.control is None
                or supported is None
                or not 0. < frame["t"] - supported <= min(1., self.cfg.lost_timeout) + 1.e-9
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
        cfg = self.control.control.cfg if self.control else self.cfg.geometry()
        edges = np.roll(quads, -1, axis=1) - quads
        step = np.roll(edges, -1, axis=1)
        if (np.min(np.linalg.norm(edges, axis=2)) < cfg.min_edge_px
                or np.any(edges[:, :, 0] * step[:, :, 1] <= edges[:, :, 1] * step[:, :, 0])):
            return False
        valid = np.isfinite(disp) & (disp >= cfg.min_disp_px)
        return (np.min(dx) >= cfg.min_disp_px and np.max(np.abs(dy)) <= min(2., cfg.max_y_px)
                and valid.sum() >= 3 and np.all(np.abs(disp[valid] - dx[valid]) <= 1.6))

    def unsafe(self, obs):
        z = _number(obs.get("z"))
        if z is not None and z <= self.cfg.safety_min_m:
            return "short_range"
        d = plane_distance(obs)
        guard = _guard_plane(obs, obs.get("p"))
        if ((d is not None and d <= self.cfg.safety_min_m)
                or (guard is not None and -guard[0] @ guard[1] <= self.cfg.safety_min_m)):
            return "safety_distance"
        return None

    def veto_prediction(self, frame):
        """反证从曝光开始生效。迟到的旧好图不能在下一拍恢复短时移动。"""
        if not frame:
            return
        obs = frame.get("obs") or {}
        if self.stage in ("PENDING", "APPROACH") and (not self.control or self.control.control.identity is None):
            self.far_consensus.observe(frame)
        if (self.stage in ("PENDING", "APPROACH")
                and (_range_only(obs) or obs.get("far_guide") and not frame.get("far_strict_range"))):
            # 原单帧视差不合格。即使联合解可补基线，也不能放行比它更早的前进指令。
            # 这是对推进的否决。连续两张同格的远距测量仍能相互确认短侧移。
            # 真正的身份冲突在下方写入 motion_after，所有动作都受它限制。
            self.advance_after = max(self.advance_after, frame["t"])
        if (self.stage == "PENDING" and self.ready_point is not None
                and frame["via"] in ("yolo", "stereo") and obs.get("seen")
                and self._stereo_point(obs) is not None and not self._matches_ready(obs, strict=False)):
            # 已有交接参照但尚无精锁。不能让冲突图之前的包在下一拍启动。
            self.conflict_at = max(self.conflict_at or frame["t"], frame["t"])
            self.ranges.clear()
        # 旧包可能恰在本拍完成抵近。先记当前画面的反证，避免跨阶段丢失。
        if self.stage not in ("APPROACH", "DOCKED") or self.control is None:
            return
        center, normal = _vec(obs.get("center")), _vec(obs.get("normal"), True)
        guide = self.control.control
        inconsistent = False
        if frame.get("fit_reason") == "fit":
            inconsistent = (center is None or normal is None or not guide.within_approach(center, normal) or
                            guide.identity is not None and not _same_plane(*guide.identity[1:], center, normal))
            if not inconsistent and guide.dock_reference is not None:
                # 与控制器一致，实测可跟随连续的小幅里程计漂移。无新测量时额外
                # 受首次到位 15 cm 约束，禁止用平滑后的锁掩盖本帧越界。
                _, fixed, axis = guide.dock_reference
                if not _same_plane(fixed, axis, center, normal):
                    self.prediction_after = max(self.prediction_after, frame["t"])
                inconsistent = (np.linalg.norm(center - fixed) > guide.cfg.max_jump_m
                                or normal @ axis < cos(radians(3.)))
        if (frame["via"] in ("ambiguous", "tentative")
                or inconsistent or frame.get("fit_reason") in _CONFLICTS + _REJECT_FIT
                or (frame["via"] in ("yolo", "stereo") and obs.get("seen")
                    and obs.get("z") is not None and not self.control.matches_identity(obs))):
            self.prediction_after = max(self.prediction_after, frame["t"])
            self.motion_after = max(self.motion_after, frame["t"])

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
        if self.brake_waiting:
            return self.cfg.lost_timeout
        return self.review_wait.budget(self.stage, self.last_seen)

    def pane_support(self, pose):
        """仅为关联提供搜索范围。靠近末段还要核对运动锁、机位和朝向。"""
        lm = self.landmark
        if (self.stage not in ("APPROACH", "DOCKED") or not lm.tick(pose)
                or lm.corners_world is None or not lm.trusted(self._evidence_timeout())):
            return {}
        if self.stage == "DOCKED":
            return (dict(stable_pane=True, trusted_corners=lm.corners_world)
                    if lm.fixed is not None else {})
        if self.control is None or self.control.rechecking or not self._near_locked(pose):
            return {}
        return dict(near_locked=True, trusted_corners=lm.corners_world)

    def _near_locked(self, pose):
        lm = self.landmark
        if (lm.accepted < self.cfg.min_hits or not self.control.control.lock_valid(pose["t"])
                or np.linalg.norm(pose["v"]) > .14):
            return False
        _, c, n = lm.reference
        delta = c - pose["p"]
        d = float(-delta @ n)
        return (_same_plane(c, n, *self.control.control.lock[1:])
                and abs(d - self.cfg.target_m) <= .15 and np.linalg.norm(delta + d*n) <= .15
                and abs(_wrap(_yaw(-n) - pose["yaw"])) <= 3.)

    def _brake_window(self, pose):
        """已有两次到位证据才可延长原地等待。原锁、位姿和近端几何逐拍重查。"""
        cfg, t = self.cfg, pose["t"]
        if self.stage != "APPROACH" or cfg.brake_recovery_s <= cfg.lost_timeout:
            return True
        lm = self.landmark
        if lm.corners_world is None or not lm.trusted() or not self._near_locked(pose):
            if self.brake_waiting:
                return False
            self._brake_until = None
            return True
        if not self.control.rechecking:
            until = self.last_seen + cfg.brake_recovery_s
            if self.control.control.settled >= 2 and lm.trusted(cfg.lost_timeout):
                self._brake_until = until
            elif self._brake_until is not None and until > self._brake_until:
                # 较新的普通观测替代了此前的到位证据，不能套用旧的等待期限。
                self._brake_until = None
        if self._brake_until is None:
            return True
        if t > self._brake_until + 1.e-9:
            if self.brake_waiting:
                return False
            self._brake_until = None
        elif not self.control.rechecking and t > self.last_seen + cfg.lost_timeout + 1.e-9:
            # 连续空拍也只能原地等，恢复时需要两张新图。
            return self.control.suspend()
        return True

    def _brake_evidence(self, frame, now):
        """首票须有检测框，第二票可由原窗独立双目跟边。两拍都复核真实双目中心。"""
        if (_limited_evidence(frame) or frame.get("weak_ambiguity")
                or frame["t"] <= self.last_seen):
            return False
        if frame["via"] == "stereo":
            link = self.control
            if (link.first_match is None or not 0. < now - link.first_match_at <= _VOTE_SPAN_S
                    or not 0. < frame["t"] - link.first_capture <= _VOTE_SPAN_S
                    or frame.get("fit_reason") != "fit" or not frame["obs"].get("precise")):
                return False
        elif not self._boxed_fit(frame):
            return False
        point = self._stereo_point(frame["obs"])
        return point is not None and np.linalg.norm(point - self.landmark.reference[1]) <= .15

    def _partial_first(self, frame):
        """局部检测框只在已刹停的抵近复核中提供首票候选，不能投到位票。"""
        obs = frame["obs"]
        return (self.stage == "APPROACH" and self.control.rechecking and not self.brake_waiting
                and self.control.first_match is None and frame["via"] == "yolo"
                and frame["t"] > self.motion_after and not frame.get("weak_ambiguity")
                and frame.get("fit_reason") == "fit" and frame.get("corner_source") == "stereo_lines"
                and frame.get("followed_edges") is True and not frame.get("stereo_only")
                and not obs.get("identity_only") and not obs.get("coarse_only")
                and self._stereo_measurement(frame))

    def _limit_approach(self, cmd, dt):
        """复行后以实际输出为上限起点，只缩小当前指令。反向或刚刹停时从零算。"""
        cfg = self.cfg
        v, rate = np.asarray(cmd["v"]), cmd["yaw_rate"]
        speed, yaw = cfg.max_speed_mps, cfg.max_yaw_dps
        if self._resume_last is not None:
            prev, turn = self._resume_last
            prior_speed = np.linalg.norm(prev) if v @ prev > 0. else 0.
            prior_yaw = abs(turn) if rate * turn > 0. else 0.
            speed = min(speed, prior_speed + dt * cfg.resume_accel_mps2)
            yaw = min(yaw, prior_yaw + dt * cfg.resume_yaw_accel_dps2)
            self.resume_limited = bool(min(np.linalg.norm(v), cfg.max_speed_mps) > speed
                                       or min(abs(rate), cfg.max_yaw_dps) > yaw)
        v, rate = _limit(v, speed), float(np.clip(rate, -yaw, yaw))
        if self._resume_last is not None:
            self._resume_last = v, rate
        cmd["v"], cmd["yaw_rate"] = v.tolist(), rate
        return cmd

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
        return (not _limited_evidence(frame) and frame.get("via") == "yolo"
                and frame.get("corner_source") == "stereo_lines"
                and frame.get("stereo_only") is not True and frame.get("fit_reason") == "fit"
                and obs.get("seen") and obs.get("precise") and self._stereo_measurement(frame))

    def _pair_support(self, frame):
        """两次曝光分别核对原始双目中心，防止拟合平面掩盖单帧深度错误。"""
        if (not self.landmark.valid or self.landmark.fixed is None or not frame
                or frame.get("weak_ambiguity") or not self._boxed_fit(frame)):
            return False
        point = self._stereo_point(frame["obs"])
        return point is not None and np.linalg.norm(point - self.landmark.fixed[1]) <= .15

    def _identity_pair(self, pose, frame):
        """过期后两张新精解可证明曾见到同格。遇到更新的框歧义时只记身份，禁止重锁。"""
        link = self.control
        if (self.stage != "DOCKED" or not link.rechecking or not link.control.relocking
                or link.first_match is None or self.last_supported != link.first_capture
                or self.identity_capture != link.first_capture or not self._pair_support(frame)
                or not 0. < frame["t"] - link.first_capture <= _VOTE_SPAN_S
                or not 0. < pose["t"] - link.first_match_at <= _VOTE_SPAN_S
                or not self.last_seen < frame["t"] < pose["t"]
                or link.control.before_expiry(pose["t"], link.first_capture)):
            return False
        obs = frame["obs"]
        if not link.matches_identity(obs) or self.unsafe(obs):
            return False
        current = compensate(obs, pose)
        if not link.matches_identity(current):
            return False
        verified = link.control.verify_reference(current, link.first_match)
        if verified is None:
            return False
        fixed = self.landmark.fixed[1:]
        return all(_same_plane(*fixed, *ref) for ref in (link.first_match, verified))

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
            unsafe = self.unsafe(obs)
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
            if (_limited_evidence(item) or item.get("via") != "yolo" or item.get("corner_source") != "stereo_lines"
                    or item.get("fit_reason") != "collect" or not obs.get("seen")
                    or obs.get("precise") or obs.get("center") is not None or obs.get("normal") is not None
                    or type(item.get("seq")) is not int or _number(item.get("t")) is None
                    or item["seq"] <= previous[0] or item["t"] <= max(self.last_seen, previous[1])
                    or item["t"] > deadline + 1.e-9 or _number(obs.get("t")) != item["t"]
                    or not 0. <= pose["t"] - item["t"] <= self.cfg.max_age_s + 1.e-9
                    or not self._stereo_measurement(item) or not self.control.matches_identity(obs)
                    or self.unsafe(obs)):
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
            if (other["via"] in ("ambiguous", "tentative") or other.get("partial_review")
                    or (other.get("obs") or {}).get("identity_only")
                    or other.get("fit_reason") in _CONFLICTS + _REJECT_FIT):
                return
            obs = other.get("obs")
            if (other["via"] != "yolo" or other.get("raw_quad") is None
                    or not obs or not obs.get("seen") or _number(obs.get("z")) is None):
                continue
            unsafe = self.unsafe(obs)
            if unsafe:
                raise ValueError(unsafe)
            if obs.get("far_guide") or _range_only(obs):
                # 被新曝光覆盖的粗解没有延长原窗身份的权限。
                continue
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

    def update(self, pose, frame, *, visible_pane=True, visible_conflict=False, auxiliary=(), requests=(),
               prediction_veto=False, preview_ambiguous=False):
        """frame 为刚送达的新采集帧或 None。每个控制周期重新计算，缺测不可沿用速度。"""
        self.resume_limited = False
        previous_seen = self.last_seen
        cmd = self._update(pose, frame, visible_pane, visible_conflict, auxiliary, requests,
                           prediction_veto, preview_ambiguous)
        # 额外等待的起点一定是控制端实际接纳的、带独立测距的同格曝光。
        # 交接时允许已通过多帧区间校验的粗测距，不由预览图和复核首票续期。
        if (frame and self.stage in ("READY", "PENDING", "APPROACH")
                and self.last_seen == pose["t"] and self.last_seen != previous_seen
                and self.last_packet == (frame.get("seq"), frame.get("t"))
                and frame.get("via") == "yolo" and frame.get("fit_reason") in _VALID_FIT
                and not visible_conflict and not frame.get("weak_ambiguity")
                and not frame.get("partial_review") and self._stereo_measurement(frame)
                and (not self.control or not self.control.rechecking)):
            d = plane_distance(frame.get("obs"))
            if d is not None:
                self.review_wait.observe(pose, d)
        # 所有抵近出口均经过这里。空拍和反证即使提前返回，也要撤掉复行时的速度余量。
        return self._limit_approach(cmd, pose["dt"]) if self.stage == "APPROACH" else cmd

    def _update(self, pose, frame, visible_pane, visible_conflict, auxiliary, requests,
                prediction_veto, preview_ambiguous):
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
        self.landmark.tick(pose)
        self.review_wait.check(pose)
        if not self.landmark.valid:
            self.review_wait.enabled = False
        # 同批较早的曝光也可能进入迟到双帧或复行检查。统一在分流前标记反证。
        if auxiliary:
            auxiliary = tuple(dict(item, fit_reason="stereo_bias")
                              if _fit_conflict(item.get("obs") or {}, self.cfg) else item for item in auxiliary)
        gap = frame is None and not auxiliary
        previous = self.last_packet
        if self._fresh(frame, t):
            # 非 FPV 回放也可直接给观测包。不能让旧的 fit 标记覆盖新的共偏反证。
            if _fit_conflict(frame.get("obs") or {}, self.cfg):
                frame = dict(frame, fit_reason="stereo_bias")
            self.veto_prediction(frame)
            if frame.get("weak_ambiguity") or frame.get("via") == "ambiguous":
                self.landmark.weaken(frame["seq"], frame["t"])
            gap = (not auxiliary and frame.get("via") == "lost" and not (frame.get("obs") or {}).get("seen")
                   and frame.get("fit_reason") not in _REJECT_FIT + _CONFLICTS)
            if auxiliary and not visible_conflict:
                try:
                    self._auxiliary_seen(pose, frame, auxiliary)
                except ValueError as exc:
                    return self.hold(str(exc))
            self.last_packet = (frame["seq"], frame["t"])
        else:
            frame = None
        if not self._brake_window(pose):
            return self.hold("recheck_timeout")
        obs = frame["obs"] if frame else None
        via = frame["via"] if frame else None
        visible = bool(obs and obs["seen"] and via in ("yolo", "stereo"))
        measured = visible and (via == "yolo" or self._stereo_follow(frame))
        partial_first = bool(self.control and self.control.first_capture is not None
                             and self.control.first_capture == self._partial_vote)
        if frame and frame.get("weak_ambiguity_reason") == "continuous_row":
            # 有四边支持的碎框只保留原关联，不能发令、续期或充当复核票。
            self.motion_after = max(self.motion_after, frame["t"])
            self.prediction_after = max(self.prediction_after, frame["t"])
            measured = False
            via = "lost"
        if measured and frame.get("partial_review"):
            measured = visible_pane and np.linalg.norm(pose["v"]) <= .16 and self._partial_first(frame)
        elif measured and partial_first:
            # 不能把两次弱证据拼成一次恢复。第二票必须是当下可见的完整双目。
            measured = (visible_pane and frame["t"] > self.motion_after and not frame.get("weak_ambiguity")
                        and not _limited_evidence(frame) and frame.get("fit_reason") == "fit"
                        and self._stereo_measurement(frame))
        elif measured and obs.get("identity_only"):
            measured = self.stage == "APPROACH" and self.control.rechecking and not self.brake_waiting
        measured_quad = measured and frame.get("raw_quad") is not None
        if visible:
            self.last_visible = t
        if self.stage == "PENDING" and t - self.confirmed > cfg.confirm_timeout_s + 1.e-9:
            return self.hold("confirmation_expired")
        budget = self._evidence_timeout()
        deadline = self.last_seen + budget
        extended = (self.stage in ("PENDING", "APPROACH") and not self.brake_waiting
                    and budget > cfg.lost_timeout and t > self.last_seen + cfg.lost_timeout + 1.e-8)
        if self.stage == "APPROACH":
            # 只延长冻结参照的比对时间。运动锁仍按原期限过期，复行必须有两张新图。
            self.control.review_deadline = deadline if extended else None
            if extended and not self.control.rechecking and not self.control.suspend():
                return self.hold("recheck_timeout")
        if self.control and self.control.rechecking:
            first = self.control.first_match_at
            if first is not None and not partial_first and first <= deadline + 1.e-8:
                # 即使下一拍无包也给首票一次完整复核窗口。原有几何参照仍须有效。
                deadline = max(deadline, first + _VOTE_SPAN_S)
            if self.review_until is not None:
                deadline = max(deadline, self.review_until)
        extra_wait = self.brake_waiting and t > deadline + 1.e-8
        if self.brake_waiting:
            # 首票不延长本轮刹停的固定截止时间。
            deadline = self._brake_until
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
        if visible_conflict:
            self.prediction_after = self.motion_after = t
        if visible and (self.stage == "PENDING" or self.control is not None
                        or conflict or visible_conflict):
            unsafe = self.unsafe(obs)
            if unsafe:
                return self.hold(unsafe)
        if (measured_quad and self.stage in ("PENDING", "APPROACH") and visible_pane
                and not conflict and frame["t"] < self.advance_after and frame["t"] > self.motion_after
                and (self.conflict_at is None or frame["t"] > self.conflict_at)
                and (self.control is None or not self.control.rechecking and self.control.control.identity is None)):
            # 预览禁止推进时，只有送达包自身已形成同格方向共识才考虑横移。
            lateral = self.far_consensus.lateral(frame, pose, self.ready_point, self.confirmed)
            if lateral is not None:
                obs = lateral
                frame = dict(frame, obs=obs)
        if (self.stage in ("PENDING", "APPROACH") and measured_quad and not obs.get("far_guide")
                and frame["t"] < self.advance_after and not conflict and not visible_conflict
                and frame.get("fit_reason") in _VALID_FIT):
            # 新图仅支持侧移时，较早的普通帧不得启动、写锁、投票或推进。
            if self.control is not None:
                # 丢弃观测，仍逐拍校验位姿、锁的时限及制动余量。
                paused, _, _ = self.control.step(pose)
                if paused["reason"] != "await_fresh_frame":
                    return self.hold(paused["reason"])
            self.reason = "await_verification"
            return _stop(self.reason)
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
            if ((frame["t"] < self.motion_after
                 or self.conflict_at is not None and frame["t"] <= self.conflict_at)
                    and via != "ambiguous" and not conflict):
                self.reason = "await_pane"
                return _stop(self.reason)
            # 视差存在反证时，仅凭同格、同世界系、原始双目测量保留等待资格。
            # 单个远距深度可以波动，横向越界、跨格或缺少右图佐证都不允许延时。
            paired = (measured_quad and via == "yolo" and not frame.get("weak_ambiguity")
                      and not frame.get("partial_review") and not obs.get("identity_only")
                      and not obs.get("far_guide") and self._stereo_measurement(frame))
            if (paired and frame.get("fit_reason") == "disparity_conflict" and self._matches_ready(obs)):
                self.last_identity = self.last_seen = max(self.last_seen, frame["t"])
                self.reason = "await_stereo_range"
                return _stop(self.reason)
            if (measured_quad and frame.get("fit_reason") in ("slant_conflict", "stereo_bias")
                    and self._matches_ready(obs, strict=not (paired and frame.get("fit_reason") == "stereo_bias"))):
                # 同一格的瞬时斜角冲突或视差偏差只允许原地等候，绝不拿冲突帧的距离交接。
                # 清除旧证据，K 的截止时间不变。多格歧义和左右边线冲突仍直接退出。
                self.conflict_at = max(self.conflict_at or frame["t"], frame["t"])
                self.ranges.clear()
                if frame.get("fit_reason") != "stereo_bias" or paired:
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
            if preview_ambiguous and not auxiliary:
                try:
                    if self._identity_pair(pose, frame):
                        # 只记最后看见同格的曝光时刻。下方 suspend 清掉所有票据，
                        # 不改原精解、窗位信用、过期锁或重锁硬截止。
                        self.last_identity = self.last_seen = frame["t"]
                except ValueError as exc:
                    return self.hold(str(exc))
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
        if (measured_quad and not obs.get("identity_only") and not obs.get("far_guide") and not _range_only(obs)
                and _number(obs.get("z")) is not None
                and not (self.control and (self.control.rechecking
                         or self.control.control.before_expiry(t, frame["t"])))):
            # 匹配框只能说明当前可见。多帧拟合冲突时，只有独立双目中心与冻结
            # 参照重合，才有资格保留原窗身份。这类观测始终不投到位票，不续精锁。
            needs_check = self.control and (rejected_fit or self.control.control.identity is not None
                                            or self.control.coarse is not None
                                            or self.control.confirmed_point is not None)
            if not needs_check or self.control.matches_identity(obs):
                if not rejected_fit or self.control and frame.get("fit_reason") == "current_view_conflict":
                    self.last_identity = self.last_seen = t
                if via == "yolo" and not rejected_fit and not _limited_evidence(frame):
                    self.last_supported = frame["t"]
        if self.stage in ("OBSERVE", "READY", "PENDING"):
            # 明确冲突或被拒绝的几何不能把待确认状态滚动成 READY。
            if rejected_fit and frame.get("fit_reason") in _REJECT_FIT:
                self.ranges.clear()
            d = _handoff_distance(obs, cfg) if measured and not rejected_fit else None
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
            if (_range_only(obs) or obs.get("far_guide") and not _far_support_valid(obs, t, cfg.lost_timeout)):
                # 保留单拍交接测距，等有运动资格的新曝光再交接。K 的截止时间不变。
                self.reason = "await_verification"
                return _stop(self.reason)
            self.control = Approach(dry_run=True, switch_m=cfg.target_m, safety_m=cfg.safety_min_m,
                                    max_age_s=cfg.max_age_s, geometry=cfg.geometry(),
                                    brake_mps2=cfg.brake_mps2, arrival_tol_m=cfg.arrival_tol_m,
                                    hover=WindowHover(cfg))
            if obs.get("far_guide"):
                self.control.confirmed_point = self.ready_point.copy()
            self.stage = "APPROACH"
        if frame and (not measured or rejected_fit):
            self.control.control.reset_arrival()
            # 当帧四角和独立双目中心仍对得上时，多帧残差超限只算空拍。
            # 上一票最多保留 0.65 s，不能用本拍完成、延长或更新它。
            # 真正的弱空拍才可保留首票。拿到了双目实测但没通过身份或几何检查，
            # 仍按原规则撤销首票，不能把反证当作缺测。
            weak_gap = (self.stage == "DOCKED" and frame.get("weak_ambiguity") and via == "lost"
                        and gap and not visible_conflict)
            if (not measured_quad or self.last_identity != t) and not weak_gap:
                self.control.control.relock_vote = None
            if self.control.rechecking and (self.stage != "DOCKED" or via not in ("lost", "flow")
                                            or frame.get("weak_ambiguity") and not weak_gap):
                self.control.suspend()
        delivered = [(frame["seq"], obs)] if measured and not rejected_fit else []
        pending = self.control.rechecking
        identifiable = measured_quad and not rejected_fit
        if identifiable and obs.get("far_guide"):
            identifiable = (visible_pane and self.stage == "APPROACH" and not self.brake_waiting
                            and frame["t"] > self.motion_after and frame["fit_reason"] == "fit"
                            and via == "yolo" and not frame.get("partial_review")
                            and not frame.get("weak_ambiguity") and not frame.get("stereo_only")
                            and self._matches_ready(obs, strict=False) and self._stereo_measurement(frame))
        if pending and identifiable and (extended or self.control.coarse is None
                                         and self.control.confirmed_review is not None):
            # 超过基础期限或首步只获得方向时，不能靠过期位置自行运动。
            # 两次独立的完整双目还必须与当前画面一致。
            identifiable = (visible_pane and frame["t"] > self.motion_after and via == "yolo"
                            and not _limited_evidence(frame) and not frame.get("weak_ambiguity")
                            and self._stereo_measurement(frame))
        if self.brake_waiting and identifiable:
            identifiable = self._brake_evidence(frame, t)
            if extra_wait or via == "stereo":
                # 仅在延时段或借用首票做双目跟踪时增加当前画面核验。常规时限内
                # 的两张带框精解仍按原规则核对，最新反证始终否决旧帧运动。
                identifiable = identifiable and visible_pane and frame["t"] > self.motion_after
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
                if self.reason == "recheck_once" and frame.get("partial_review"):
                    self._partial_vote = self.control.first_capture
                # 仅近端刹停和到位悬停允许用零速等到固定截止，明确几何矛盾仍累计。
                # 稳定原窗只缺双目解时，允许零速等至固定期限。多格或几何反证仍计入失败。
                missing_range = (budget > cfg.lost_timeout and not visible_conflict
                                 and via in ("yolo", "lost", "flow", "stereo")
                                 and frame.get("fit_reason") in ("disparity_conflict", "no_quad", "few_matches"))
                count = (self.stage != "DOCKED" and not self.brake_waiting and not missing_range) or conflict
                self.failures = self.failures + 1 if count and self.reason != "recheck_once" else 0
                boxed_vote = (self.reason == "recheck_once" and via == "yolo" and identifiable
                              and not _limited_evidence(frame)
                              and obs.get("precise") and self.control.first_match_at == t)
                if (self.stage == "DOCKED" and boxed_vote and frame.get("corner_source") == "stereo_lines"
                        and frame.get("stereo_only") is not True and self._stereo_measurement(frame)):
                    # 首张 YOLO 支持的双目实测已通过冻结窗位核对，可证明下一张
                    # 独立跟边的来源。只记曝光时刻，既不续锁也不延长身份时限。
                    self.last_supported = frame["t"]
                    self.identity_capture = frame["t"] if self._pair_support(frame) else None
                if boxed_vote and not self.brake_waiting and self.control.control.lock_valid(t):
                    # 新歧义清空票数。保留已核实精解争取的原地等待时间，不能
                    # 改写 last_seen 或续锁。再获首票也受原截止加一轮复核的硬上限。
                    self.review_until = min(t, self.last_seen + self._evidence_timeout()) + _VOTE_SPAN_S
            if self.failures >= 3:
                return self.hold("ambiguous_target")
            self.reason = "recheck_once" if self.control.first_match is not None else "ambiguous_wait"
            return _stop(self.reason)
        if pending:
            if self.stage == "APPROACH":
                self._brake_until = None
                self._resume_last = np.zeros(3), 0.
            if self.stage == "DOCKED" and via == "yolo" and identifiable and not _limited_evidence(frame):
                self.last_supported = frame["t"]
            self.failures = 0
            self.review_until = None
            self.approach_late = False
            self.last_identity = self.last_seen = t
        if self.control.control.relocking:
            self.reason = "await_relock"
            return _stop(self.reason)
        guide = self.control.control
        if identifiable and not _limited_evidence(frame) and guide.identity is not None and guide.identity[0] == t:
            self.landmark.accept(frame, guide.identity, docked=guide.docked,
                                 dock_reference=guide.dock_reference)
        # 引导器首次到位时已经冻结参照。先同步阶段并无条件刹停，不能让
        # 到位前计算的残余速度在旧包否决分支造成内外阶段不一致。
        if self.stage == "APPROACH" and cmd["arrived"]:
            self._reset_recovery()
            self.stage = "DOCKED"
            self.veto_prediction(frame)
            return dict(_stop(self.reason), stage="maintain", arrived=True)
        # 粗引导同样受当前画面否决。不能在尚无精锁时凭冲突前的旧包移动。
        if frame and frame["t"] < self.motion_after and (any(cmd["v"]) or cmd["yaw_rate"]):
            self.reason = "await_verification"
            return _stop(self.reason)
        if self.stage == "DOCKED":
            if "hover_axes" in cmd:
                return cmd
            # 缺测只能在授权有效且没有几何冲突的短窗口内沿窗面限速保持。
            # 拒收包、重锁、冲突复核及到期都不得使用此分支。
            if (gap and self.reason == "await_fresh_frame" and not prediction_veto
                    and not visible_conflict and self.landmark.reference is not None
                    and self.landmark.reference[0] > self.prediction_after):
                predicted = landmark_hold(self.landmark, pose, guide)
                if predicted is not None:
                    self.reason = predicted["reason"]
                    return predicted
            self.reason = "await_verification"
            return _stop(self.reason)
        return cmd
