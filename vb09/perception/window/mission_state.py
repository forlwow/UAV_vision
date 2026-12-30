"""E 版单窗任务共享状态、曝光证据和安全否决。阶段调度见 mission.py。"""
from collections import deque
from math import cos, radians

import numpy as np

from .guidance import _VOTE_SPAN_S, _guard_plane, _number, _same_plane, _vec, _wrap, _yaw
from .guidance_boxes import _iou
from .guidance_link import LIVE_OBSERVATION, FarConsensus, _range_only, _stop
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


class MissionState:
    """每次离线任务唯一的证据与时钟。预览只能否决旧包，不能代替送达帧授权。"""

    def __init__(self, settings, *, dry_run):
        self.observation_mode = dry_run
        if dry_run is not True and dry_run is not LIVE_OBSERVATION:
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

    def _record_identity(self, t, frame, obs, via, *, measured, measured_quad, rejected_fit):
        """更新已核验原窗的时间。几何反证和有限证据不能刷新跟边依据。"""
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
