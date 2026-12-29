"""单次选窗的长期记忆。预测、局部跟边和未通过控制复核的观测都不能续期。"""
from math import acos, cos, degrees, exp, isfinite, radians

import numpy as np

from .guidance import _LOCK_MAX_AGE_S, _number, _same_plane, _valid_history, _vec, _wrap
from .guidance_boxes import _pane_quad
from .pose import _rotation_step


def _plane(value):
    """复制控制端已平滑的解，避免二次滤波和外部数组原地改写参照。"""
    stamp, center, normal = value
    center, normal = _vec(center), _vec(normal, True)
    if _number(stamp) is None or center is None or normal is None:
        raise ValueError("bad_landmark")
    center = center.copy()
    center.setflags(write=False)
    normal.setflags(write=False)
    return float(stamp), center, normal


class WindowLandmark:
    """只供检索和有时限的预测。trusted 不是运动授权，也不替代控制器的制动检查。"""

    def __init__(self, settings):
        self.settings = settings
        self.cfg = settings.geometry()
        self.fixed = self.reference = None
        self._corners = self._corner_t = self._size = None
        self._pose = self._origin = None
        self._last_seq = self._weak_seq = -1
        self._weak_t = -np.inf
        self._credit = self.pose_confidence = 0.
        self.accepted = 0
        self.valid = True
        self.sigma_d = self.sigma_a = np.inf

    def invalidate(self):
        """坐标系中断或明确换窗后，不能靠旧包自行复活。"""
        self.valid = False
        self._credit = self.pose_confidence = 0.
        self.reference = self.fixed = self._corners = None

    def tick(self, pose):
        """每个控制周期调用一次。异常只使本模型停用，由任务层独立决定接管。"""
        if not self.valid:
            return False
        try:
            t = _number(pose["t"])
            stamp = _number(pose.get("pose_t", t))
            q = _number(pose.get("quality", 1.))
            origin = pose.get("world_id"), pose.get("reset_id")
            p, v, yaw = _vec(pose["p"]), _vec(pose["v"]), _number(pose["yaw"])
            if (pose.get("pose_ok") is not True or pose.get("reset") or p is None or v is None
                    or yaw is None or q is None or not .65 <= q <= 1. or t is None or stamp is None
                    or not -1.e-6 <= t - stamp <= .12 or np.linalg.norm(v) > self.cfg.max_pose_speed_mps):
                raise ValueError("bad_pose")
            # 像素系右下前，世界系右上前。单个矩阵 det 为负，前后两拍的相对旋转 det 为正。
            rot = None
            if "R" in pose:
                rot = np.array(pose["R"], dtype=float)
                if (rot.shape != (3, 3) or not np.isfinite(rot).all()
                        or not np.allclose(rot.T @ rot, np.eye(3), atol=1.e-5) or np.linalg.det(rot) >= 0.):
                    raise ValueError("bad_rotation")
            if self._pose is not None:
                last, pos, velocity, heading, previous = self._pose
                dt = t - last
                # 越过缺口不能继续使用旧坐标。正常平移则扣除速度积分后再查突跳。
                jump = np.linalg.norm(p - pos - .5 * dt * (v + velocity))
                # 图像关联和控制可能在同一拍各调用一次，完全相同的旋转不重复求角度。
                turn = abs(_wrap(yaw - heading))
                if previous is not None and not np.array_equal(previous, rot):
                    if rot is None:
                        raise ValueError("missing_rotation")
                    turn = max(turn, degrees(_rotation_step(previous, rot)))
                if (origin != self._origin or not 0. <= dt <= .5
                        or jump > self.cfg.max_odom_delta_m
                        or np.linalg.norm(p - pos) > self.cfg.max_pose_speed_mps * dt + 1.e-8
                        or turn > self.cfg.max_pose_rate_dps * dt + 1.e-8):
                    raise ValueError("pose_jump")
            self._pose = (t, p.copy(), v.copy(), yaw, rot)
            self._origin, self.pose_confidence = origin, q
            return True
        except (TypeError, ValueError, KeyError, OverflowError, AttributeError):
            self.invalidate()
            return False

    @property
    def source_seq(self):
        return self._last_seq if self.reference is not None else None

    @property
    def age(self):
        return self._pose[0] - self.reference[0] if self.reference is not None else np.inf

    @property
    def _horizon(self):
        # 放宽原地等待不等于旧四角仍可信。三秒后只接受新实测重新建锁。
        return min(3., self.settings.hover_recovery_s) if self.fixed is not None else _LOCK_MAX_AGE_S

    @property
    def corners_world(self):
        """近期平面更新不能替更早的实测角点刷新时间戳。"""
        if self._corners is not None and self._pose[0] - self._corner_t <= self._horizon + 1.e-9:
            return self._corners
        return None

    @property
    def identity_confidence(self):
        return self._credit * exp(-self.age / (3. * _LOCK_MAX_AGE_S))

    @property
    def geometry_confidence(self):
        # 量纲归一后的支持度，不是统计概率。反复看到同一视图不能让误差降至零。
        bound = max(self.sigma_d / self.cfg.max_center_sigma_m, self.sigma_a / self.cfg.max_normal_sigma_deg)
        return max(0., 1. - .5 * bound) * exp(-self.age / (3. * _LOCK_MAX_AGE_S))

    def trusted(self, max_age_s=_LOCK_MAX_AGE_S):
        limit = _number(max_age_s)
        return bool(self.valid and limit is not None and limit > 0.
                    and self.age <= min(limit, self._horizon) + 1.e-9
                    and self.pose_confidence >= .65 and self.identity_confidence >= .5
                    and self.geometry_confidence >= .35)

    def weaken(self, seq, stamp):
        """屏幕和传输队列可先后报告同一歧义，按独立曝光只扣一次。"""
        stamp = _number(stamp)
        if (not self.valid or self._pose is None or type(seq) is not int or stamp is None
                or seq <= max(self._last_seq, self._weak_seq) or not self._weak_t < stamp <= self._pose[0]
                or self.reference is not None and stamp <= self.reference[0]):
            return False
        self._weak_seq, self._weak_t = seq, stamp
        self._credit = max(0., self._credit - .08)
        return True

    def _checked_corners(self, frame, center, normal):
        world = np.asarray(frame["corners_world_m"], dtype=float)
        if (world.shape != (4, 3) or not np.isfinite(world).all()
                or np.linalg.norm(world.mean(axis=0) - center) > .02
                or np.max(np.abs((world - center) @ normal)) > .02):
            raise ValueError("invalid_corners")
        edges = np.roll(world, -1, axis=0) - world
        size = np.linalg.norm(edges, axis=1)
        if (np.min(size) < .01 or np.any(np.cross(edges, np.roll(edges, -1, axis=0)) @ normal <= 0.)
                or not np.allclose(size[:2], size[2:], rtol=.05)
                or self._size is not None and not np.allclose(size[:2], self._size, rtol=.15)):
            raise ValueError("changed_extent")
        return world.copy(), size[:2]

    def _fresh_fraction(self, obs, stamp):
        """独立新视角至多一票。原地滚动解只计入尚未消费的新曝光比例。"""
        if "fit_evidence" not in obs:
            return 1.  # 兼容未携带滚动拟合历史的观测。
        evidence = obs["fit_evidence"]
        if not _valid_history(evidence, stamp, self.cfg):
            raise ValueError("invalid_fit_evidence")
        stamps = evidence["stamps"]
        if self.reference is None or evidence["new_view"]:
            return 1.
        return sum(t > self.reference[0] for t in stamps) / len(stamps)

    def accept(self, frame, identity, *, docked=False, dock_reference=None):
        """仅在本拍控制器已提交精锁时调用。identity 时间为控制时刻，记忆年龄按曝光算。"""
        if not self.valid or self._pose is None:
            return False
        try:
            now = self._pose[0]
            seq, stamp, obs = frame["seq"], _number(frame["t"]), frame["obs"]
            if (type(seq) is not int or seq <= max(self._last_seq, self._weak_seq)
                    or stamp is None or stamp <= self._weak_t or not 0. <= now - stamp <= self.settings.max_age_s + 1.e-9
                    or self.reference is not None and stamp <= self.reference[0]
                    or frame.get("via") != "yolo" or frame.get("weak_ambiguity") or frame.get("stereo_only")
                    or frame.get("partial_review") or obs.get("identity_only") or obs.get("coarse_only")
                    or frame.get("fit_reason") != "fit" or frame.get("raw_quad") is None
                    or obs.get("seen") is not True or obs.get("pose_ok") is not True or obs.get("reset")
                    or (obs.get("world_id"), obs.get("reset_id")) != self._origin
                    or _number(obs.get("t")) != stamp or _number(obs.get("hits"), 0.) < self.cfg.min_hits
                    or _number(obs.get("z"), 0.) <= self.settings.safety_min_m):
                return False
            # 图片边界由观测端核对。此处复查有限性、尺寸、凸性和左上起顺时针的角序。
            _pane_quad(frame["raw_quad"], (np.inf, np.inf))
            sd, sa = _number(obs["sigma_d"]), _number(obs["sigma_a"])
            if (sd is None or not 0. <= sd <= self.cfg.max_center_sigma_m
                    or sa is None or not 0. <= sa <= self.cfg.max_normal_sigma_deg):
                return False
            fresh = self._fresh_fraction(obs, stamp)
            when, c, n = _plane(identity)
            _, raw, normal = _plane((stamp, obs["center"], obs["normal"]))
            if when != now or not _same_plane(c, n, raw, normal):
                return False
            fixed = self.fixed
            if fixed is None and docked:
                fixed = _plane(dock_reference if dock_reference is not None else identity)
            if self.reference is not None and not _same_plane(*self.reference[1:], c, n):
                return False
            precise = (obs.get("precise") and _number(obs.get("parallax"), 0.) >= self.cfg.min_parallax_deg)
            if not precise and (self.reference is None or self.age > _LOCK_MAX_AGE_S):
                return False
            corners = None
            if precise and frame.get("corners_world_m") is not None and frame.get("anchor_updated") is not False:
                corners, size = self._checked_corners(frame, raw, normal)
            if fixed is not None:
                # 累计漂移只影响检索。超过 15 cm 仍需当前实测四角和已核实的格宽，
                # 最多容许原格短边的 40%，且不能突破原控制器的固定参照上限。
                limit = .15
                if self._size is not None:
                    limit = min(self.cfg.max_jump_m if corners is not None else .15,
                                .40 * min(self._size))
                if (fixed[2] @ n < cos(radians(3.)) or np.linalg.norm(c - fixed[1]) > limit
                        or np.linalg.norm(raw - fixed[1]) > limit):
                    return False
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
            return False

        # 位置和法向已由精锁做过一次平滑。单视图的不确定度与本次创新量取保守值。
        self.sigma_d = max(sd, float(np.linalg.norm(c - raw)))
        self.sigma_a = max(sa, degrees(acos(float(np.clip(n @ normal, -1., 1.)))))
        if corners is not None:
            corners.setflags(write=False)
            self._corner_t, self._corners = stamp, corners
            if self._size is None:
                self._size = size
        # 采样密度再高也至少需要 min_fit_span_s，长时间中断后重新积累支持。
        gap = stamp - self.reference[0] if self.reference is not None else np.inf
        weight = min(1., gap * (self.cfg.min_hits - 1) / self.cfg.min_fit_span_s)
        if gap > self._horizon:
            self._credit = 0.
        self._credit = min(1., self._credit + fresh * weight / self.cfg.min_hits)
        self.fixed, self.reference = fixed, (stamp, c, n)
        self.accepted += 1
        self._last_seq = seq
        return True

    def status(self):
        return dict(valid=self.valid, accepted=self.accepted, docked=self.fixed is not None,
                    trusted=self.trusted(), age_s=self.age if isfinite(self.age) else None,
                    source_seq=self.source_seq,
                    corner_age_s=None if self._corners is None else self._pose[0] - self._corner_t,
                    fixed_offset_m=(None if self.fixed is None else
                                    float(np.linalg.norm(self.fixed[1] - self.reference[1]))),
                    identity_confidence=self.identity_confidence, geometry_confidence=self.geometry_confidence,
                    pose_confidence=self.pose_confidence,
                    sigma_d=self.sigma_d if isfinite(self.sigma_d) else None,
                    sigma_a=self.sigma_a if isfinite(self.sigma_a) else None)
