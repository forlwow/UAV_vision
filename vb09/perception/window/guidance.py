"""单窗交接后的离线引导。只计算仿真期望速度，不连接设备或下发飞行指令。

每条已选、已关联的轨迹独占一个 WindowGuidance。坐标固定在局部世界，
X 右、Y 上、Z 初始水平前方，距离为米，时间为秒，偏航向右为正（度）。
仅用于空旷场地与竖直立面，不负责检查沿途净空或处理其他目标。
"""
from collections import deque
from math import atan2, cos, degrees, radians, sin, sqrt, tan

import numpy as np


_LOCK_MAX_AGE_S = 2.
# 失锁后仅保留刹停和原窗复核参照，同格观测中断还受任务端独立时限限制。
# 再过两个锁周期仍无首票则撤销授权。首票只在一次短暂复核窗口内有效。
_RELOCK_WAIT_S = 2. * _LOCK_MAX_AGE_S
_VOTE_SPAN_S = .65


def _number(x, default=None):
    if isinstance(x, (float, int, np.floating, np.integer)) and not isinstance(x, bool):
        if np.isfinite(x):
            return float(x)
    return default


def _vec(x, unit=False):
    try:
        a = np.asarray(x, dtype=float)
    except (ValueError, TypeError):
        return None
    if a.shape != (3,) or not np.isfinite(a).all() or np.max(np.abs(a)) > 1.e5:
        return None
    if unit:
        length = np.linalg.norm(a)
        return a / length if length > 1.e-6 else None
    return a


def _fit_conflict(obs, cfg, *, compensated=False):
    """带历史的观测在授权前检查共偏、时间和唯一性。兼容旧版无历史包。"""
    if "fit_evidence" not in obs:
        return False
    stamp = obs.get("capture_t", obs.get("t")) if compensated else obs.get("t")
    return not _valid_history(obs["fit_evidence"], _number(stamp), cfg)


def _valid_history(evidence, stamp, cfg):
    """运动前的身份比对和锁后信用使用同一组单调、去重且以本次曝光结尾的证据。"""
    if (not isinstance(evidence, dict) or evidence.get("conflict") is not False
            or type(evidence.get("new_view")) is not bool):
        return False
    stamps = evidence.get("stamps")
    return (isinstance(stamps, list) and cfg.min_hits <= len(stamps) <= cfg.fit_frames
            and all(_number(t) is not None for t in stamps) and stamps[-1] == stamp
            and all(a < b for a, b in zip(stamps, stamps[1:])))


def _guard_plane(obs, p):
    """粗引导另外保留自由解。它只能缩小安全余量，不能提供引导方向。"""
    if "guard_plane" not in obs:
        return None
    value = obs["guard_plane"]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("invalid_guard_plane")
    center, normal = _vec(value[0]), _vec(value[1], True)
    if center is None or normal is None or _vec(p) is None:
        raise ValueError("invalid_guard_plane")
    return center - p, normal


def _wrap(a):
    return (a + 180.) % 360. - 180.


def _yaw(v):
    return degrees(atan2(v[0], v[2]))


def _axes(angle):
    a = radians(angle)
    return np.array([sin(a), 0., cos(a)]), np.array([cos(a), 0., -sin(a)])


def _limit(v, bound):
    return v * min(1., bound / max(1.e-9, np.linalg.norm(v)))


def _same_plane(c, n, center, normal):
    return np.linalg.norm(c - center) <= .15 and n @ normal >= cos(radians(3.))


class WindowGuidance:
    """粗方向只用于取景，精定位后才消除到目标垂距的最后一段误差。"""

    def __init__(self, target_m=4., safety_m=3., brake_mps2=1.45, *, geometry=None, arrival_tol_m=.05,
                 hover=None):
        from .config import WindowConfig
        self.cfg = geometry or WindowConfig()
        if not (0. < safety_m < target_m < 100.) or not 0. < brake_mps2 <= 2.5:
            raise ValueError("invalid_standoff")
        self.target = target_m
        self.safety = safety_m
        self.brake = brake_mps2
        if not 0. < arrival_tol_m <= .05:
            raise ValueError("invalid_arrival_tolerance")
        self.arrival_tol = arrival_tol_m
        self.last_t = self.last_capture = None
        self.last_seen = None
        self.start = None
        self.headings = deque(maxlen=5)
        self.ranges = deque(maxlen=3)
        self.lock = None
        # 精锁只在有效期内可控。过期后保留最后一次可信窗位，只能否决或复核。
        self.identity = None
        # 从首次精锁到到位，用不随每拍滤波移动的参考限制累计漂移。
        # 仅作否决，重锁时也不能将其当成一个新观测。
        self.approach_reference = None
        # 到位首次确认的世界坐标只作永久身份上界，不能被后续弱跟踪逐帧拖走。
        # identity 和 lock 是有新精解时可校正的近期参照及运动授权。
        self.dock_reference = None
        self.relock_vote = None
        self.probe = None
        # 每次交接只允许一次远距补视角。缺帧、暂停、切回普通测距均不重置配额。
        self.far_probe = None
        self._arrival = deque(maxlen=5)
        self.settled = 0
        self.docked = False
        self.hover = hover

    def lock_valid(self, t):
        return self.lock is not None and 0. <= t - self.lock[0] <= _LOCK_MAX_AGE_S + 1.e-9

    @property
    def relocking(self):
        return self.identity is not None and self.lock is None

    def before_expiry(self, t, capture):
        """抵近和到位均按最后精锁计时。过期后，旧锁期内的曝光只可否决。"""
        if self.identity is None:
            return False
        deadline = self.identity[0] + _LOCK_MAX_AGE_S + 1.e-9
        return t > deadline and capture <= deadline

    def expire_lock(self, t):
        """即使本拍无图也使过期锁失效。原窗参照不再参与控制或低视差续锁。"""
        if self.hover is not None and self.lock is not None and not self.lock_valid(t):
            self.lock = None
            self.suspend()

    @property
    def arrival_votes(self):
        """近期窗口内仍有效的到位票，包括刚收到空拍而本拍不能到位的情况。"""
        return sum(self._arrival)

    def reset_arrival(self, gap=False):
        """空周期占一个位置。无效测量、转向和身份冲突清空累计证据。"""
        self.settled = 0
        if gap:
            self._arrival.append(False)
        else:
            self._arrival.clear()

    def _reset_views(self, keep_lock=False):
        self.reset_arrival()
        self.headings.clear()
        self.ranges.clear()
        self.probe = None
        if not keep_lock:
            self.lock = None

    def _stop(self, reason, reset=False):
        if reset:
            self._reset_views()
        else:
            self.reset_arrival()
        return dict(stage="hold", reason=reason, v=[0., 0., 0.], yaw_rate=0., arrived=False)

    def _direction(self, t, bearing, angle):
        # 在固定世界系滤波，避免相机转动使旧视角和新视角相抵。
        if angle is not None and abs(angle) < 70.:
            self.headings.append((t, bearing + angle))
        vals = [_wrap(h - bearing) for stamp, h in self.headings if t - stamp <= .85]
        if len(vals) < 2 or t - self.headings[-1][0] > .45:
            return None
        med = float(np.median(vals))
        if (np.median(np.abs(np.subtract(vals, med))) > 6.
                or abs(vals[-1] - med) > 10.):
            return None
        return med

    def within_approach(self, center, normal):
        """沿首次视线容许远距深度逐步纠正，垂直视线方向仍须在原格内。"""
        if self.approach_reference is None or self.dock_reference is not None:
            return True
        first, axis, ray = self.approach_reference
        diff = center - first
        along = float(diff @ ray)
        return (abs(along) <= self.cfg.max_jump_m and np.linalg.norm(diff - along * ray) <= .15
                and axis @ normal >= cos(radians(3.)))

    def _check_fit(self, obs, t, p, measured_ray, optical, z, *, commit=True):
        """视差只用于首次锁定。悬停时允许同窗小视差的新拟合继续复核。"""
        center, normal = _vec(obs.get("center")), _vec(obs.get("normal"), True)
        if center is None or normal is None:
            return None
        delta = center - p
        # 独立检测框和光轴深度核对拟合，不用拟合中心复核自己。
        if (abs(normal[1]) > .35 or delta @ measured_ray < .995 * np.linalg.norm(delta)
                or normal @ measured_ray > -.35 or delta @ optical <= 0.):
            raise ValueError("fit_direction_conflict")
        if z is not None and abs(delta @ optical - z) > max(.30, .10 * z):
            raise ValueError("fit_depth_conflict")
        sd = _number(obs.get("sigma_d"), np.inf)
        sa = _number(obs.get("sigma_a"), np.inf)
        hits = _number(obs.get("hits"), 0)
        parallax = _number(obs.get("parallax"), 0.)
        valid = (not obs.get("coarse_only") and not obs.get("identity_only")
                 and hits >= self.cfg.min_hits and 0. <= sd <= self.cfg.max_center_sigma_m
                 and 0. <= sa <= self.cfg.max_normal_sigma_deg)
        new = valid and obs.get("precise") and parallax >= self.cfg.min_parallax_deg
        if (valid or obs.get("identity_only")) and not self.within_approach(center, normal):
            raise ValueError("lock_conflict")
        if self.dock_reference is not None and valid:
            # 近期复核仍为 15 cm、3°。到位时固定的原格额外约束整段累计漂移，
            # 允许一分钟内有界的里程计误差，禁止逐帧小步换到相邻格。
            _, fixed_center, fixed_normal = self.dock_reference
            if (np.linalg.norm(center - fixed_center) > self.cfg.max_jump_m
                    or fixed_normal @ normal < cos(radians(3.))):
                raise ValueError("lock_conflict")
        if self.lock is not None:
            stamp, c, n = self.lock
            if (t - stamp <= _LOCK_MAX_AGE_S + 1.e-9 and valid and _same_plane(c, n, center, normal)):
                center = c * .6 + center * .4
                normal = _vec(n * .6 + normal * .4, True)
                new = True
            elif t - stamp > _LOCK_MAX_AGE_S + 1.e-9:
                if commit:
                    self.lock = None
            elif valid:
                # 新拟合即使单独合格，也不能在已有锁定冲突时换窗。
                raise ValueError("lock_conflict")
        if self.relocking and valid and not _same_plane(*self.identity[1:], center, normal):
            raise ValueError("lock_conflict")
        if new and commit:
            self.lock = (t, center, normal)
            if self.hover is not None:
                if self.approach_reference is None:
                    self.approach_reference = center.copy(), normal.copy(), delta / np.linalg.norm(delta)
                self.identity = self.lock
                self.relock_vote = None
            self.probe = None
        return center - p, normal, sd, sa, bool(new)

    def _clearance(self, delta, normal, v, dt, sd, sa):
        d = float(-delta @ normal)
        # 估计误差带是仿真策略的余量，按实际侧距计入角误差。
        alpha = radians(sa)
        tangent = sqrt(max(0., float(delta @ delta) - d*d))
        lower = d*cos(alpha) - tangent*sin(alpha) - sd
        closing = max(0., float(-v @ normal)) + np.linalg.norm(v) * sin(alpha)
        reserve = lower - self.safety - closing*dt - closing**2 / (2.*self.brake)
        return d, alpha, lower, reserve

    def guard_free_fit(self, obs, guard):
        """独立检查自由解。旧锁或粗方向的默认误差不能覆盖本次拟合的不确定度。"""
        sd, sa = _number(obs.get("sigma_d")), _number(obs.get("sigma_a"))
        if sd is None or sd < 0. or sa is None or not 0. <= sa <= 90.:
            raise ValueError("invalid_guard_plane")
        d, alpha, lower, reserve = self._clearance(*guard, np.asarray(obs["v"]), obs["dt"], sd, sa)
        if d <= self.safety:
            raise ValueError("safety_distance")
        if reserve <= .05:
            raise ValueError("braking_margin")
        return alpha, lower

    def _far_view(self, obs, fit, guard, across, yaw_error):
        """远距弱解只能用来补一小段横向基线。两个平面都必须独立通过制动检查。"""
        self.reset_arrival()
        if (self.hover is None or self.identity is not None or self.lock is not None
                or self.docked or self.relocking or self.approach_reference is not None
                or fit is None or guard is None or obs.get("identity_only")
                or _number(obs.get("hits"), 0) < max(5, self.cfg.min_hits)):
            return self._stop("await_verification")
        delta, normal, sd, sa, _ = fit
        if not (0. <= sd <= .5 and 0. <= sa <= 10.):
            return self._stop("await_verification")
        p, t, dt = np.asarray(obs["p"]), obs["t"], obs["dt"]
        speed = max(.30, float(np.linalg.norm(obs["v"])))
        stop = speed * dt + speed**2 / (2. * self.brake)
        for q, n in ((delta, normal), guard):
            _, _, lower, reserve = self._clearance(q, n, np.asarray(obs["v"]), dt, sd, sa)
            if reserve <= .05:
                return self._stop("braking_margin")
            if lower <= max(6., self.target + .85, self.safety + stop + .05):
                return self._stop("await_verification")
        consensus = obs.get("far_consensus") is True
        if self.far_probe is None:
            # 朝窗面正前方取景。近正视时任选一侧，后续不按每帧的噪声反向。
            sign = -1. if normal @ across < -sin(radians(sa)) else 1.
            length = np.linalg.norm(delta) * tan(radians(self.cfg.min_parallax_deg))
            stroke = .30 if consensus else float(np.clip(1.25 * length, .12, .30))
            self.far_probe = (t, p.copy(), sign * across, stroke, 0., consensus)
        start, origin, axis, length, used, directed = self.far_probe
        if (consensus or directed) and min(normal @ axis, guard[1] @ axis) <= sin(radians(sa)):
            return self._stop("await_verification")
        # 位移计和累计指令两者取大，静止录像或位姿漂移也不能无限走动。
        remaining = length - max(used, float((p - origin) @ axis))
        if t - start >= 1.6 or remaining <= .001 or abs(axis @ across) < .98:
            return self._stop("await_verification")
        rate = min(.30, remaining / dt)
        self.far_probe = (start, origin, axis, length, used + rate * dt, directed or consensus)
        velocity = across * (rate if axis @ across > 0. else -rate)
        feed = -degrees(float(velocity @ across) / np.linalg.norm(delta))
        cmd = dict(stage="probe", reason="far_baseline", v=velocity.tolist(),
                   yaw_rate=float(np.clip(2.6 * yaw_error + feed, -20., 20.)), arrived=False)
        if consensus:
            cmd["far_consensus"] = True
        return cmd

    def suspend(self):
        """只保留有期限的几何参照。清空到位、取景和悬停滤波历史。"""
        self._reset_views(keep_lock=True)
        self.relock_vote = None
        self.last_seen = None
        if self.hover is not None:
            self.hover.reset()

    def guard_reference(self, pose, *, relock=False):
        """无新图也核对刹停余量。超出运动锁期限后仅允许在重锁时限内停车复核。"""
        ref = self.identity if relock else self.lock
        limit = _LOCK_MAX_AGE_S + (_RELOCK_WAIT_S if relock else 0.)
        if ref is None:
            raise ValueError("recheck_timeout")
        deadline = ref[0] + limit
        if relock and self.relock_vote is not None and self.relock_vote[0] <= deadline + 1.e-9:
            # 首票必须在原期限内取得，后续空拍不能滚动延期。
            deadline = max(deadline, self.relock_vote[0] + _VOTE_SPAN_S)
        if pose["t"] > deadline + 1.e-9:
            raise ValueError("recheck_timeout")
        _, c, n = ref
        d, _, _, reserve = self._clearance(c - pose["p"], n, np.asarray(pose["v"]), pose["dt"], .15, 3.)
        if d <= self.safety:
            raise ValueError("safety_distance")
        if reserve <= .05:
            raise ValueError("braking_margin")

    def verify_reference(self, obs, previous, *, allow_identity=False):
        """先与冻结窗位复核，再比两帧原始精解。首帧不得移动或续期。"""
        p, z = np.asarray(obs["p"]), _number(obs.get("z"))
        fit = self._check_fit(obs, obs["t"], p, np.asarray(obs["box_ray"]),
                              np.asarray(obs["optical"]), z, commit=False)
        if fit is None or z is None or obs.get("coarse_only"):
            return None
        c, n = _vec(obs["center"]), _vec(obs["normal"], True)
        if not fit[-1]:
            # 仅可作原锁内的身份票。保留原来的中心、法向、锁时刻和到位门限。
            if not (allow_identity and obs.get("identity_only") is True
                    and obs.get("recheck_eligible") is True and not obs.get("precise")
                    and self.hover is not None and not self.docked and self.lock_valid(obs["t"])
                    and self.identity is not None and self.dock_reference is None
                    and 0. <= fit[2] <= self.cfg.max_center_sigma_m
                    and self.cfg.max_normal_sigma_deg < fit[3] <= self.cfg.recheck_sigma_deg
                    and _number(obs.get("hits"), 0) >= self.cfg.min_hits
                    and _number(obs.get("parallax"), 0.) >= self.cfg.min_parallax_deg):
                return None
            _, ref, axis = self.lock
            if not _same_plane(ref, axis, c, n) or not _same_plane(*self.identity[1:], c, n):
                raise ValueError("lock_conflict")
            if abs((p - ref) @ axis - self.target) > .65:
                return None
            ray = _vec(obs["box_ray"], True)
            optical = _vec(obs["optical"], True)
            if (ray is None or optical is None or ray @ optical < .5
                    or np.linalg.norm(p + ray * (z / (ray @ optical)) - ref) > .15):
                return None
        if previous is not None and not _same_plane(*previous, c, n):
            raise ValueError("lock_conflict")
        if self._clearance(c - p, n, np.asarray(obs["v"]), obs["dt"], fit[2], fit[3])[-1] <= .05:
            raise ValueError("braking_margin")
        if self.before_expiry(obs["t"], obs.get("capture_t", obs["t"])):
            return None
        return c, n

    def _relock(self, obs):
        """过期后需两次独立精解，各自匹配原窗，且两次原始解互相吻合。"""
        t = obs["t"]
        self.guard_reference(obs, relock=True)
        prior = self.relock_vote
        capture = obs.get("capture_t", t)
        if prior is not None and (self.before_expiry(t, prior[2])
                                  or t - prior[0] > _VOTE_SPAN_S + 1.e-9
                                  or not 0. < capture - prior[2] <= _VOTE_SPAN_S + 1.e-9):
            prior = None
        accepted = self.verify_reference(obs, prior[1] if prior is not None else None)
        self.relock_vote = None
        if accepted is None:
            return False
        if prior is not None:
            return True
        self.relock_vote = (t, accepted, capture)
        if self.docked:
            # 第一拍只初始化悬停死区的同向判据。锁和运动仍须第二个新曝光确认。
            c, n = accepted
            delta = c - obs["p"]
            heading = _yaw(-n)
            forward, right = _axes(heading)
            error = (-delta @ n - self.target, delta @ right, delta[1], _wrap(heading - obs["yaw"]))
            self.hover.reset()
            self.hover.step(t, error, forward, right, 0., False)
        return False

    def step(self, obs):
        """消费一个曝光时刻的观测。目标切换或里程计重置后须另建实例。

        t, dt, p, yaw, v, pose_ok 来自位姿估计。seen、ray 是同窗关联和
        去姿态后的中心射线。angle 为机位在窗右侧时为正的水平斜视角，
        z 为粗光轴深度。center、朝外 normal、sigma_d、sigma_a、hits、
        parallax、precise 来自当前联合拟合，缺测时不得重复旧帧凑帧数。
        """
        if not isinstance(obs, dict):
            return self._stop("invalid_observation", True)
        t, dt = _number(obs.get("t")), _number(obs.get("dt"))
        p, v = _vec(obs.get("p")), _vec(obs.get("v"))
        yaw = _number(obs.get("yaw"))
        if (t is None or dt is None or not 0. < dt <= .5
                or (self.last_t is not None and t <= self.last_t)):
            return self._stop("invalid_time", True)
        self.last_t = t
        self.expire_lock(t)
        if not obs.get("pose_ok") or p is None or v is None or yaw is None:
            return self._stop("invalid_pose", True)
        ray = _vec(obs.get("ray"), True)
        if self.start is None:
            self.start = p.copy()
        if self.last_seen is not None and t - self.last_seen > .65:
            # 只保留尚未过期的同窗参照。恢复后仍须用新图验证，不能据旧锁运动。
            self._reset_views(keep_lock=self.hover is not None
                              and self.lock is not None and t - self.lock[0] <= _LOCK_MAX_AGE_S + 1.e-9)
        if not obs.get("seen") or ray is None or abs(ray[1]) > .7:
            return self._stop("missing_target")
        self.last_seen = t
        bearing = _yaw(ray)
        look, across = _axes(bearing)
        yaw_error = _wrap(bearing - yaw)
        if abs(yaw_error) > 50.:
            return self._stop("outside_view", True)
        measured_ray = _vec(obs.get("box_ray", ray), True)
        optical = _vec(obs.get("optical", look), True)
        if measured_ray is None or optical is None or measured_ray @ optical < .50:
            return self._stop("invalid_ray")
        z = _number(obs.get("z"))
        if z is not None and not self.safety < z < 30.:
            return self._stop("short_range" if z <= self.safety else "invalid_range")
        try:
            guard = _guard_plane(obs, p)
            if guard is not None:
                raw_alpha, raw_lower = self.guard_free_fit(obs, guard)
                if z is None:
                    return self._stop("missing_range")
            capture = _number(obs.get("capture_t", t))
            if (capture is None or capture > t or
                    self.last_capture is not None and capture <= self.last_capture):
                self.relock_vote = None
                return self._stop("invalid_exposure")
            self.last_capture = capture
            if _fit_conflict(obs, self.cfg, compensated=True):
                self.relock_vote = None
                return self._stop("stereo_bias")
            if obs.get("far_guide"):
                if obs.get("coarse_only") is not True or obs.get("precise") is not False or z is None:
                    return self._stop("await_verification")
                fit = self._check_fit(obs, t, p, measured_ray, optical, z, commit=False)
                return self._far_view(obs, fit, guard, across, yaw_error)
            if self.relocking and not self._relock(obs):
                return self._stop("await_relock")
            fit = self._check_fit(obs, t, p, measured_ray, optical, z)
        except ValueError as exc:
            return self._stop(str(exc))
        if obs.get("identity_only"):
            # 弱法向不能用作引导方向。只允许本拍用独立测距和原锁走已有的 maintain。
            if not self.lock_valid(t) or self.docked or z is None:
                return self._stop("recheck_fit")
            fit = None
        no_plane = fit is None
        # 复核专用测量不得写入随后沿用的侧角与粗测距历史。
        side = None if obs.get("identity_only") else self._direction(t, bearing, _number(obs.get("angle")))
        if z is not None:
            # 校正相机俯仰和离轴视角，先转成局部世界点，降低滤波延迟。
            current = measured_ray * (z / (measured_ray @ optical))
            if not obs.get("identity_only"):
                self.ranges.append((t, p + current))
        depths = [(q - p) @ ray for stamp, q in self.ranges if t - stamp <= .45]
        distance = float(np.median(depths)) if depths else None
        fine = False
        if fit is not None:
            delta, normal, sd, sa, fine = fit
            if -(delta @ normal) <= self.safety:
                return self._stop("safety_distance")
            distance_to_plane = -delta @ normal
            # 粗定位由远及近收紧。远处只借大侧角决定方向，微调需更准。
            if distance_to_plane >= 7.:
                depth_limit, angle_limit = .5, 10.
            elif distance_to_plane >= 5.:
                depth_limit, angle_limit = .25, 5.
            else:
                depth_limit, angle_limit = .15, 3.
            if fine or (0. <= sd <= depth_limit and 0. <= sa <= angle_limit):
                heading = _yaw(-normal)
                side = _wrap(heading - bearing)
                distance = float(delta @ ray)
            else:
                fit = None
        # 已接近停靠点时，短暂缺拟合不能触发新探测。只用当帧测距和
        # 视线复核旧窗位以作低速修正，不刷新锁定时间，也不算到点证据。
        maintain = False
        if not fine and self.lock is not None:
            stamp, c, n = self.lock
            if t - stamp > _LOCK_MAX_AGE_S + 1.e-9:
                self.lock = None
            elif self.docked or abs(-(c - p) @ n - self.target) <= .65:
                if z is None or not 0. < z < 30.:
                    return self._stop("recheck_fit")
                old = c - p
                if np.linalg.norm(current - old) > .25:
                    return self._stop("recheck_fit")
                delta, normal = .8 * old + .2 * current, n
                heading = _yaw(-normal)
                sd, sa = .15, 3.
                distance = float(delta @ ray)
                maintain = True
        if not fine and not maintain and self.docked:
            return self._stop("await_verification")
        if obs.get("identity_only") and not maintain:
            return self._stop("recheck_fit")
        if fit is None and not maintain:
            if side is None and len(depths) < 2:
                return self._stop("estimate_heading")
            heading = bearing + (side or 0.)
            # 完全缺少法向时按交接视角范围再留 10° 余量，不能把斜距当垂距。
            sd, sa = .5, (50. if side is None else 10. if abs(side) > 25. else 5.)
            if distance is None:
                # 只在约定的空旷 7–10 m 交接区补取景。限制离初始点的位移，
                # 沿视线横轴移向正面，不沿视线推进，不把先验当测距。
                room = 1. - np.linalg.norm(p - self.start)
                if (side is None or abs(side) <= 12. or room < .08
                        or self.lock is not None or self.probe is not None):
                    return self._stop("missing_range")
                want = -np.sign(side) * min(.85, 1.5 * room) * across
                if v @ look > .10:
                    return self._stop("missing_range")
                velocity = _limit(v + _limit(want - v, 2.5 * dt), 1.3)
                rate = 2.6 * yaw_error - degrees(float(velocity @ across) / 8.)
                self.reset_arrival()
                return dict(stage="align", reason="view_only", v=velocity.tolist(),
                            yaw_rate=float(np.clip(rate, -20., 20.)), arrived=False)
            delta = ray * distance
            normal = -_axes(heading)[0]

        forward, right = _axes(heading)
        d, alpha, lower, reserve = self._clearance(delta, normal, v, dt, sd, sa)
        if guard is not None:
            lower = min(lower, raw_lower)
        if reserve <= .05:
            # 缺少一致粗角时仍按 50° 不确定度停车。只有无锁、同格有实测深度、
            # 尚在目标距离以外且按当前速度能刹住时，可在原地等候重新测角。
            if (self.hover is not None and no_plane and self.lock is None and not self.docked
                    and side is None and z is not None and z >= self.target):
                angle = _number(obs.get("angle"), 0.)
                speed = float(np.linalg.norm(v))
                direct = np.hypot(current[0], current[2]) * cos(radians(angle))
                stop = speed * dt + speed**2 / (2. * self.brake)
                if abs(angle) < 70. and min(direct, z) - sd - stop > self.safety + .05:
                    return self._stop("await_heading")
            return self._stop("braking_margin")
        if self.docked and self.hover is not None and (not fine or z is None):
            return self._stop("await_verification")

        lateral = float(delta @ right)
        up = float(ray[1] * distance)
        err = d - self.target
        turn = _wrap(heading - yaw)
        if fine or maintain:
            stage, reason = "refine", "current_fit"
            if maintain:
                stage, reason = "maintain", "recent_fit"
                up = float(delta[1])
            along = float(np.clip(err * 1.5, -.45, 1.3))
            cross = float(np.clip(lateral * 1.5, -1.3, 1.3))
            if abs(lateral) < .18 and abs(err) < .35:
                yaw_error = turn
            # 外框深度与玻璃可能有台阶差，留出部分验收余量，不写入场景偏置。
            within = (abs(err) <= .05 and abs(lateral) <= .10 and abs(up) <= .10
                      and abs(turn) <= 1. and np.linalg.norm(v) <= .14)
            if self.hover is not None and not self.docked:
                # 仅视觉抵近首次到位允许五拍中三次精解。当前拍必须亲自通过。
                if within and fine and z is not None:
                    self._arrival.append(True)
                    self.settled = sum(self._arrival)
                else:
                    self.reset_arrival(gap=within)
            else:
                self.settled = self.settled + 1 if fine and within else 0
        else:
            self.reset_arrival()
            stage, reason = "approach", "coarse_range"
            # 大角度时优先去掉横向偏差。角度误差跨过零时不反复换向。
            cross = 0.
            if side is not None and abs(side) > sa + 2.:
                stage, reason = "align", "signed_side"
                cross = float(np.clip(lateral, -1.25, 1.25))
            # 方向未知时只能用保守下界靠近粗观察线。已知方向的侧移
            # 不依赖正视，越接近目标垂距越需要精定位来接管。
            gap = (lower if side is None else d) - self.target
            along = min(1.3, 1.3 * max(0., gap - .45))
            if side is not None and abs(side) > 25.:
                along = min(along, .48)
            if gap < .85 and cross == 0.:
                stage, reason = "probe", "collect_views"
                if self.probe is None:
                    stroke, rate = (.08, .08) if abs(err) <= .30 else (.24, .20)
                    axis = right.copy()
                    if self.hover is not None and fit is not None and z is not None:
                        # 只在首次精锁前，利用实际较弱的角度轴选短基线。
                        pitch = _number(obs.get("sigma_pitch"), 0.)
                        azimuth = _number(obs.get("sigma_yaw"), 0.)
                        if (self.identity is None and pitch > 1.5 * max(azimuth, .5)
                                and abs(up) <= .12 and abs(err) < .85):
                            # 首次补视角通常发生在停靠点外 0.45–0.85 m，此时就应选轴。
                            # 上下取景比常规横移更短，同一次动作不反复改轴。
                            axis = np.array([0., -1. if up < -.03 else 1., 0.])
                            stroke, rate = .08, .08
                        elif self.identity is None and lateral < -.12:
                            axis = -axis
                    self.probe = (p.copy(), axis, stroke, rate)
                origin, axis, stroke, rate = self.probe
                move = float(np.clip((stroke - (p - origin) @ axis) * 1.5, 0., rate))
                cross = move * float(axis @ right)
                if axis[1]:
                    up = axis[1] * move / 1.5
        desired = along * forward + cross * right
        desired[1] = np.clip(1.5 * up, -.6, .6)
        desired = _limit(desired, .20 if maintain else 1.3)
        # 新速度本身也必须留出一个周期和刹停的余量。
        worst = max(0., float(-desired @ normal)) + np.linalg.norm(desired) * sin(alpha)
        if guard is not None:
            raw_closing = max(0., float(-desired @ guard[1])) + np.linalg.norm(desired) * sin(raw_alpha)
            worst = max(worst, raw_closing)
        max_close = self.brake * (sqrt(dt*dt + 2.*(lower - self.safety - .05)/self.brake) - dt)
        if self.docked and self.hover is not None:
            return self.hover.step(t, (err, lateral, up, turn), forward, right,
                                   max_close / (1. + sin(alpha)), self.settled >= 3)
        if worst > max_close:
            desired *= max_close / worst
        # 低速复核同时限制最终指令，避免当前速度较高时由速度反馈重新突破上限。
        velocity = _limit(v + _limit(desired - v, 2.5 * dt), .20 if maintain else 1.3)
        # 预补偿侧移造成的视线转动，机头先跟随目标，末段对齐窗面。
        feed = -degrees(float(velocity @ across) / max(1., distance))
        if (fine or maintain) and abs(lateral) < .18 and abs(err) < .35:
            feed = 0.
        rate = float(np.clip(2.6 * yaw_error + feed, -20., 20.))
        # 首次停车要收敛到更小的误差带。保持复核仍用三帧判据，避免边界反复切换。
        arrived = self.settled >= 3 and (self.docked or abs(err) <= self.arrival_tol)
        if arrived:
            if not self.docked and self.hover is not None:
                self.dock_reference = self.identity
            self.docked = True
            stage, reason = "arrived", "verified"
        return dict(stage=stage, reason=reason, v=velocity.tolist(), yaw_rate=rate,
                    arrived=bool(arrived))
