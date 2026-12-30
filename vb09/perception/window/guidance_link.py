"""单窗仿真交接。曝光和控制共用一个单调时钟及局部坐标系，不发送指令。"""
import numpy as np

from .coarse_direction import FarConsensus
from .guidance import (WindowGuidance, _LOCK_MAX_AGE_S, _VOTE_SPAN_S, _fit_conflict, _guard_plane,
                       _number, _valid_history, _vec, _wrap, _yaw)


# 唯一在线入口只运行视觉估计，不能启用盲飞。布尔 False 仍一律拒绝。
LIVE_OBSERVATION = object()


def _stop(reason):
    return dict(stage="hold", reason=reason, v=[0., 0., 0.], yaw_rate=0., arrived=False)


def _range_only(obs):
    """交接用的单拍粗距没有拟合窗面，不可在抵近阶段充当普通观测。"""
    return bool(obs.get("coarse_only") and obs.get("center") is None)


def _far_support_valid(obs, now, timeout):
    """传输时间也计入严格观测的年龄。支持帧不得晚于这次联合解的曝光。"""
    stamp = _number(obs.get("far_strict_t"))
    return stamp is not None and now - timeout - 1.e-9 <= stamp <= obs["t"]


def _optical(pose):
    r = np.asarray(pose["R"], dtype=float)
    if (r.shape != (3, 3) or not np.isfinite(r).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1.e-5)
            or np.linalg.det(r) > 0.):
        raise ValueError("invalid_rotation")
    return r[:, 2]


def compensate(exposure, pose):
    """只把历史观测投到现在。实测框与拟合的中心射线保持独立。"""
    data = dict(exposure)
    for key in ("t", "dt", "p", "yaw", "v", "pose_ok", "R", "pose_t", "quality",
                "visual", "baro", "world_id", "reset_id"):
        data.pop(key, None)
        if key in pose:
            data[key] = pose[key]
    data["capture_t"] = exposure["t"]
    if not data.get("seen"):
        return data
    src = _vec(exposure.get("p"))
    dst = _vec(pose.get("p"))
    raw = _vec(exposure.get("box_ray", exposure.get("ray")), True)
    optical = _vec(exposure.get("optical"), True)
    if src is None or dst is None or raw is None or optical is None or raw @ optical < .50:
        raise ValueError("invalid_exposure")
    now = _optical(pose)
    z = _number(exposure.get("z"))
    if z is None and exposure.get("z") is not None:
        raise ValueError("invalid_depth")
    if z is not None:
        if not 0. < z < 30.:
            raise ValueError("invalid_depth")
        measured = src - dst + raw * (z / (raw @ optical))
        ray = _vec(measured, True)
        z = float(measured @ now)
    else:
        # 无独立深度时不能借拟合结果伪造粗距，平移过大也不能沿用旧射线。
        if np.linalg.norm(dst - src) > .12:
            raise ValueError("uncompensated_motion")
        ray = raw
    if ray is None or ray @ now < .50:
        raise ValueError("outside_view")
    angle = _number(exposure.get("angle"))
    if angle is not None:
        angle = _wrap(angle + _yaw(raw) - _yaw(ray))
    center = _vec(exposure.get("center"))
    fitted = ray if center is None else _vec(center - dst, True)
    if fitted is None:
        raise ValueError("invalid_center")
    data.update(box_ray=ray.tolist(), optical=now.tolist(), z=z, angle=angle, ray=fitted.tolist())
    return data


class Approach:
    """每个任务从一次人工确认开始。只消费本周期实际送达的估计及当前本地位姿。

    视觉段运行独立 4 m 模拟引导。只有显式给出 blind_target_m 才允许冻结。
    一旦进入盲段，永远不再消费图像或换窗。里程计变更必须另开任务。
    """

    def __init__(self, *, dry_run, blind_target_m=None, switch_m=4., safety_m=3., max_age_s=.45,
                 brake_mps2=1.45, geometry=None, arrival_tol_m=.05, hover=None):
        if dry_run is LIVE_OBSERVATION and blind_target_m is not None:
            raise ValueError("no_live_blind")
        if (dry_run is not True and dry_run is not LIVE_OBSERVATION) or not 0. < max_age_s <= .5:
            raise ValueError("offline_only_or_bad_age")
        self.control = WindowGuidance(switch_m, safety_m, brake_mps2, geometry=geometry,
                                      arrival_tol_m=arrival_tol_m, hover=hover)
        self.terminal = None
        if blind_target_m is not None:
            from .guidance_blind import BlindTerminal
            self.terminal = BlindTerminal(target_m=blind_target_m, switch_m=switch_m, dry_run=True)
        self.max_age = max_age_s
        self.last_time = self.last_capture = None
        self.origin = None
        self.invalid = False
        self.turning = False
        self.rechecking = False
        self.review_deadline = None
        self.first_match = self.first_match_at = self.first_capture = None
        # 仅用于确认中途短时丢失后看到的仍是原窗，禁止拿它代替精解或推进。
        self.coarse = None
        # K 后首包只够侧移时，仍用 K 前实测点否决错格。它不授予复行资格。
        self.confirmed_point = None
        # 首次短侧移若来自被降级的严格包，停车后可对照 K 前原点复核。
        # 只保留原点和首次曝光时间，不能拿它作测距、运动或身份续期。
        self.confirmed_review = None
        self.require_heading = False

    def suspend(self):
        """已确认的视觉任务暂遇歧义。保留原目标作比较，禁止用预估推进。"""
        # 到位精锁过期后只可用冻结窗位原地复核，不能退回粗引导。
        ref = self.control.dock_reference if self.control.docked else self.coarse or self.confirmed_review
        if self.blind or (self.control.lock is None and ref is None):
            return False
        if not self.rechecking:
            self.control.suspend()
            self.rechecking = True
        self.first_match = self.first_match_at = self.first_capture = None
        return True

    @staticmethod
    def _point(obs):
        ray = np.asarray(obs["box_ray"])
        return np.asarray(obs["p"]) + ray * (obs["z"] / (ray @ obs["optical"]))

    def matches_identity(self, obs):
        """独立双目中心只用于身份计时，禁止在此更新姿态、精锁或复核票。"""
        ref = self.control.identity if self.control.identity is not None else self.coarse
        point = self.confirmed_point if ref is None else ref[1]
        if (point is None or obs.get("pose_ok") is not True or obs.get("reset")
                or (obs.get("world_id"), obs.get("reset_id")) != self.origin):
            return False
        ray = _vec(obs.get("box_ray"), True)
        axis = _vec(obs.get("optical"), True)
        z, p = _number(obs.get("z")), _vec(obs.get("p"))
        if (ray is None or axis is None or ray @ axis < .5 or p is None or z is None
                or not self.control.safety < z < 30.):
            return False
        diff = p + ray * (z / (ray @ axis)) - point
        along = float(diff @ ray)
        if np.linalg.norm(diff - along * ray) > .15:
            return False
        if abs(along) <= max(.3, .1 * z):
            return True
        # 先侧移补基线时，前后两次粗距可能落在 K 前同格测量的两侧。
        # 不以其中一个深度极值替代原选窗点。仅允许新的完整多帧结果独立
        # 对上该点，原始距离仍用于制动和控制，不能据此续精锁或复行。
        stamp = _number(obs.get("capture_t", obs.get("t")))
        center = _vec(obs.get("center"))
        evidence = obs.get("fit_evidence")
        if (self.confirmed_point is None or self.coarse is None or self.rechecking
                or self.control.identity is not None or self.control.lock is not None or self.control.relocking or z < 7.
                or obs.get("coarse_only") or obs.get("identity_only") or obs.get("far_guide")
                or center is None or np.linalg.norm(center - self.confirmed_point) > .15
                or stamp is None or not 0. < stamp - self.coarse[0] <= self.control.cfg.lost_timeout
                or not _valid_history(evidence, stamp, self.control.cfg)):
            return False
        for offset in (point - self.confirmed_point, point + diff - self.confirmed_point):
            depth = float(offset @ ray)
            if abs(depth) > .1 * z or np.linalg.norm(offset - depth * ray) > .15:
                return False
        return True

    def _review_expired(self, ref, t):
        # 额外时限只供静止比对，精锁本身的有效期由 expire_lock 独立控制。
        if ref is None:
            return True
        limit = ref[0] + _LOCK_MAX_AGE_S
        if self.rechecking and self.review_deadline is not None:
            limit = max(limit, min(self.review_deadline, ref[0] + 4.))
        return t > limit + 1.e-9

    def _same_pane(self, obs, previous=None):
        """比较独立双目深度与世界系横向偏差。冻结点仅用于否决，不参与控制。"""
        # 首次精锁前没有 verify_reference 兜底。粗引导既不能续期身份，
        # 也不能为歧义后的复行投票，拒绝后由 _reject 清掉已有首票。
        if obs.get("z") is None or obs.get("coarse_only"):
            return None
        lock = self.control.lock
        ref = lock if lock is not None else self.coarse
        if self.rechecking and ref is None:
            ref = self.confirmed_review
        if self._review_expired(ref, obs["t"]):
            return None
        p = np.asarray(obs["p"])
        ray = np.asarray(obs["box_ray"])
        fit = self.control._check_fit(obs, obs["t"], p, ray, np.asarray(obs["optical"]), obs["z"],
                                      commit=False)
        if self.control.docked and (fit is None or not fit[-1]):
            return None
        point = self._point(obs)
        for center in (ref[1], previous[0] if previous is not None else None):
            if center is None:
                continue
            diff = point - center
            along = float(diff @ ray)
            if abs(along) > max(.3, .1 * obs["z"]) or np.linalg.norm(diff - along * ray) > .15:
                raise ValueError("lock_conflict")
        heading = None
        if self.require_heading:
            # 仅用新曝光形成世界系朝向共识。没有方向时双目深度不能代替它。
            angle = _number(obs.get("angle"))
            if fit is not None and fit[-1]:
                heading = _yaw(-fit[1])
            elif angle is not None and abs(angle) < 70.:
                heading = _yaw(ray) + angle
            if heading is None or (previous is not None and abs(_wrap(heading - previous[1])) > 6.):
                return None
        return point, heading, obs["t"]

    def corroborates(self, exposure, pose):
        """同拍被更新的空帧覆盖的实测只能证明身份，绝不更新控制器状态。"""
        if (self.rechecking or self.invalid or self.blind or exposure.get("pose_ok") is not True
                or exposure.get("reset") or (exposure.get("world_id"), exposure.get("reset_id")) != self.origin):
            return False
        current = compensate(exposure, pose)
        if current.get("z") is None:
            return False
        if current["z"] <= self.control.safety:
            raise ValueError("short_range")
        guard = _guard_plane(current, np.asarray(pose["p"]))
        if guard is not None and -guard[0] @ guard[1] <= self.control.safety:
            raise ValueError("safety_distance")
        # 较新的粗测距也不能让旧锁期的辅助包续期。上述安全检查和同格否决仍生效。
        return (self._same_pane(current) is not None
                and not self.control.before_expiry(current["t"], current["capture_t"]))

    @property
    def blind(self):
        return self.terminal is not None and self.terminal.active

    def _reject(self, reason, seq=None, *, gap=False):
        self.control.reset_arrival(gap=gap)
        if not gap and reason != "recheck_once":
            self.first_match = self.first_match_at = self.first_capture = None
            self.control.relock_vote = None
        return _stop(reason), seq, False

    def step(self, pose, delivered=(), *, measured_quad=False):
        """返回本周期模拟命令、采用的帧号和冻结事件，帧号只用于回放追溯。"""
        if self.blind:
            return self.terminal.step(pose), None, False
        if not isinstance(pose, dict):
            self.invalid = True
            return self._reject("restart_after_pose_loss")
        t = _number(pose.get("t"))
        stamp = _number(pose.get("pose_t", t))
        quality = _number(pose.get("quality", 1.))
        dt = _number(pose.get("dt"))
        ids = pose.get("world_id"), pose.get("reset_id")
        if self.origin is None:
            self.origin = ids
        if (self.invalid or ids != self.origin or pose.get("pose_ok") is not True or t is None
                or stamp is None or not -1.e-6 <= t - stamp <= .12
                or quality is None or not .65 <= quality <= 1.
                or dt is None or not 0. < dt <= .5 or pose.get("reset")
                or (self.last_time is not None and not 0. < t - self.last_time <= .5)
                or _vec(pose.get("p")) is None or _vec(pose.get("v")) is None
                or _number(pose.get("yaw")) is None):
            self.invalid = True
            return self._reject("restart_after_pose_loss")
        self.last_time = t
        docked = self.control.dock_reference is not None
        if self.first_capture is not None and self.control.before_expiry(t, self.first_capture):
            # 即将撤掉运动锁。跨锁周期的首票也失效，后续必须重新取得两张精解。
            self.first_match = self.first_match_at = self.first_capture = None
        if self.rechecking and not docked:
            ref = self.control.identity or self.coarse or self.confirmed_review
            if self._review_expired(ref, t):
                return self._reject("recheck_timeout")
        self.control.expire_lock(t)
        if docked or self.control.relocking or self.rechecking and self.control.lock is not None:
            # 到位后即使没有观测也用健康的当前位姿检查距离及刹停余量。
            try:
                self.control.guard_reference(pose, relock=self.control.relocking)
            except ValueError as exc:
                return self._reject(str(exc))
        valid = []
        for seq, obs in delivered:
            if not isinstance(obs, dict):
                continue
            stamp = _number(obs.get("t"))
            if (stamp is not None and 0. <= t - stamp <= self.max_age + 1.e-9
                    and (self.last_capture is None or stamp > self.last_capture)
                    and (obs.get("world_id"), obs.get("reset_id")) == ids
                    and obs.get("pose_ok") is True and not obs.get("reset")):
                valid.append((stamp, seq, obs))
        if not valid:
            # 乱序、断包和未抵达都不能重复上一条速度或凑够交接证据。
            return self._reject("await_fresh_frame", gap=not delivered)
        self.last_capture, seq, obs = max(valid, key=lambda v: v[0])
        try:
            current = compensate(obs, pose)
            guard = _guard_plane(current, np.asarray(pose["p"]))
            if guard is not None:
                self.control.guard_free_fit(current, guard)
        except (TypeError, KeyError, ValueError) as exc:
            return self._reject(str(exc), seq)
        prior = self.coarse
        if current.get("seen"):
            # 偏轴取景也受保护。历史深度已经按相对位姿补偿至本控制周期。
            if current.get("z") is not None and current["z"] <= self.control.safety:
                return self._reject("short_range", seq)
            center, normal = _vec(current.get("center")), _vec(current.get("normal"), True)
            if (center is not None and normal is not None
                    and (np.asarray(pose["p"]) - center) @ normal <= self.control.safety):
                return self._reject("safety_distance", seq)
            if _fit_conflict(obs, self.control.cfg):
                return self._reject("stereo_bias", seq)
            if _range_only(obs):
                return self._reject("await_verification", seq)
            turn = _wrap(_yaw(current["box_ray"]) - pose["yaw"])
            if abs(turn) > 50.:
                return self._reject("outside_view", seq)
            # 机头取景会在控制器正式消费前返回，不能绕过首次精锁的累计偏移保护。
            if (center is not None and normal is not None and not self.control.within_approach(center, normal)):
                try:
                    self.control.verify_reference(current, None)
                except ValueError as exc:
                    return self._reject(str(exc), seq)
                return self._reject("await_verification", seq)
            if (self.control.hover is not None and self.control.identity is None
                    and (prior is not None or self.confirmed_point is not None)
                    and not self.rechecking and measured_quad and current.get("z") is not None
                    and (not self.matches_identity(obs) or not self.matches_identity(current))):
                # 首次精锁前也不能把偏移的独立测距写成下一拍的粗窗位。
                return self._reject("await_stereo_range", seq)
            if (self.control.identity is not None and measured_quad and current.get("z") is not None
                    and (not self.matches_identity(obs) or not self.matches_identity(current))):
                # 同窗粗证据不合时只停车，绝不更新参照、取景或投票。
                # 完整精解反对原窗仍按原有硬冲突处理。
                try:
                    self.control.verify_reference(current, None)
                    self.control.guard_reference(pose, relock=self.control.relocking)
                except ValueError as exc:
                    return self._reject(str(exc), seq)
                return self._reject("await_stereo_range", seq)
            if current.get("far_guide"):
                # 只允许当前可见的整格在精锁前补基线。不可转成复核票、粗窗位或取景转向。
                if (self.rechecking or self.require_heading or not measured_quad or docked
                        or self.control.identity is not None or self.terminal is not None
                        or not _far_support_valid(obs, t, self.control.cfg.lost_timeout)):
                    return self._reject("await_verification", seq)
                cmd = self.control.step(current)
                if (cmd.get("far_consensus") and self.confirmed_point is not None and self.coarse is None
                        and self.confirmed_review is None and obs["far_strict_t"] == self.last_capture):
                    self.confirmed_review = self.last_capture, self.confirmed_point.copy()
                return cmd, seq, False
            if current.get("identity_only") and (not self.rechecking or docked or self.require_heading
                                                  or self.control.lock is None):
                return self._reject("await_verification", seq)
            if self.rechecking:
                if self.first_match is not None and (
                        t - self.first_match_at > _VOTE_SPAN_S + 1.e-9
                        or self.last_capture - self.first_capture > _VOTE_SPAN_S + 1.e-9):
                    self.first_match = self.first_match_at = self.first_capture = None
                try:
                    if self.control.identity is not None or docked:
                        accepted = self.control.verify_reference(current, self.first_match, allow_identity=True)
                    elif measured_quad:
                        accepted = self._same_pane(current, self.first_match)
                    else:
                        accepted = None
                except ValueError as exc:
                    return self._reject(str(exc), seq)
                if accepted is None or not measured_quad:
                    return self._reject("ambiguous_wait", seq)
                if self.first_match is None:
                    self.first_match, self.first_match_at, self.first_capture = accepted, t, self.last_capture
                    return self._reject("recheck_once", seq)
                if self.control.relocking:
                    # 两张新精解同时用于确认身份和重锁。仍交给 _relock 完成时间、
                    # 原窗、相互一致性和制动复核，不能用过期锁前的票代替。
                    self.control.relock_vote = (self.first_match_at, self.first_match, self.first_capture)
                if self.require_heading:
                    self.control.headings.append((self.first_match[2], self.first_match[1]))
                    self.require_heading = False
                self.first_match = self.first_match_at = self.first_capture = None
                self.rechecking = False
            if self.control.hover is not None and (not measured_quad or current.get("z") is None):
                # 仅框、光流预测或缺独立测距时不得取景、推进、续锁或累计到位。
                if self.control.lock is not None:
                    try:
                        self.control.guard_reference(pose)
                    except ValueError as exc:
                        return self._reject(str(exc), seq)
                elif not self.control.relocking and self.coarse is not None:
                    # 无平面时按原粗引导的 50° 最坏角检查制动余量。
                    delta = self.coarse[1] - pose["p"]
                    direction = _vec(delta, True)
                    if direction is None or self.control._clearance(
                            delta, -direction, np.asarray(pose["v"]), dt, .5, 50.)[-1] <= .05:
                        return self._reject("braking_margin", seq)
                return self._reject("await_stereo_range", seq)
            if (measured_quad and current.get("z") is not None and not self.control.relocking
                    and not current.get("identity_only")):
                self.coarse = (self.last_capture, self._point(current))
            self.turning = not current.get("identity_only") and abs(turn) > (4. if self.turning else 10.)
            if self.turning and not self.control.relocking:
                self.control.reset_arrival()
                return dict(_stop("center_selected_window"), stage="center",
                            yaw_rate=float(np.clip(2.6 * turn, -20., 20.))), seq, False
        elif self.rechecking:
            return self._reject("ambiguous_wait", seq)
        cmd = self.control.step(current)
        if cmd["reason"] == "await_heading":
            # 过不了制动门限的帧只能触发停车，不得用它覆盖原窗参照。
            self.coarse = prior
            if not measured_quad or not self.suspend():
                return self._reject("braking_margin", seq)
            self.require_heading = True
            return self._reject("ambiguous_wait", seq)
        if self.terminal is None:
            return cmd, seq, False
        frozen = self.terminal.observe(current, cmd)
        if frozen:
            cmd = dict(_stop("anchor_frozen"), stage="freeze")
        else:
            # 观察点到位并非已到近点。
            cmd = dict(cmd, arrived=False)
        return cmd, seq, bool(frozen)
