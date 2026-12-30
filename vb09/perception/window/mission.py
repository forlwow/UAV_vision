"""窗户离线任务状态机。只处理像素结果和位姿，不打开设备或接收网络指令。"""
import numpy as np

from . import mission_review as review
from .guidance import _fit_conflict, _limit, _number
from .guidance_link import Approach, _far_support_valid, _range_only, _stop
from .hover import WindowHover, landmark_hold
from .landmark import WindowLandmark
from .mission_state import PatrolEvidence as PatrolEvidence
from .mission_state import (MissionState, _CONFLICTS, _REJECT_FIT, _VALID_FIT,
                            _limited_evidence, plane_distance)


def _handoff_distance(obs, cfg):
    """远距拟合只能否决交接，不能把区间外的单拍测距改成合格。"""
    distance = plane_distance(obs)
    if obs and obs.get("far_guide"):
        if distance is None or not cfg.handoff_min_m <= distance <= cfg.handoff_max_m:
            return None
        distance = plane_distance(dict(obs, center=None, normal=None))
    return distance


class WindowMission(MissionState):
    """先选窗，再允许一次手动确认。失效、换窗、接管后旧图与授权一起作废。"""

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

    def _measurement(self, frame, visible_pane, pose):
        """区分看见原窗、可用观测和可复核四角。连续排窗弱证据只保留关联。"""
        t = pose["t"]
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
        return obs, via, visible, measured, measured_quad, partial_first

    def _pending(self, t, frame, via, obs, *, measured, measured_quad, conflict, visible_conflict):
        """按 K 后复查曝光与原窗身份。返回 None 才能继续检查交接距离。"""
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
        return None

    def _handoff(self, t, frame, obs, *, measured, measured_quad, rejected_fit, visible_pane):
        """复核距离并提示或创建引导器。仅成功交接时允许同拍进入引导。"""
        cfg = self.cfg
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
        self.control = Approach(dry_run=self.observation_mode, switch_m=cfg.target_m, safety_m=cfg.safety_min_m,
                                max_age_s=cfg.max_age_s, geometry=cfg.geometry(),
                                brake_mps2=cfg.brake_mps2, arrival_tol_m=cfg.arrival_tol_m,
                                hover=WindowHover(cfg))
        if obs.get("far_guide"):
            self.control.confirmed_point = self.ready_point.copy()
        self.stage = "APPROACH"
        return None

    def _preview_veto(self, pose, frame, *, visible_conflict, preview_ambiguous, auxiliary):
        """在消费当前回包前，先撤销已经超时或被预览否决的运动授权。"""
        t, cfg = pose["t"], self.cfg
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
                    if review.identity_pair(self, pose, frame):
                        # 只记最后看见同格的曝光时刻。下方 suspend 清掉所有票据，
                        # 不改原精解、窗位信用、过期锁或重锁硬截止。
                        self.last_identity = self.last_seen = frame["t"]
                except ValueError as exc:
                    return self.hold(str(exc))
            self.conflict_at = t
            if not self.control.suspend():
                return self.hold("ambiguous_target")
        return None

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
                    review.auxiliary_seen(self, pose, frame, auxiliary)
                except ValueError as exc:
                    return self.hold(str(exc))
            self.last_packet = (frame["seq"], frame["t"])
        else:
            frame = None
        if not review.brake_window(self, pose):
            return self.hold("recheck_timeout")
        obs, via, visible, measured, measured_quad, partial_first = self._measurement(frame, visible_pane, pose)
        if self.stage == "PENDING" and t - self.confirmed > cfg.confirm_timeout_s + 1.e-9:
            return self.hold("confirmation_expired")
        limits = review.review_limits(self, t, partial_first)
        if limits is None:
            return self.hold("recheck_timeout")
        deadline = limits.deadline
        overdue = t > deadline + 1.e-8
        in_flight = (overdue and visible_pane and not auxiliary and requests
                     and review.approach_in_flight(self, pose, frame, requests))
        late_first = (overdue and visible_pane and measured_quad
                      and not auxiliary and review.late_first(self, pose, frame, in_flight))
        waiting = in_flight and (frame is None or via == "ambiguous")
        if overdue and not (late_first or waiting):
            if self.stage == "PENDING":
                return self.hold("confirmation_expired")
            if not visible_pane or not review.delayed_pair(self, pose, previous, auxiliary, frame, deadline):
                return self.hold("recheck_timeout" if self.control and self.control.rechecking else "target_timeout")
            # 两张旧曝光只证明同格身份。立即撤掉运动锁，必须由后续精解重新取得。
            self.last_seen = self.last_identity = self.last_supported = frame["t"]
            self.control.control.lock = None
            self.control.control.suspend()
            frame, measured, measured_quad = None, False, False
        if self.approach_late:
            try:
                if not visible_pane or not review.approach_second(self, pose, previous, auxiliary, frame):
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
            stop = self._pending(t, frame, via, obs, measured=measured, measured_quad=measured_quad,
                                 conflict=conflict, visible_conflict=visible_conflict)
            if stop is not None:
                return stop
        if conflict:
            # 透视方向或左右边线冲突时，禁止降级为粗引导。
            via, measured, measured_quad = "ambiguous", False, False
        stop = self._preview_veto(pose, frame, visible_conflict=visible_conflict,
                                  preview_ambiguous=preview_ambiguous, auxiliary=auxiliary)
        if stop is not None:
            return stop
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
        self._record_identity(t, frame, obs, via, measured=measured, measured_quad=measured_quad,
                              rejected_fit=rejected_fit)
        if self.stage in ("OBSERVE", "READY", "PENDING"):
            stop = self._handoff(t, frame, obs, measured=measured, measured_quad=measured_quad,
                                 rejected_fit=rejected_fit, visible_pane=visible_pane)
            if stop is not None:
                return stop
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
        if identifiable:
            identifiable = review.can_vote(self, frame, t, visible_pane=visible_pane,
                                            pending=pending, limits=limits)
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
            return review.wait_for_vote(self, frame, t, via=via, identifiable=identifiable, conflict=conflict,
                                        visible_conflict=visible_conflict, budget=limits.budget)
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
        return self._finish_command(cmd, pose, frame, identifiable=identifiable, gap=gap,
                                    prediction_veto=prediction_veto, visible_conflict=visible_conflict)

    def _finish_command(self, cmd, pose, frame, *, identifiable, gap, prediction_veto, visible_conflict):
        """通过复核后才可写入窗位。首次到位先停车，随后才允许悬停保持。"""
        t = pose["t"]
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
