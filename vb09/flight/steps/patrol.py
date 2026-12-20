# -*- coding: utf-8 -*-
"""按预先校验的航线从 A 出发、定点观察、终点原地降落或移交后续模式。"""
from collections import deque
from dataclasses import replace
import math
import time

import rospy

from vb09.common.geom import clamp, vadd, vdot, vmul, vnorm, vsub, wrap_pi
from vb09.flight import config as C, mode_spec as _ms
from vb09.flight.ctx import F, request_land, telem_put
from vb09.flight.steps.base import Step, StepFail
from vb09.flight.terminal_output import log_progress
from vb09.profile.patrol import REVIEW_TIMEOUT_S


XY_TOL = 0.25
Z_TOL = 0.15
STILL_SPEED = 0.25
STILL_S = 0.35
YAW_RATE_WINDOW_S = 0.25
YAW_STILL_RATE_DEG = 12.0
YAW_SWING_MAX_DEG = 4.0
UNSETTLE_GRACE_S = 0.35
PATROL_DRIFT_MAX_M = 0.80
PATROL_Z_SPEED_MAX = 1.0


class _ResumeWaypoint(Exception):
    """发布器已恢复定高，舍弃旧航段前馈、扫视样本及复核快照。"""

    def __init__(self, position):
        super().__init__("从实测位置重新接入航点")
        self.position = position


def _land(reason):
    request_land(reason)
    raise StepFail(reason, retry=False)


def navigation_estimate(now):
    """巡逻使用现有 VINS + PX4 局部位置链，姿态和速度也必须有效。"""
    return F.tele.navigation_estimate(now, C.VISION_LOST_LAND_S)


def settled(est, point):
    d = vsub(est.position, point)
    return math.hypot(*d[:2]) <= XY_TOL and abs(d[2]) <= Z_TOL and vnorm(est.velocity) <= STILL_SPEED


class PatrolObserve(Step):
    name = "patrol"

    def __init__(self, route, reset_count, heading, takeoff_z=None):
        self.route = route
        self.reset_count = reset_count
        self.heading = heading
        self.takeoff_z = takeoff_z
        self.anchor = None  # 本次任务的 (A 点局部坐标, 航向)，与预检起飞点分开
        self.anchor_clearance = None
        self.max_speed = route["speed_mps"]
        self.yaw_rate = math.radians(route["turn_rate_deg_s"])
        self._last_dwell_s = 0.0
        self._last_scores = {}
        self._progress = None
        self._stats = self._new_stats()

    def _new_stats(self):
        points = self.route.get("outbound") or []
        planned = sum(360 // int(p.get("scan_step_deg", 90)) for p in points[1:])
        return {
            "planned_sectors": planned,
            "completed_sectors": 0,
            "valid_obs_sectors": 0,
            "missing_obs_sectors": 0,
            "tracks_seen": set(),
            "review_count": 0,
            "transit_s": 0.0,
            "scan_s": 0.0,
            "review_wait_s": 0.0,
            "laser_wait_s": 0.0,
            "end_reason": None,
        }

    def has_progress(self):
        return self._progress is not None

    def paused_waypoint(self):
        if self._progress is None:
            return None
        points = self.route.get("outbound") or []
        idx = self._progress["wp_idx"]
        if 0 <= idx < len(points):
            return points[idx]["id"]
        return None

    def reset_progress(self):
        self._progress = None

    def summary(self):
        st = self._stats
        return {
            "planned_sectors": st["planned_sectors"],
            "completed_sectors": st["completed_sectors"],
            "valid_obs_sectors": st["valid_obs_sectors"],
            "missing_obs_sectors": st["missing_obs_sectors"],
            "tracks_seen": sorted(st["tracks_seen"]),
            "review_count": st["review_count"],
            "transit_s": round(st["transit_s"], 2),
            "scan_s": round(st["scan_s"], 2),
            "review_wait_s": round(st["review_wait_s"], 2),
            "laser_wait_s": round(st["laser_wait_s"], 2),
            "end_reason": st["end_reason"],
        }

    def _tick(self, ctx):
        started = time.monotonic()
        paused = getattr(ctx, "laser_pause_s", 0.)
        while True:
            dt = ctx.tick()
            now = rospy.Time.now()
            est = navigation_estimate(now)
            if est is None or est.reset_count != self.reset_count:
                _land("巡逻定位失效或局部坐标重置")
            ref = getattr(ctx, "laser_ref", None)
            if ref is None:
                return now.to_sec(), dt, est
            status = F.height.laser_status()
            if status["stage"] == ref[0] and status["reason"] == "正常":
                # 只对航段进度、到位与扫视使用等效航线高度，不动原始位姿和红点坐标。
                z = ref[1] + status["filtered_m"] - F.height.policy.baseline
                position = (*est.position[:2], z)
                if ref[0] == "patrol" and getattr(ctx, "laser_pause_s", 0.) != paused:
                    self._stats["laser_wait_s"] += ctx.laser_pause_s - paused
                    raise _ResumeWaypoint(position)
                return now.to_sec(), dt, replace(est, position=position)
            elapsed = time.monotonic() - started - (getattr(ctx, "laser_pause_s", 0.) - paused)
            if elapsed > F.height.laser.timeout + .2:
                _land("巡逻激光定高未就绪")

    def _leg(self, ctx, start, goal, waypoint_id, returning=False):
        section = "patrol_return" if returning else "patrol_transit"
        ctx.set_seg(section, f"飞向 {waypoint_id}")
        telem_put("patrol", {"state": section, "waypoint_id": waypoint_id})
        rospy.loginfo(f"[patrol] {'回收' if returning else '前往'} {waypoint_id}")
        d = vsub(goal, start)
        length = vnorm(d)
        unit = vmul(d, 1.0 / length) if length else (0.0, 0.0, 0.0)
        speed = self.max_speed
        if abs(unit[2]) > 0:
            z_cap = PATROL_Z_SPEED_MAX
            if F.height is not None and F.height.config.active:
                z_cap = min(z_cap, F.height.config.agl_vz_max)
            if getattr(ctx, "laser_ref", None):
                z_cap = min(z_cap, F.height.config.agl_cruise_vz)
            speed = min(speed, max(0.15, z_cap) / abs(unit[2]))
        # 领先量随设定巡逻速度自适应放大，并配合限加速度的水平速度前馈让较高巡逻速度平稳飞出来；
        # 起步平滑加速、临近航点自动衰减，避免大幅俯仰冲击 VINS 或触发倾角保护。
        leash = max(min(C.GATE_REPO_LEASH, 0.5), min(1.5, 0.5 * speed + 0.3))
        cross_lim = max(PATROL_DRIFT_MAX_M, 0.5 * leash + 0.4)
        brake_dist = max(0.35, 0.50 * speed)
        a_max = 1.8
        t_start = rospy.Time.now().to_sec()
        paused = getattr(ctx, "laser_pause_s", 0.)
        end = t_start + length / max(min(speed, 0.5 * leash), 0.1) + C.GATE_REPO_TIMEOUT
        progress, v_ff_cur, settle_s, unsteady_since = 0.0, 0.0, 0.0, None
        try:
            while True:
                now, dt, est = self._tick(ctx)
                offset = vsub(est.position, start)
                actual = clamp(vdot(offset, unit), 0.0, length)
                cross_track = vnorm(vsub(offset, vmul(unit, actual)))
                if cross_track > cross_lim or progress - actual > 2.0 * leash:
                    _land(f"巡逻航段 {waypoint_id} 跟踪偏差超限")
                rem = max(0.0, length - actual)
                dv_max = a_max * max(dt, 1e-3)
                v_target = speed * min(1.0, rem / brake_dist) if rem > 0.15 else 0.0
                v_ff_cur = clamp(v_target, max(0.0, v_ff_cur - dv_max), min(speed, v_ff_cur + dv_max))
                v_step = max(min(speed, 0.35), v_ff_cur)
                progress = min(length, progress + v_step * dt, actual + leash)
                sp = vadd(start, vmul(unit, progress))
                if progress < length and rem > 0.15 and (progress - actual) < 0.95 * leash and hasattr(ctx, "move_sp"):
                    ctx.move_sp(sp, unit[0] * v_ff_cur, unit[1] * v_ff_cur)
                else:
                    v_ff_cur = 0.0
                    ctx.hold(sp)
                if progress == length and settled(est, goal):
                    if unsteady_since is not None and now - unsteady_since > UNSETTLE_GRACE_S:
                        settle_s = 0.0
                    unsteady_since = None
                    settle_s += dt
                    if settle_s >= STILL_S:
                        return
                elif settle_s > 0.0:
                    if unsteady_since is None:
                        unsteady_since = now
                    if now - unsteady_since > UNSETTLE_GRACE_S:
                        settle_s = 0.0
                        unsteady_since = None
                if now >= end:
                    _land(f"巡逻航点 {waypoint_id} 到位超时")
                if now - ctx.t_log >= 1.0:
                    ctx.t_log = now
                    log_progress(f"    [patrol] {waypoint_id} 剩余 {vnorm(vsub(goal, est.position)):.2f} m")
        finally:
            elapsed = rospy.Time.now().to_sec() - t_start - (getattr(ctx, "laser_pause_s", 0.) - paused)
            self._stats["transit_s"] += max(0.0, elapsed)

    def _look(self, ctx, goal, yaw, dwell_s, *, reviewed_tracks=None):
        t_start = rospy.Time.now().to_sec()
        paused = getattr(ctx, "laser_pause_s", 0.)
        end = t_start + abs(wrap_pi(yaw - ctx.yaw_sp)) / self.yaw_rate + C.GATE_REPO_TIMEOUT + dwell_s
        yaw_tol = math.radians(C.GATE_YAW_TOL_DEG)
        yaw_rate_max = math.radians(YAW_STILL_RATE_DEG)
        yaw_swing_max = math.radians(YAW_SWING_MAX_DEG)
        yaw_hist = deque()
        settle_s, dwell_done, began, unsteady_since = 0.0, 0.0, None, None
        stamps, tracks, excluded, scores = set(), set(), [], {}
        try:
            while True:
                now, dt, est = self._tick(ctx)
                step = self.yaw_rate * dt
                ctx.yaw_sp = wrap_pi(ctx.yaw_sp + clamp(wrap_pi(yaw - ctx.yaw_sp), -step, step))
                ctx.hold(goal)
                if vnorm(vsub(est.position, goal)) > PATROL_DRIFT_MAX_M:
                    _land("巡逻扫视期间悬停漂移")
                yaw_hist.append((now, est.yaw))
                while len(yaw_hist) > 2 and now - yaw_hist[1][0] >= YAW_RATE_WINDOW_S:
                    yaw_hist.popleft()
                yaw_span_t = now - yaw_hist[0][0]
                if len(yaw_hist) >= 2 and yaw_span_t >= 0.5 * YAW_RATE_WINDOW_S:
                    yaw_speed = abs(wrap_pi(est.yaw - yaw_hist[0][1])) / yaw_span_t
                    rels = [wrap_pi(sample_yaw - yaw) for _, sample_yaw in yaw_hist]
                    yaw_swing = max(rels) - min(rels)
                else:
                    yaw_speed = math.inf
                    yaw_swing = math.inf
                steady = (settled(est, goal) and abs(wrap_pi(yaw - ctx.yaw_sp)) < 1e-6
                          and abs(wrap_pi(yaw - est.yaw)) <= yaw_tol
                          and yaw_speed <= yaw_rate_max
                          and yaw_swing <= yaw_swing_max)
                if steady:
                    if unsteady_since is not None:
                        if now - unsteady_since > UNSETTLE_GRACE_S:
                            settle_s, dwell_done, began, unsteady_since = 0.0, 0.0, None, None
                            stamps.clear()
                            tracks.clear()
                            excluded.clear()
                            scores.clear()
                        else:
                            excluded.append((unsteady_since, now))
                            unsteady_since = None
                    if began is None:
                        settle_s += dt
                        if settle_s >= STILL_S:
                            began = now
                    if began is not None:
                        dwell_done += dt
                        self._observe(ctx, now, began, stamps, tracks, excluded, scores)
                        if dwell_done >= dwell_s or (reviewed_tracks is not None and tracks - reviewed_tracks):
                            self._last_dwell_s = dwell_done
                            self._last_scores = scores
                            return len(stamps), sorted(tracks)
                elif settle_s > 0.0 or began is not None:
                    if unsteady_since is None:
                        unsteady_since = now
                    if now - unsteady_since > UNSETTLE_GRACE_S:
                        settle_s, dwell_done, began, unsteady_since = 0.0, 0.0, None, None
                        stamps.clear()
                        tracks.clear()
                        excluded.clear()
                        scores.clear()
                if now >= end:
                    _land("巡逻扫视到位超时")
        finally:
            elapsed = rospy.Time.now().to_sec() - t_start - (getattr(ctx, "laser_pause_s", 0.) - paused)
            self._stats["scan_s"] += max(0.0, elapsed)

    @staticmethod
    def _observe(ctx, now, began, stamps, tracks, excluded=(), scores=None):
        st, age = ctx.gate_in.latest()
        if (not isinstance(st, dict) or (st.get("sim") and not (C.GATE_SHADOW or C.GATE_ALLOW_SIM_DRIVE))
                or st.get("ver_bad")
                or st.get("pose") != "ok" or not -0.05 <= age <= C.GATE_STATUS_MAX_AGE):
            return
        stamp = st.get("t")
        if (type(stamp) not in (int, float) or not began <= stamp <= now + 0.05
                or stamp in stamps or any(t0 <= stamp < t1 for t0, t1 in excluded)):
            return
        stamps.add(stamp)
        for cand in st.get("cands") or ():
            if not isinstance(cand, dict):
                continue
            track_id, hits, score = (cand.get(k) for k in ("id", "hits", "score"))
            stereo_hits, sample_age = cand.get("n_st"), cand.get("age")
            if (type(track_id) is int and type(hits) is int and hits >= 3
                    and type(score) in (int, float) and 0.5 <= score <= 1
                    and type(stereo_hits) is int and stereo_hits > 0
                    and type(sample_age) in (int, float) and 0 <= sample_age <= C.GATE_STATUS_MAX_AGE):
                updated_t = stamp - sample_age
                if updated_t >= began and not any(t0 <= updated_t < t1 for t0, t1 in excluded):
                    tracks.add(track_id)
                    if scores is not None:
                        scores[track_id] = max(scores.get(track_id, 0.0), float(score))

    def _tick_hold(self, ctx, goal):
        now, _, est = self._tick(ctx)
        if vnorm(vsub(est.position, goal)) > PATROL_DRIFT_MAX_M:
            _land("巡逻原位悬停期间位置偏差超限")
        ctx.hold(goal)
        return now

    @staticmethod
    def _parse_review(flags):
        """解析终端确认标记 → (类型, 显式轨迹ID或None, 附带文本)。冲突输入绝不自动解释为同意。"""
        has_no = "review_no" in flags
        yes_flags = sorted(
            f for f in flags
            if f == "review_yes" or (isinstance(f, str) and f.startswith("review_yes:"))
        )
        invalids = sorted(
            f[len("review_invalid:"):] for f in flags
            if isinstance(f, str) and f.startswith("review_invalid:")
        )
        if "review_conflict" in flags or (has_no and yes_flags) or len(yes_flags) > 1:
            return "conflict", None, None
        if has_no:
            return "no", None, None
        if yes_flags:
            flag = yes_flags[0]
            if flag == "review_yes":
                return "yes", None, None
            return "yes", int(flag.split(":", 1)[1]), None
        if invalids:
            return "invalid", None, invalids[0]
        return None, None, None

    def _review(self, ctx, goal, waypoint, sector, tracks, scores=None, *, rejected=None, budgets=None):
        """仅 no 写入航点拒绝集合。暂停、过期和超时消耗各轨迹剩余的复核时间。"""
        rejected = set() if rejected is None else rejected
        budgets = {} if budgets is None else budgets
        mode_label = (_ms.MODE_SPECS.get(C.MISSION_MODE) or {}).get("label", C.MISSION_MODE)
        snapshot_tracks = set(tracks)
        prompted = set(tracks)
        ordered = sorted(snapshot_tracks, key=lambda tid: (-(scores or {}).get(tid, 0.0), tid))
        default_id = ordered[0]
        budget = min(budgets.get(tid, REVIEW_TIMEOUT_S) for tid in tracks)
        ctx.set_seg("patrol_review", f"{waypoint} 原位悬停，等待红点确认")
        ctx.keys.begin_review()
        self._stats["review_count"] += 1
        if len(ordered) > 1:
            rospy.loginfo(f"[巡逻] 航点 {waypoint} 第 {sector} 档发现多个红点 {ordered}（默认轨迹 {default_id}）。"
                          f"请在 {math.ceil(budget)} 秒内输入 y（默认选 {default_id} 进入{mode_label}模式）、"
                          f"y <轨迹ID>，或 n 继续巡逻，然后按回车。")
        else:
            rospy.loginfo(f"[巡逻] 航点 {waypoint} 第 {sector} 档发现红点 {ordered}。"
                          f"请在 {math.ceil(budget)} 秒内输入 y 结束巡逻并进入{mode_label}模式（轨迹 {default_id}），"
                          f"或 n 继续巡逻，然后按回车。")
        started = time.monotonic()
        end = started + budget
        paused = getattr(ctx, "laser_pause_s", 0.)
        recover_until = None
        failed_at = None
        last_remaining = None
        dirty_telem = True
        try:
            while True:
                now = self._tick_hold(ctx, goal)
                wall = time.monotonic()
                remaining = max(0, math.ceil(end - wall))
                if remaining != last_remaining or dirty_telem:
                    telem_put("patrol", {"state": "patrol_review", "waypoint_id": waypoint,
                                         "sector_index": sector, "candidate_ids": ordered,
                                         "default_track_id": default_id,
                                         "recovering": recover_until is not None,
                                         "remaining_s": remaining, "next_mode": C.MISSION_MODE})
                    last_remaining = remaining
                    dirty_telem = False
                if not remaining:
                    rospy.loginfo("[巡逻] 等待确认超时，继续扫视。")
                    return None
                if recover_until is not None and wall >= recover_until:
                    rospy.logwarn("[巡逻] 未恢复新鲜命中，继续扫视。")
                    return None
                kind, explicit_id, detail = self._parse_review(ctx.flags)
                if kind == "conflict":
                    rospy.logwarn("[巡逻] 输入冲突或重复，请重新单独输入 y / y <轨迹ID> / n 后回车。")
                    continue
                if kind == "invalid":
                    rospy.logwarn(f"[巡逻] 未识别输入 {detail!r}，请输入 y、y <轨迹ID> 或 n 后回车。")
                    continue
                if kind == "no":
                    rejected.update(snapshot_tracks)
                    rospy.loginfo("[巡逻] 操作员选择继续巡逻。")
                    return None
                if recover_until is not None or kind == "yes":
                    fresh, fresh_scores = set(), {}
                    began = now - C.GATE_STATUS_MAX_AGE
                    if failed_at is not None:
                        # 采集和实际命中均须晚于失败时刻，重发旧包或仅更新帧时间不算恢复。
                        began = max(began, failed_at + 1e-6)
                    self._observe(ctx, now, began, set(), fresh, scores=fresh_scores)
                    fresh = {tid for tid in fresh - rejected if budgets.get(tid, REVIEW_TIMEOUT_S) > 0}
                    chosen = default_id if explicit_id is None else explicit_id
                    if recover_until is not None:
                        if not fresh:
                            continue
                    elif chosen not in snapshot_tracks and chosen not in fresh:
                        rospy.logwarn(f"[巡逻] 轨迹 {chosen} 不在当前候选 {ordered} 中，请重新输入。")
                        continue
                    elif not fresh:
                        if failed_at is not None:
                            rospy.logwarn("[巡逻] 再次确认时观测过期，继续扫视。")
                            return None
                        failed_at = now
                        recover_until = min(end, wall + C.PATROL_REVIEW_RECOVERY_S)
                        dirty_telem = True
                        rospy.logwarn(f"[巡逻] 轨迹 {chosen} 观测过期，本次确认作废，原位等新命中最多 "
                                      f"{recover_until - wall:.1f}s。")
                        continue
                    if recover_until is not None or chosen not in fresh:
                        # 恢复或换候选时，当拍输入一律不授权，等待下一次完整确认。
                        recover_until = None
                        snapshot_tracks = fresh
                        prompted.update(fresh)
                        ordered = sorted(fresh, key=lambda tid: (-fresh_scores[tid], tid))
                        default_id = ordered[0]
                        ctx.keys.begin_review()
                        self._stats["review_count"] += 1
                        dirty_telem = True
                        rospy.logwarn(f"[巡逻] 重新确认候选 {ordered}，剩余 {remaining}s。请重新输入 "
                                      f"y（默认 {default_id}）、y <轨迹ID> 或 n 后回车。")
                        continue
                    ctx.gate_in.send_select({"mode": "track", "trk_id": int(chosen)}, why="巡逻终端确认")
                    self._stats["end_reason"] = "handoff"
                    telem_put("patrol", {"state": "patrol_handoff", "waypoint_id": waypoint,
                                         "sector_index": sector, "track_id": chosen,
                                         "mode": C.MISSION_MODE, "summary": self.summary()})
                    rospy.loginfo(f"[巡逻] 已确认红点轨迹 {chosen}，结束巡逻并移交进入{mode_label}模式。")
                    return chosen
        finally:
            elapsed = max(0.0, time.monotonic() - started - (getattr(ctx, "laser_pause_s", 0.) - paused))
            self._stats["review_wait_s"] += elapsed
            for tid in prompted:
                budgets[tid] = max(0.0, budgets.get(tid, REVIEW_TIMEOUT_S) - elapsed)
            ctx.keys.end_review()

    def _scan(self, ctx, goal, point, yaw, *, start_sector=0, reviewed_tracks=None):
        ctx.set_seg("patrol_scan", f"{point['id']} 定点扫视")
        step = point["scan_step_deg"]
        count = 360 // step
        last_observation = None
        reviewed_tracks = set() if reviewed_tracks is None else set(reviewed_tracks)
        budgets = self._progress.setdefault("review_budgets", {}) if self._progress is not None else {}
        for i in range(start_sector, count):
            if self._progress is not None:
                self._progress["sector_idx"] = i
                self._progress["reviewed_tracks"] = reviewed_tracks
            deferred = set()
            sector_yaw = wrap_pi(yaw + math.radians(i * step))
            remaining_dwell = float(point["dwell_s"])
            total_frames = 0
            seen_tracks = set()
            while True:
                status = {"state": "patrol_scan", "waypoint_id": point["id"],
                          "sector_index": i + 1, "sector_count": count}
                telem_put("patrol", dict(status, last_observation=last_observation))
                skip = reviewed_tracks | deferred | {tid for tid, left in budgets.items() if left <= 0}
                frames, tracks = self._look(ctx, goal, sector_yaw, remaining_dwell, reviewed_tracks=skip)
                total_frames += frames
                seen_tracks.update(tracks)
                self._stats["tracks_seen"].update(tracks)
                remaining_dwell = max(0.0, remaining_dwell - self._last_dwell_s)
                last_observation = {"sector_index": i + 1, "frames": total_frames,
                                    "track_ids": sorted(seen_tracks)}
                telem_put("patrol", dict(status, last_observation=last_observation))
                candidates = set(tracks) - skip
                if candidates:
                    chosen = self._review(ctx, goal, point["id"], i + 1, candidates,
                                          scores=self._last_scores, rejected=reviewed_tracks, budgets=budgets)
                    if chosen is not None:
                        return {"goal": goal, "waypoint_id": point["id"],
                                "sector_index": i + 1, "trk_id": chosen,
                                "summary": self.summary()}
                    deferred.update(candidates)  # 过期只跳过本档，下一档有新观测仍可提示
                    ctx.set_seg("patrol_scan", f"{point['id']} 继续扫视")
                    if remaining_dwell > 1e-3:
                        continue
                self._stats["completed_sectors"] += 1
                if total_frames > 0:
                    self._stats["valid_obs_sectors"] += 1
                else:
                    self._stats["missing_obs_sectors"] += 1
                observed = f"{total_frames} 帧，红点轨迹 {sorted(seen_tracks)}" if total_frames else "缺少新鲜观测"
                rospy.loginfo(f"[patrol] {point['id']} 扫视 {i + 1}/{count}，{observed}")
                break
        # 收尾回正时所有档位已完成，断流恢复只需重新回正，避免重复统计最后一档。
        while True:
            try:
                self._look(ctx, goal, yaw, 0.0)
                return None
            except _ResumeWaypoint:
                continue

    def _world_route(self, origin, anchor):
        ox, oy, oz = origin
        (ax, ay, _), heading = anchor or (origin, self.heading)
        cosine, sine = math.cos(heading), math.sin(heading)
        points = self.route["outbound"]
        # 激光起飞后保留实际起飞悬停高度对齐的基准。V 只改变接入点高度。
        z_ground = oz if self.takeoff_z is None else self.takeoff_z - points[0]["z_m"]
        world = [
            (ax + p["x_m"] * cosine - p["y_m"] * sine,
             ay + p["x_m"] * sine + p["y_m"] * cosine,
             z_ground + p["z_m"])
            for p in points
        ]
        if anchor is not None:
            world[0] = anchor[0]
        z_range = self.route.get("height_range_m")
        if z_range is not None:
            z_min, z_max = z_range
        else:
            z_min = max(C.GATE_Z_MIN_DZ, C.TELEOP_DZ_MIN)
            z_max = min(C.GATE_Z_MAX_DZ, getattr(C, "TELEOP_DZ_MAX", C.MAX_HEIGHT - 0.5))
        radius = min(C.GATE_XY_MAX, self.route.get("xy_limit_m", C.GATE_XY_MAX))
        for point, w in zip(points, world):
            r = math.hypot(w[0] - ox, w[1] - oy)
            if r > radius + 1e-6:
                raise ValueError(f"航点 {point['id']} 距原起飞点 {r:.2f}m，超过水平范围 {radius:g}m")
            dz = w[2] - oz
            if dz < z_min - 1e-6 or dz > z_max + 1e-6 or w[2] >= oz + C.MAX_HEIGHT:
                raise ValueError(
                    f"航点 {point['id']} 相对高度 {dz:.2f}m 超出预检高度带 "
                    f"[{z_min:g}, {z_max:g}]m（安全硬顶 {C.MAX_HEIGHT:g}m）"
                )
        return world, heading, z_ground, z_min, z_max

    def reanchor(self, origin):
        """只在终端手动段调用。整条航线验证通过后才替换 A，失败保留原航线。"""
        if self.has_progress():
            raise ValueError("巡逻已暂停，按 T 恢复，或先按 C 取消进度再按 V")
        est = navigation_estimate(rospy.Time.now())
        if est is None or est.reset_count != self.reset_count:
            _land("巡逻定位失效或局部坐标重置")
        if vnorm(est.velocity) > STILL_SPEED:
            raise ValueError("请先悬停稳住，再单独按 V")
        candidate = (tuple(est.position), est.yaw)
        self._world_route(origin, candidate)
        if F.height is not None and (F.height.config.primary_for("patrol") or F.height.config.primary_for("manual")):
            obs = F.height.observe()
            if not obs.valid:
                raise ValueError("激光高度无效，不能设置 A")
            self.anchor_clearance = obs.clearance_m
        self.anchor = candidate
        return candidate

    def run(self, ctx, lock, *, resume=False):
        ox, oy, oz = ctx.origin
        points = self.route["outbound"]
        try:
            world, heading, z_ground, z_min, z_max = self._world_route(ctx.origin, self.anchor)
        except ValueError as exc:
            raise StepFail(f"{exc}，请降落检查", retry=False) from exc
        if F.height is not None and F.height.config.primary_for("patrol"):
            ctx.set_seg("patrol_start", "核对激光高度")
            ctx.laser_ref = ("check", z_ground)
            ctx.hold(ctx.pos())
        _, _, est = self._tick(ctx)
        if getattr(ctx, "laser_ref", None):
            ctx.laser_ref = ("patrol", z_ground)
            ctx.hold(est.position)
            # V 重设的新 A 采用当时的实测净空，不用气压漂移后的局部 Z 校验它。
            if self.anchor is not None and self.anchor_clearance is not None:
                world[0] = (*world[0][:2], z_ground + self.anchor_clearance - F.height.policy.baseline)
        if resume and self._progress is not None:
            start_wp = self._progress["wp_idx"]
            start_sector = self._progress["sector_idx"]
            saved_reviewed = set(self._progress.get("reviewed_tracks") or ())
            cur_r = math.hypot(est.position[0] - ox, est.position[1] - oy)
            cur_dz = (ctx.pos()[2] if getattr(ctx, "laser_ref", None) else est.position[2]) - oz
            if cur_r > C.GATE_XY_MAX or not (z_min - 0.15 <= cur_dz <= z_max + 0.15):
                raise StepFail(
                    f"当前位置超出恢复巡逻安全范围（水平 {cur_r:.2f}m / 高度 {cur_dz:+.2f}m），"
                    "请先在手动段调回范围内再按 T 恢复，或按 N/L 处置"
                )
            rospy.loginfo(
                f"[patrol] 从当前位置恢复巡逻，继续前往 {points[start_wp]['id']}"
                + (f"（第 {start_sector + 1} 档）" if start_sector > 0 else "")
            )
            first_start = est.position
        else:
            if not settled(est, world[0]):
                d = vsub(est.position, world[0])
                raise StepFail(
                    f"请在巡逻 A 点悬停，稳住后再按 T 开始巡逻，或按 V 重设 A"
                    f"（偏离水平 {math.hypot(*d[:2]):.2f}m，高度 {d[2]:+.2f}m，速度 {vnorm(est.velocity):.2f}m/s）"
                )
            self._stats = self._new_stats()
            start_wp, start_sector, saved_reviewed = 1, 0, set()
            first_start = world[0]

        for i in range(start_wp, len(world)):
            start = first_start if i == start_wp else world[i - 1]
            goal, point = world[i], points[i]
            sector0 = start_sector if i == start_wp else 0
            reviewed0 = saved_reviewed if i == start_wp else set()
            if not (resume and i == start_wp and self._progress is not None):
                self._progress = {"wp_idx": i, "sector_idx": sector0, "reviewed_tracks": set(reviewed0)}
            dx, dy, _ = vsub(goal, world[i - 1])
            if "look_yaw_deg" in point:
                yaw = heading + math.radians(point["look_yaw_deg"])
            else:
                yaw = math.atan2(dy, dx) if math.hypot(dx, dy) else ctx.yaw_sp
            while True:
                try:
                    self._leg(ctx, start, goal, point["id"])
                    handoff = self._scan(ctx, goal, point, yaw, start_sector=sector0, reviewed_tracks=reviewed0)
                    break
                except _ResumeWaypoint as recovery:
                    start = recovery.position
                    sector0 = self._progress["sector_idx"]
                    reviewed0 = set(self._progress["reviewed_tracks"])
                    rospy.loginfo(f"[巡逻] 测距恢复，继续前往 {point['id']}，从第 {sector0 + 1} 档重新观察")
            if handoff is not None:
                self._progress = None
                handoff["z_ground"] = z_ground
                return handoff

        # 当前版本正常任务结束统一原地降落（返航功能暂缓）
        self._progress = None
        self._stats["end_reason"] = "completed_land_in_place"
        last_wp = points[-1]["id"]
        summary = self.summary()
        ctx.outcome = "patrol_complete"
        telem_put("patrol", {"state": "complete", "waypoint_id": last_wp,
                             "landing_policy": "land_in_place", "summary": summary})
        rospy.loginfo(
            f"[patrol] 巡逻完成（终点 {last_wp}），当前位置原地降落。"
            f"统计：完成 {summary['completed_sectors']}/{summary['planned_sectors']} 档"
            f"（有效观测 {summary['valid_obs_sectors']}，缺测 {summary['missing_obs_sectors']}），"
            f"航行 {summary['transit_s']:.1f}s / 扫视 {summary['scan_s']:.1f}s / 确认等待 {summary['review_wait_s']:.1f}s"
            f" / 激光等待 {summary['laser_wait_s']:.1f}s"
        )
        return None
