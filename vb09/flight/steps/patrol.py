# -*- coding: utf-8 -*-
"""按预先校验的航线从 A 出发、定点观察、原路回收。"""
from collections import deque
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
STILL_SPEED = 0.15
STILL_S = 0.5
YAW_RATE_WINDOW_S = 0.25
YAW_STILL_RATE_DEG = 8.0
YAW_SWING_MAX_DEG = 2.0
UNSETTLE_GRACE_S = 0.20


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
        self.max_speed = route["speed_mps"]
        self.yaw_rate = math.radians(route["turn_rate_deg_s"])
        self._last_dwell_s = 0.0
        self._last_scores = {}

    def _tick(self, ctx):
        dt = ctx.tick()
        now = rospy.Time.now()
        est = navigation_estimate(now)
        if est is None or est.reset_count != self.reset_count:
            _land("巡逻定位失效或局部坐标重置")
        return now.to_sec(), dt, est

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
            speed = min(speed, C.TELEOP_Z_SPEED / abs(unit[2]))
        # 斜坡推进位置设定值，领先量按飞机在审核航段上的投影限制。
        # 任何航点转弯都需要先稳定在该航点附近。
        leash = min(C.GATE_REPO_LEASH, 0.5)
        # 无速度前馈，实际航速也受位置环增益及领先量约束。
        end = rospy.Time.now().to_sec() + length / min(speed, 0.5 * leash) + C.GATE_REPO_TIMEOUT
        progress, settle_s, unsteady_since = 0.0, 0.0, None
        while True:
            now, dt, est = self._tick(ctx)
            offset = vsub(est.position, start)
            actual = clamp(vdot(offset, unit), 0.0, length)
            cross_track = vnorm(vsub(offset, vmul(unit, actual)))
            if cross_track > 0.5 or progress - actual > 2.0 * leash:
                _land(f"巡逻航段 {waypoint_id} 跟踪偏差超限")
            progress = min(length, progress + speed * dt, actual + leash)
            ctx.hold(vadd(start, vmul(unit, progress)))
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

    def _look(self, ctx, goal, yaw, dwell_s, *, reviewed_tracks=None):
        end = rospy.Time.now().to_sec() + abs(wrap_pi(yaw - ctx.yaw_sp)) / self.yaw_rate + C.GATE_REPO_TIMEOUT + dwell_s
        yaw_tol = math.radians(C.GATE_YAW_TOL_DEG)
        yaw_rate_max = math.radians(YAW_STILL_RATE_DEG)
        yaw_swing_max = math.radians(YAW_SWING_MAX_DEG)
        yaw_hist = deque()
        settle_s, dwell_done, began, unsteady_since = 0.0, 0.0, None, None
        stamps, tracks, excluded, scores = set(), set(), [], {}
        while True:
            now, dt, est = self._tick(ctx)
            step = self.yaw_rate * dt
            ctx.yaw_sp = wrap_pi(ctx.yaw_sp + clamp(wrap_pi(yaw - ctx.yaw_sp), -step, step))
            ctx.hold(goal)
            if vnorm(vsub(est.position, goal)) > 0.5:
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
        if vnorm(vsub(est.position, goal)) > 0.5:
            _land("巡逻原位悬停期间位置偏差超限")
        ctx.hold(goal)
        return now

    @staticmethod
    def _parse_yes(flags):
        """解析终端确认标记 → (是否同意, 显式指定的轨迹ID或None)。"""
        for flag in flags:
            if isinstance(flag, str) and flag.startswith("review_yes:"):
                return True, int(flag.split(":", 1)[1])
        if "review_yes" in flags:
            return True, None
        return False, None

    def _review(self, ctx, goal, waypoint, sector, tracks, scores=None):
        mode_label = (_ms.MODE_SPECS.get(C.MISSION_MODE) or {}).get("label", C.MISSION_MODE)
        ordered = sorted(tracks, key=lambda tid: (-(scores or {}).get(tid, 0.0), tid))
        ctx.set_seg("patrol_review", f"{waypoint} 原位悬停，等待红点确认")
        ctx.keys.begin_review()
        if len(ordered) > 1:
            rospy.loginfo(f"[巡逻] 航点 {waypoint} 第 {sector} 档发现多个红点 {ordered}（最高分轨迹 {ordered[0]}）。"
                          f"请在 {REVIEW_TIMEOUT_S} 秒内输入 yes（默认选 {ordered[0]}）、yes <轨迹ID> 进入{mode_label}模式，"
                          f"或 no 继续搜索，然后按回车。")
        else:
            rospy.loginfo(f"[巡逻] 航点 {waypoint} 第 {sector} 档发现红点 {ordered}。"
                          f"请在 {REVIEW_TIMEOUT_S} 秒内输入 yes 确认进入{mode_label}模式，或 no 继续搜索，然后按回车。")
        end = time.monotonic() + REVIEW_TIMEOUT_S
        last_remaining = None
        try:
            while True:
                now = self._tick_hold(ctx, goal)
                remaining = max(0, math.ceil(end - time.monotonic()))
                if remaining != last_remaining:
                    telem_put("patrol", {"state": "patrol_review", "waypoint_id": waypoint,
                                         "sector_index": sector, "candidate_ids": ordered,
                                         "remaining_s": remaining, "next_mode": C.MISSION_MODE})
                    last_remaining = remaining
                if not remaining or "review_no" in ctx.flags:
                    reason = "等待确认超时" if not remaining else "操作员选择继续搜索"
                    rospy.loginfo(f"[巡逻] {reason}，继续扫视。")
                    return None
                agreed, explicit_id = self._parse_yes(ctx.flags)
                if agreed:
                    if explicit_id is not None and explicit_id not in tracks:
                        rospy.logwarn(f"[巡逻] 轨迹 {explicit_id} 不在当前候选 {ordered} 中，请重新输入。")
                        continue
                    fresh, fresh_scores = set(), {}
                    self._observe(ctx, now, now - C.GATE_STATUS_MAX_AGE, set(), fresh, scores=fresh_scores)
                    if explicit_id is not None:
                        chosen = explicit_id if explicit_id in fresh else None
                    else:
                        confirmed = sorted(
                            tracks & fresh,
                            key=lambda tid: (-fresh_scores.get(tid, (scores or {}).get(tid, 0.0)), tid),
                        )
                        chosen = confirmed[0] if confirmed else None
                    if chosen is not None:
                        ctx.gate_in.send_select({"mode": "track", "trk_id": int(chosen)}, why="巡逻终端确认")
                        telem_put("patrol", {"state": "patrol_handoff", "waypoint_id": waypoint,
                                             "sector_index": sector, "track_id": chosen,
                                             "mode": C.MISSION_MODE})
                        rospy.loginfo(f"[巡逻] 已确认红点轨迹 {chosen}，移交进入{mode_label}模式。")
                        return chosen
                    rospy.logwarn("[巡逻] 候选已离开画面或观测已过期，继续搜索。")
                    return None
        finally:
            ctx.keys.end_review()

    def _scan(self, ctx, goal, point, yaw):
        ctx.set_seg("patrol_scan", f"{point['id']} 定点扫视")
        step = point["scan_step_deg"]
        count = 360 // step
        last_observation = None
        reviewed_tracks = set()
        for i in range(count):
            sector_yaw = wrap_pi(yaw + math.radians(i * step))
            remaining_dwell = float(point["dwell_s"])
            total_frames = 0
            seen_tracks = set()
            while True:
                status = {"state": "patrol_scan", "waypoint_id": point["id"],
                          "sector_index": i + 1, "sector_count": count}
                telem_put("patrol", dict(status, last_observation=last_observation))
                frames, tracks = self._look(ctx, goal, sector_yaw, remaining_dwell,
                                            reviewed_tracks=reviewed_tracks)
                total_frames += frames
                seen_tracks.update(tracks)
                remaining_dwell = max(0.0, remaining_dwell - self._last_dwell_s)
                last_observation = {"sector_index": i + 1, "frames": total_frames,
                                    "track_ids": sorted(seen_tracks)}
                telem_put("patrol", dict(status, last_observation=last_observation))
                candidates = set(tracks) - reviewed_tracks
                if candidates:
                    reviewed_tracks.update(candidates)
                    chosen = self._review(ctx, goal, point["id"], i + 1, candidates,
                                          scores=self._last_scores)
                    if chosen is not None:
                        return {"goal": goal, "waypoint_id": point["id"],
                                "sector_index": i + 1, "trk_id": chosen}
                    ctx.set_seg("patrol_scan", f"{point['id']} 继续扫视")
                    if remaining_dwell > 1e-3:
                        continue
                observed = f"{total_frames} 帧，红点轨迹 {sorted(seen_tracks)}" if total_frames else "缺少新鲜观测"
                rospy.loginfo(f"[patrol] {point['id']} 扫视 {i + 1}/{count}，{observed}")
                break
        self._look(ctx, goal, yaw, 0.0)
        return None

    def run(self, ctx, lock):
        ox, oy, oz = ctx.origin
        cosine, sine = math.cos(self.heading), math.sin(self.heading)
        points = self.route["outbound"]
        # 激光起飞后 z_top 与 INITIAL_Z + TAKEOFF_HEIGHT 可能因气压计漂移存在偏差，
        # 以实际起飞悬停高度对齐 A 点，同时保持各航点相对 A 的高差不变。
        z_ground = oz if self.takeoff_z is None else self.takeoff_z - points[0]["z_m"]
        world = [
            (ox + p["x_m"] * cosine - p["y_m"] * sine,
             oy + p["x_m"] * sine + p["y_m"] * cosine,
             z_ground + p["z_m"])
            for p in points
        ]
        z_range = self.route.get("height_range_m")
        if z_range is not None:
            z_min, z_max = z_range
        else:
            z_min = max(C.GATE_Z_MIN_DZ, C.TELEOP_DZ_MIN)
            z_max = min(C.GATE_Z_MAX_DZ, getattr(C, "TELEOP_DZ_MAX", C.MAX_HEIGHT - 0.5))
        for point, w in zip(points, world):
            dz = w[2] - oz
            if dz < z_min - 1e-6 or dz > z_max + 1e-6 or w[2] >= oz + C.MAX_HEIGHT:
                raise StepFail(
                    f"起飞高度重锚后航点 {point['id']} 相对高度 {dz:.2f}m 超出预检高度带 "
                    f"[{z_min:g}, {z_max:g}]m（安全硬顶 {C.MAX_HEIGHT:g}m），请降落检查",
                    retry=False,
                )
        _, _, est = self._tick(ctx)
        if not settled(est, world[0]):
            d = vsub(est.position, world[0])
            raise StepFail(
                f"请在起飞点 A 的起飞高度悬停，稳住后再按 T 开始巡逻"
                f"（偏离水平 {math.hypot(*d[:2]):.2f}m，高度 {d[2]:+.2f}m，速度 {vnorm(est.velocity):.2f}m/s）"
            )
        for i in range(1, len(world)):
            start, goal, point = world[i - 1], world[i], points[i]
            self._leg(ctx, start, goal, point["id"])
            dx, dy, _ = vsub(goal, start)
            if "look_yaw_deg" in point:
                yaw = self.heading + math.radians(point["look_yaw_deg"])
            else:
                yaw = math.atan2(dy, dx) if math.hypot(dx, dy) else ctx.yaw_sp
            handoff = self._scan(ctx, goal, point, yaw)
            if handoff is not None:
                handoff["z_ground"] = z_ground
                return handoff
        for i in range(len(world) - 2, -1, -1):
            self._leg(ctx, world[i + 1], world[i], points[i]["id"], returning=True)
        ctx.outcome = "patrol_complete"
        telem_put("patrol", {"state": "complete", "waypoint_id": "A"})
        rospy.loginfo("[patrol] 已回到 A，进入降落")
        return None
