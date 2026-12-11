# -*- coding: utf-8 -*-
"""按预先校验的航线从 A 出发、定点观察、原路回收。"""
from collections import deque
import math
import time

import rospy

from vb09.common.geom import clamp, vadd, vdot, vmul, vnorm, vsub, wrap_pi
from vb09.flight import config as C
from vb09.flight.ctx import F, request_land, telem_put
from vb09.flight.steps.base import Step, StepFail
from vb09.flight.terminal_output import log_progress
from vb09.profile.patrol import REVIEW_TIMEOUT_S, SCHEMA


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
        self.confirm_hover_s = route.get("confirm_hover_s", SCHEMA["defaults"]["confirm_hover_s"])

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
        stamps, tracks, excluded = set(), set(), []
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
                    else:
                        excluded.append((unsteady_since, now))
                        unsteady_since = None
                if began is None:
                    settle_s += dt
                    if settle_s >= STILL_S:
                        began = now
                if began is not None:
                    dwell_done += dt
                    self._observe(ctx, now, began, stamps, tracks, excluded)
                    if dwell_done >= dwell_s or (reviewed_tracks is not None and tracks - reviewed_tracks):
                        return len(stamps), sorted(tracks)
            elif settle_s > 0.0 or began is not None:
                if unsteady_since is None:
                    unsteady_since = now
                if now - unsteady_since > UNSETTLE_GRACE_S:
                    settle_s, dwell_done, began, unsteady_since = 0.0, 0.0, None, None
                    stamps.clear()
                    tracks.clear()
                    excluded.clear()
            if now >= end:
                _land("巡逻扫视到位超时")

    @staticmethod
    def _observe(ctx, now, began, stamps, tracks, excluded=()):
        st, age = ctx.gate_in.latest()
        if (not isinstance(st, dict) or st.get("sim") or st.get("ver_bad")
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

    def _tick_hold(self, ctx, goal):
        now, _, est = self._tick(ctx)
        if vnorm(vsub(est.position, goal)) > 0.5:
            _land("巡逻原位悬停期间位置偏差超限")
        ctx.hold(goal)
        return now

    def _review(self, ctx, goal, waypoint, sector, tracks):
        ctx.set_seg("patrol_review", f"{waypoint} 原位悬停，等待红点确认")
        ctx.keys.begin_review()
        rospy.loginfo(f"[巡逻] 航点 {waypoint} 第 {sector} 档发现红点 {sorted(tracks)}。"
                      f"请在 {REVIEW_TIMEOUT_S} 秒内输入 yes 确认或 no 继续搜索，然后按回车。")
        end = time.monotonic() + REVIEW_TIMEOUT_S
        last_remaining = None
        try:
            while True:
                now = self._tick_hold(ctx, goal)
                remaining = max(0, math.ceil(end - time.monotonic()))
                if remaining != last_remaining:
                    telem_put("patrol", {"state": "patrol_review", "waypoint_id": waypoint,
                                         "sector_index": sector, "candidate_ids": sorted(tracks),
                                         "remaining_s": remaining})
                    last_remaining = remaining
                if not remaining or "review_no" in ctx.flags:
                    reason = "等待确认超时" if not remaining else "操作员选择继续搜索"
                    rospy.loginfo(f"[巡逻] {reason}，继续下一档扫视。")
                    return []
                if "review_yes" in ctx.flags:
                    fresh = set()
                    self._observe(ctx, now, now - C.GATE_STATUS_MAX_AGE, set(), fresh)
                    confirmed = sorted(tracks & fresh)
                    if confirmed:
                        rospy.loginfo(f"[巡逻] 已确认红点 {confirmed}，进入原位悬停。")
                        return confirmed
                    rospy.logwarn("[巡逻] 候选已离开画面或观测已过期，继续搜索。")
                    return []
        finally:
            ctx.keys.end_review()

    def _confirmed_hover(self, ctx, goal, waypoint, tracks):
        ctx.set_seg("patrol_confirmed_hover", f"{waypoint} 红点已确认，原位悬停")
        telem_put("patrol", {"state": "patrol_confirmed_hover", "waypoint_id": waypoint,
                             "candidate_ids": tracks, "duration_s": self.confirm_hover_s})
        rospy.loginfo(f"[巡逻] 在 {waypoint} 原位悬停 {self.confirm_hover_s:g} 秒后沿已飞航线回收。")
        end = time.monotonic() + self.confirm_hover_s
        while time.monotonic() < end:
            self._tick_hold(ctx, goal)

    def _scan(self, ctx, goal, point, yaw):
        ctx.set_seg("patrol_scan", f"{point['id']} 定点扫视")
        step = point["scan_step_deg"]
        count = 360 // step
        last_observation = None
        reviewed_tracks = set()
        for i in range(count):
            status = {"state": "patrol_scan", "waypoint_id": point["id"],
                      "sector_index": i + 1, "sector_count": count}
            telem_put("patrol", dict(status, last_observation=last_observation))
            frames, tracks = self._look(ctx, goal, wrap_pi(yaw + math.radians(i * step)),
                                        point["dwell_s"], reviewed_tracks=reviewed_tracks)
            last_observation = {"sector_index": i + 1, "frames": frames, "track_ids": tracks}
            telem_put("patrol", dict(status, last_observation=last_observation))
            observed = f"{frames} 帧，红点轨迹 {tracks}" if frames else "缺少新鲜观测"
            rospy.loginfo(f"[patrol] {point['id']} 扫视 {i + 1}/{count}，{observed}")
            candidates = set(tracks) - reviewed_tracks
            if candidates:
                reviewed_tracks.update(candidates)
                confirmed = self._review(ctx, goal, point["id"], i + 1, candidates)
                if confirmed:
                    self._confirmed_hover(ctx, goal, point["id"], confirmed)
                    return True
                ctx.set_seg("patrol_scan", f"{point['id']} 继续扫视")
        self._look(ctx, goal, yaw, 0.0)
        return False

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
        last_visited = len(world) - 1
        for i in range(1, len(world)):
            start, goal, point = world[i - 1], world[i], points[i]
            self._leg(ctx, start, goal, point["id"])
            dx, dy, _ = vsub(goal, start)
            if "look_yaw_deg" in point:
                yaw = self.heading + math.radians(point["look_yaw_deg"])
            else:
                yaw = math.atan2(dy, dx) if math.hypot(dx, dy) else ctx.yaw_sp
            if self._scan(ctx, goal, point, yaw):
                last_visited = i
                break
        for i in range(last_visited - 1, -1, -1):
            self._leg(ctx, world[i + 1], world[i], points[i]["id"], returning=True)
        ctx.outcome = "patrol_complete"
        telem_put("patrol", {"state": "complete", "waypoint_id": "A"})
        rospy.loginfo("[patrol] 已回到 A，进入降落")
        return None
