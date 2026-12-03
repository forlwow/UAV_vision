# -*- coding: utf-8 -*-
"""按预先校验的航线从 A 出发、定点观察、原路回收。"""
import math

import rospy

from vb09.common.geom import clamp, vadd, vdot, vmul, vnorm, vsub, wrap_pi
from vb09.flight import config as C
from vb09.flight.ctx import F, request_land, telem_put
from vb09.flight.steps.base import Step, StepFail
from vb09.flight.terminal_output import log_progress


XY_TOL = 0.25
Z_TOL = 0.15
STILL_SPEED = 0.15
STILL_S = 0.5


def _land(reason):
    request_land(reason)
    raise StepFail(reason, retry=False)


def navigation_estimate(now):
    """巡逻使用现有 VINS + PX4 局部位置链，姿态和速度也必须有效。"""
    est = F.tele.height_estimate(now)
    _, vins_time = F.tele.snap_vins()
    if (not est.valid or vins_time is None
            or not 0 <= (now - vins_time).to_sec() <= C.VISION_LOST_LAND_S):
        return None
    return est


def settled(est, point):
    d = vsub(est.position, point)
    return math.hypot(*d[:2]) <= XY_TOL and abs(d[2]) <= Z_TOL and vnorm(est.velocity) <= STILL_SPEED


class PatrolObserve(Step):
    name = "patrol"

    def __init__(self, route, reset_count, heading):
        self.route = route
        self.reset_count = reset_count
        self.heading = heading
        self.max_speed = route["speed_mps"]
        self.yaw_rate = math.radians(route["turn_rate_deg_s"])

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
        progress, still_since = 0.0, None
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
                still_since = now if still_since is None else still_since
                if now - still_since >= STILL_S:
                    return
            else:
                still_since = None
            if now >= end:
                _land(f"巡逻航点 {waypoint_id} 到位超时")
            if now - ctx.t_log >= 1.0:
                ctx.t_log = now
                log_progress(f"    [patrol] {waypoint_id} 剩余 {vnorm(vsub(goal, est.position)):.2f} m")

    def _look(self, ctx, goal, yaw, dwell_s):
        end = rospy.Time.now().to_sec() + abs(wrap_pi(yaw - ctx.yaw_sp)) / self.yaw_rate + C.GATE_REPO_TIMEOUT + dwell_s
        still_since, previous_yaw, previous_t = None, None, None
        stamps, tracks = set(), set()
        while True:
            now, dt, est = self._tick(ctx)
            step = self.yaw_rate * dt
            ctx.yaw_sp = wrap_pi(ctx.yaw_sp + clamp(wrap_pi(yaw - ctx.yaw_sp), -step, step))
            ctx.hold(goal)
            if vnorm(vsub(est.position, goal)) > 0.5:
                _land("巡逻扫视期间悬停漂移")
            yaw_speed = math.inf
            if previous_t is not None and now > previous_t:
                yaw_speed = abs(wrap_pi(est.yaw - previous_yaw)) / (now - previous_t)
            previous_yaw, previous_t = est.yaw, now
            if (settled(est, goal) and abs(wrap_pi(yaw - ctx.yaw_sp)) < 1e-6
                    and abs(wrap_pi(yaw - est.yaw)) <= math.radians(C.GATE_YAW_TOL_DEG)
                    and yaw_speed <= math.radians(C.GATE_YAW_TOL_DEG)):
                if still_since is None:
                    still_since = now
                began = still_since + STILL_S
                if now >= began:
                    self._observe(ctx, now, began, stamps, tracks)
                if now >= began + dwell_s:
                    return len(stamps), sorted(tracks)
            else:
                still_since = None
                stamps.clear()
                tracks.clear()
            if now >= end:
                _land("巡逻扫视到位超时")

    @staticmethod
    def _observe(ctx, now, began, stamps, tracks):
        st, age = ctx.gate_in.latest()
        if (not isinstance(st, dict) or st.get("sim") or st.get("ver_bad")
                or st.get("pose") != "ok" or not 0 <= age <= C.GATE_STATUS_MAX_AGE):
            return
        stamp = st.get("t")
        if type(stamp) not in (int, float) or not began <= stamp <= now or stamp in stamps:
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
                tracks.add(track_id)

    def _scan(self, ctx, goal, point, yaw):
        ctx.set_seg("patrol_scan", f"{point['id']} 定点扫视")
        step = point["scan_step_deg"]
        count = 360 // step
        last_observation = None
        for i in range(count):
            status = {"state": "patrol_scan", "waypoint_id": point["id"],
                      "sector_index": i + 1, "sector_count": count}
            telem_put("patrol", dict(status, last_observation=last_observation))
            frames, tracks = self._look(ctx, goal, wrap_pi(yaw + math.radians(i * step)), point["dwell_s"])
            last_observation = {"sector_index": i + 1, "frames": frames, "track_ids": tracks}
            telem_put("patrol", dict(status, last_observation=last_observation))
            observed = f"{frames} 帧，红点轨迹 {tracks}" if frames else "缺少新鲜观测"
            rospy.loginfo(f"[patrol] {point['id']} 扫视 {i + 1}/{count}，{observed}")
        self._look(ctx, goal, yaw, 0.0)

    def run(self, ctx, lock):
        ox, oy, oz = ctx.origin
        cosine, sine = math.cos(self.heading), math.sin(self.heading)
        points = self.route["outbound"]
        world = [
            (ox + p["x_m"] * cosine - p["y_m"] * sine,
             oy + p["x_m"] * sine + p["y_m"] * cosine,
             oz + p["z_m"])
            for p in points
        ]
        _, _, est = self._tick(ctx)
        if not settled(est, world[0]):
            raise StepFail("请在起飞点 A 的起飞高度悬停，稳住后再按 T 开始巡逻")
        for i in range(1, len(world)):
            start, goal, point = world[i - 1], world[i], points[i]
            self._leg(ctx, start, goal, point["id"])
            dx, dy, _ = vsub(goal, start)
            if "look_yaw_deg" in point:
                yaw = self.heading + math.radians(point["look_yaw_deg"])
            else:
                yaw = math.atan2(dy, dx) if math.hypot(dx, dy) else ctx.yaw_sp
            self._scan(ctx, goal, point, yaw)
        for i in range(len(world) - 2, -1, -1):
            self._leg(ctx, world[i + 1], world[i], points[i]["id"], returning=True)
        ctx.outcome = "patrol_complete"
        telem_put("patrol", {"state": "complete", "waypoint_id": "A"})
        rospy.loginfo("[patrol] 已回到 A，进入降落")
        return None
