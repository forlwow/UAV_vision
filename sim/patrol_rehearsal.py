# -*- coding: utf-8 -*-
"""巡逻航线的离线运动学仿真，输入为终端预检输出和合成地形。"""

import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple


class GroundStrip(NamedTuple):
    """沿场地 X 轴的一段线性高程，Z 以 A 点为基准。"""
    x0: float
    x1: float
    z0: float
    z1: float

    def height(self, x):
        return self.z0 + (self.z1 - self.z0) * (x - self.x0) / (self.x1 - self.x0)


TERRAINS = {
    "flat": (GroundStrip(-100, 100, 0, 0),),
    "ramp": (GroundStrip(-100, 0, 0, 0), GroundStrip(0, 100, 0, 12)),
    "ridge": (GroundStrip(-100, 2, 0, 0), GroundStrip(2, 3, 0, 1.7),
              GroundStrip(3, 4, 1.7, 0), GroundStrip(4, 100, 0, 0)),
    "step": (GroundStrip(-100, 2, 0, 0), GroundStrip(2, 4, 1.6, 1.6),
             GroundStrip(4, 100, 0, 0)),
    "gap": (GroundStrip(-100, 2, 0, 0), GroundStrip(4, 100, 0, 0)),
}
DECISIONS = ("confirm", "skip", "timeout", "return")


def ground_height(terrain, x):
    # 台阶边界同时参考两侧的高程。
    return max((strip.height(x) for strip in terrain if strip.x0 <= x <= strip.x1), default=None)


def segment_clearance(start, end, terrain):
    """求整段直线的最小垂直净空，地形缺测时返回 None。"""
    x0, _, z0 = start
    x1, _, z1 = end
    if x0 == x1:
        height = ground_height(terrain, x0)
        return None if height is None else min(z0, z1) - height

    lo, hi = sorted((x0, x1))
    cuts = {lo, hi}
    cuts.update(x for strip in terrain for x in (strip.x0, strip.x1) if lo < x < hi)
    cuts = sorted(cuts)
    heights = [ground_height(terrain, x) for x in cuts]
    if None in heights:
        return None
    for left, right in zip(cuts, cuts[1:]):
        if ground_height(terrain, (left + right) / 2) is None:
            return None

    # 两个高度函数在每段内均线性，端点及两侧的高值覆盖区间最小值。
    return min(z0 + (z1 - z0) * (x - x0) / (x1 - x0) - ground
               for x, ground in zip(cuts, heights))


def position(point):
    return point["x_m"], point["y_m"], point["z_m"]


def route_clearances(route, terrain):
    legs = []
    pairs = [("outbound", route["outbound"])]
    if route.get("return_route"):
        pairs.append(("return", route["return_route"]))
    for phase, points in pairs:
        for start, end in zip(points, points[1:]):
            gap = segment_clearance(position(start), position(end), terrain)
            legs.append({"phase": phase, "from": start["id"], "to": end["id"], "min_clearance_m": gap})
    return legs


@dataclass
class Timeline:
    """位置和偏航由虚拟时钟推进。每条移动记录表示匀速直线运动。"""
    xyz: tuple
    yaw_deg: float
    time_s: float = 0.0
    events: list = field(default_factory=list)

    def record(self, phase, duration, **details):
        end_s = self.time_s + duration
        if not math.isfinite(end_s):
            raise ValueError("仿真总时长超出数值范围")
        self.events.append({"phase": phase, "t_s": self.time_s, "duration_s": duration, **details})
        self.time_s = end_s

    def move(self, phase, target, speed, waypoint):
        self.record(phase, math.dist(self.xyz, target) / speed,
                    start_m=self.xyz, end_m=target, waypoint=waypoint)
        self.xyz = target

    def turn(self, delta, rate, waypoint):
        if delta:
            self.record("turn", abs(delta) / rate, position_m=self.xyz, waypoint=waypoint,
                        from_deg=self.yaw_deg, delta_deg=delta)
            self.yaw_deg = (self.yaw_deg + delta) % 360

    def observe(self, waypoint, arrival_yaw, rate):
        label = waypoint["id"]
        initial = waypoint.get("look_yaw_deg", arrival_yaw)
        self.turn((initial - self.yaw_deg + 180) % 360 - 180, rate, label)
        step = waypoint["scan_step_deg"]
        for _ in range(0, 360, step):
            self.record("observe", waypoint["dwell_s"], position_m=self.xyz,
                        waypoint=label, yaw_deg=self.yaw_deg)
            self.turn(step, rate, label)


def rehearse(route, terrain, decisions=None):
    """回放起飞、逐点观察、人工确认和终点原地降落（可显式注入 return 演练回程）。"""
    outbound = route["outbound"]
    legs = route_clearances(route, terrain)
    unsafe = [leg for leg in legs if leg["min_clearance_m"] is None or leg["min_clearance_m"] <= 0]
    if unsafe:
        return {"result": "route_rejected", "legs": legs, "events": []}

    origin = outbound[0]
    ground = (origin["x_m"], origin["y_m"], ground_height(terrain, origin["x_m"]))
    timeline = Timeline(ground, 0.0)
    speed, rate = route["speed_mps"], route["turn_rate_deg_s"]
    decisions = decisions or {}
    visited = [origin]
    scripted_return = False
    timeline.move("takeoff", position(origin), speed, origin["id"])

    for point in outbound[1:]:
        x, y, _ = timeline.xyz
        dx, dy = point["x_m"] - x, point["y_m"] - y
        arrival_yaw = math.degrees(math.atan2(dy, dx)) if dx or dy else timeline.yaw_deg
        timeline.move("outbound", position(point), speed, point["id"])
        visited.append(point)
        timeline.observe(point, arrival_yaw, rate)

        decision = decisions.get(point["id"])
        if decision is None:
            continue
        if decision not in DECISIONS:
            raise ValueError(f"未知的演练确认事件 {decision!r}")
        window = route["select_timeout_s"]
        if decision == "timeout" and window is None:
            timeline.record("review", 0.0, waypoint=point["id"], decision="waiting")
            return {"result": "waiting_for_review", "legs": legs, "events": timeline.events}
        timeline.record("review", window if decision == "timeout" else 0.0,
                        waypoint=point["id"], decision=decision)
        if decision == "confirm":
            mode = route.get("next_mode", "dock")
            timeline.record("handoff", 0.0, waypoint=point["id"], mode=mode)
            return {"result": "handoff", "mode": mode, "waypoint": point["id"],
                    "legs": legs, "events": timeline.events, "duration_s": timeline.time_s}
        if decision == "return":
            scripted_return = True
            break

    if scripted_return or route.get("return_route"):
        inbound = route["return_route"] if (not scripted_return and len(visited) == len(outbound)) else list(reversed(visited))
        for point in inbound[1:]:
            timeline.move("return", position(point), speed, point["id"])
        land_wp = origin
    else:
        land_wp = visited[-1]
    land_z = ground_height(terrain, land_wp["x_m"])
    if land_z is None:
        return {"result": "route_rejected", "legs": legs, "events": []}
    land_ground = (land_wp["x_m"], land_wp["y_m"], land_z)
    timeline.move("land", land_ground, speed, land_wp["id"])
    timeline.record("landed", 0.0, position_m=land_ground)
    return {"result": "landed", "legs": legs, "events": timeline.events, "duration_s": timeline.time_s}


def load_route(site, sites_dir=None):
    script = Path(__file__).resolve().parents[1] / "stage14_mission.py"
    command = [sys.executable, str(script), "--site", site, "--dry-run", "--json"]
    if sites_dir is not None:
        command += ["--sites-dir", str(sites_dir)]
    process = subprocess.run(command, capture_output=True, text=True, timeout=30)
    try:
        result = json.loads(process.stdout)
    except ValueError as error:
        raise ValueError("终端预检没有返回 JSON") from error
    if process.returncode or not result["ok"]:
        raise ValueError("，".join(result["errors"]))
    route = (result["derived"] or {}).get("patrol")
    if route is None:
        raise ValueError("档案未开启巡逻航线预览")
    return route


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True)
    parser.add_argument("--sites-dir")
    parser.add_argument("--terrain", choices=TERRAINS, default="flat")
    parser.add_argument("--review", action="append", default=[], metavar="航点=决定",
                        help="注入演练决定，可重复指定，决定可用 confirm、skip、timeout、return")
    args = parser.parse_args()
    try:
        route = load_route(args.site, args.sites_dir)
        ids = {point["id"] for point in route["waypoints"]}
        decisions = {}
        for review in args.review:
            label, _, decision = review.rpartition("=")
            if label not in ids or label in decisions or decision not in DECISIONS:
                raise ValueError(f"无效或重复的演练决定 {review!r}")
            decisions[label] = decision
        result = rehearse(route, TERRAINS[args.terrain], decisions)
    except (OSError, subprocess.TimeoutExpired, ValueError) as error:
        parser.exit(2, str(error) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["result"] in ("landed", "handoff") else 1


if __name__ == "__main__":
    sys.exit(main())
