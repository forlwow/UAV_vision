"""用 ROS 桩、模拟飞机和伪终端测试 V 重设巡逻 A，复用巡逻移交停靠验收。"""
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time


def main():
    # 与 dot20 场景一致，仅在本仿真进程隔离宿主机对时跳变。
    epoch = time.time() - time.monotonic()
    time.time = lambda: epoch + time.monotonic()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "sim" / "stubs"), str(root / "sim"), str(root)]
    import rospy
    if Path(rospy.__file__).resolve() != root / "sim" / "stubs" / "rospy.py":
        raise RuntimeError("仅允许使用仿真 ROS 桩")

    master, slave = os.openpty()
    sys.stdin = os.fdopen(slave)
    stage = 0
    t0 = None
    anchors = []
    arrivals = []
    origins = set()

    def act(msg):
        nonlocal stage, t0
        t = json.loads(msg.data)
        if t["phase"] != "gate":
            return
        origins.add(tuple(t["origin"]))
        p, g, m = (t.get(k) or {} for k in ("patrol", "gate", "mission"))
        state, seg = p.get("state"), g.get("seg")
        key = None
        if stage == 0 and seg == "manual":
            key = "t"
        elif stage == 1 and state == "patrol_transit":
            key = "m"
        elif stage == 2 and state == "paused" and seg == "manual":
            key = "c"
        elif stage == 3 and state == "cancelled":
            t0 = t["t"]
            key = "w"
        elif stage == 4:
            elapsed = t["t"] - t0
            if elapsed < 1.6:
                os.write(master, b"w" if elapsed < .8 else b"e")
            elif elapsed > 3.8:
                key = "V"
        elif stage in (5, 8) and state == "waiting" and m.get("patrol_anchor"):
            anchors.append(m["patrol_anchor"])
            key = "t"
        elif stage == 6 and state == "patrol_review":
            arrivals.append(t["setpoint"])
            key = "y\n"
        elif stage == 7 and seg == "manual" and m.get("stage") != "patrol":
            key = "v"
        elif stage == 9 and state == "patrol_scan":
            arrivals.append(t["setpoint"])
            key = "m"
        elif stage == 10 and state == "paused" and seg == "manual":
            key = "j"
        if key is not None:
            print("SIM INPUT", stage, repr(key), m.get("patrol_anchor"), flush=True)
            os.write(master, key.encode())
            stage += 1

    rospy.Subscriber("/flight_ctrl/telemetry", None, act)
    sys.argv = ["run_sim.py", "patrol_handoff_dock"]
    runpy.run_path(str(root / "sim" / "run_sim.py"), run_name="__main__")
    assert stage == 11 and len(origins) == 1, (stage, origins)
    origin = next(iter(origins))
    assert math.dist(anchors[0]["position"][:2], origin[:2]) > .15
    assert abs(math.radians(anchors[0]["yaw_deg"]) - origin[3]) > .1
    for a, sp in zip(anchors, arrivals):
        x, y, _ = a["position"]
        theta = math.radians(a["yaw_deg"])
        goal = complex(x, y) + complex(1.2, .4) * complex(math.cos(theta), math.sin(theta))
        assert abs(goal - complex(sp["px"], sp["py"])) < .02, (a, sp)
    assert abs(arrivals[0]["pz"] - arrivals[1]["pz"]) < .01
    print("巡逻重设 A 通过，两次记录", anchors, "P1 目标高度", [sp["pz"] for sp in arrivals])


if __name__ == "__main__":
    main()
