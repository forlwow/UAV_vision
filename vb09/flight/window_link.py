"""窗户专用的机内消息。仅接收相机桥计算的当前帧，不解释离线日志或旧 gate 消息。"""
import hashlib
import json
import math
from pathlib import Path
import threading
import time
import uuid

AGE = .45
SPEED = .30
YAW = 8.
STAGES = ("PATROL", "BRAKE", "SELECT", "OBSERVE", "READY", "PENDING", "APPROACH", "DOCKED", "HOLD", "MANUAL")


def fingerprint():
    root = Path(__file__).resolve().parents[2]
    files = [root / name for name in ("window_live.py", "stereo_calib.yaml", "vision_bridge.py",
                                      "run_vision.py", "vb09/perception/stereo_rig.py",
                                      "vb09/flight/window_link.py", "vb09/flight/steps/window.py")]
    for folder in ("vb09/perception/window", "tools/window_seed"):
        files.extend(sorted((root / folder).glob("*.py")))
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.relative_to(root).as_posix().encode())
        digest.update(file.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


class WindowJudge:
    MODES = {"dock": "experimental"}
    n_aim_far = 0

    def __init__(self, config):
        pass

    def judge(self, st, now, p_now):
        return None, "bad"


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def acceptable(row, version, now):
    if not isinstance(row, dict):
        return False
    vector = row.get("v")
    return (row.get("version") == version and row.get("live") is True and row.get("sim") is False
            and row.get("stage") in STAGES and type(row.get("seq")) is int and row["seq"] >= 0
            and number(row.get("t")) and 0 <= now - row["t"] <= AGE
            and all(isinstance(row.get(k), str) for k in ("bridge", "epoch", "grant", "reason"))
            and len(row["bridge"]) == 32 and isinstance(vector, list) and len(vector) == 3
            and all(number(x) for x in vector) and math.hypot(*vector) <= SPEED + 1.e-6
            and number(row.get("yaw_rate")) and abs(row["yaw_rate"]) <= YAW + 1.e-6
            and (row.get("plane_m") is None or number(row["plane_m"])))


class Link:
    def __init__(self, version, publish):
        self.version, self.publish = version, publish
        self.lock = threading.Lock()
        self.row = self.bridge = None
        self.seq, self.stamp, self.deadline = -1, 0., 0.
        self.reset()

    def receive(self, payload, now):
        try:
            row = json.loads(payload)
            valid = acceptable(row, self.version, now)
        except (ValueError, TypeError, OverflowError, RecursionError):
            valid = False
        with self.lock:
            if (not valid or self.bridge and self.bridge != row["bridge"]
                    or row["seq"] <= self.seq or row["t"] <= self.stamp):
                self.row = None
                return
            self.seq, self.stamp = row["seq"], row["t"]
            self.bridge, self.row = row["bridge"], row
            self.deadline = time.monotonic() + AGE - (now - self.stamp)

    def fresh(self, now):
        with self.lock:
            if (self.row and self.row["epoch"] == self.epoch and self.row["grant"] == self.grant
                    and 0 <= now - self.stamp <= AGE and time.monotonic() < self.deadline
                    and (not self.grant or self.stamp > self.granted_at)):
                return self.row

    def reset(self, start=False):
        self.epoch = uuid.uuid4().hex if start else ""
        self.grant = ""
        self.granted_at = 0.
        self.key_at = None

    def operator(self, now, flags, count):
        """K 后必须明确回车，长按、同批杂键、阶段中断和旧授权不能放行。"""
        row = self.fresh(now)
        if not row or row["stage"] != "READY" or self.grant or not self.epoch:
            self.key_at = None
            return
        if flags == {"k"} and count == 1:
            self.key_at = now
        elif ((flags == {"k", "enter"} and count == 2)
              or (flags == {"enter"} and count == 1 and self.key_at is not None
                  and 0 < now - self.key_at <= 1.5)):
            self.key_at = None
            self.confirm(now)
        elif count:
            self.key_at = None

    def confirm(self, now):
        row = self.fresh(now)
        if self.epoch and not self.grant and row and row["stage"] == "READY":
            self.grant, self.granted_at = uuid.uuid4().hex, now

    def heartbeat(self, now):
        self.publish(json.dumps(dict(version=self.version, bridge=self.bridge, epoch=self.epoch,
                                     grant=self.grant, granted_at=self.granted_at, t=now)))


def target(point, yaw, row, dt, current, measured_yaw):
    """相机世界坐标 E/上/N 转 ENU。只积分短程位置，不留持续速度前馈。"""
    east, up, north = row["v"]
    dt = max(0., min(dt, .06))
    point = tuple(p + dt * v for p, v in zip(point, (east, north, up)))
    yaw -= math.radians(row["yaw_rate"]) * dt
    err = (yaw - measured_yaw + math.pi) % (2 * math.pi) - math.pi
    if (not all(map(math.isfinite, (*point, *current, yaw, measured_yaw)))
            or math.dist(point, current) > .35 or abs(err) > math.radians(12)):
        raise ValueError("位置或航向未跟上指令")
    return point, yaw


def bench():
    """与驱动复用握手和观测。此处没有发布线程、解锁或模式服务调用。"""
    import rospy
    from vb09.flight import config as C
    from vb09.flight.ctx import F
    from vb09.flight.devices import KeyReader
    link = F.window
    rospy.logwarn("[仅联调] 不解锁，不发设定点。T 找窗，点选后 K 回车看建议，M 取消，J 退出")
    try:
        with KeyReader() as keys:
            while not rospy.is_shutdown():
                now = rospy.Time.now().to_sec()
                move, flags, eof, count = keys.poll()
                state, landed = F.tele.fcu_status()
                if not state or state.armed or state.mode != "MANUAL" or landed != 1:
                    return 1
                est = F.tele.navigation_estimate(rospy.Time.now(), C.VISION_LOST_LAND_S)
                if est is None or est.reset_count != F.site_report["patrol_reset_count"]:
                    rospy.logerr("视觉源或局部定位失效，结束仅联调")
                    return 1
                if eof or flags.intersection("jlx"):
                    return 0
                if move or "m" in flags:
                    link.reset()
                elif flags == {"t"} and not link.epoch:
                    link.reset(start=True)
                else:
                    link.operator(now, flags, count)
                link.heartbeat(now)
                row = link.fresh(now)
                rospy.loginfo_throttle(1., "[仅联调] " + (str(row) if row else "等待新鲜回执"))
                rospy.sleep(.05)
    finally:
        link.reset()
        link.heartbeat(rospy.Time.now().to_sec())
