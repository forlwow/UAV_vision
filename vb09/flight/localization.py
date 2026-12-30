"""选择唯一的外部视觉源。控制位姿、速度和姿态始终取 PX4 的局部估计。"""
import math
from pathlib import Path
import time

from vb09.flight import config as C


def provider_for(report):
    report = report or {}
    name = report.get("localization", "micovio" if report.get("micovio") else "vins")
    if name == "vins" and not report.get("micovio"):
        return VinsProvider()
    if name == "micovio":
        return MicoVIOProvider()
    raise ValueError("未知或冲突的定位源 %r" % name)


def check_startup(name):
    """旧启动器无标记时仍执行原预检。标记存在时禁止跨源启动。"""
    path = Path.home() / ".uav_localization"
    try:
        selected = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return
    if selected != name:
        raise ValueError(f"机载启动定位源 {selected!r} 与任务 {name!r} 不一致，请核对 {path}")


class VinsProvider:
    name = "vins"
    label = "VINS"
    strict = False
    raw_required = True
    lp = checked = None
    frame = "world"
    fault = ""
    reason = "未收到 VINS 原始里程计"

    def __init__(self):
        self.sub = None

    def subscribe(self, tele):
        import rospy
        from nav_msgs.msg import Odometry
        self.sub = rospy.Subscriber("/vins_estimator/odometry", Odometry, tele.set_visual_odom)

    def check_source(self):
        # 旧入口只在巡逻和窗户要求原始里程计，普通任务保留缺测告警。
        pass

    def sample_issue(self, odom, now, max_age):
        # 保留历史 VINS 按接收时间判断供的逻辑，采集时戳另用于高度证据。
        return ""

    def close(self):
        if hasattr(self.sub, "unregister"):
            self.sub.unregister()


class FusionGuard:
    """由 Telemetry 锁保护。监视 MAVROS 输出，不能证明上游视觉仍在融合。"""

    def __init__(self):
        self.last = {}
        self.fault = ""
        self.changed = None
        self.ground = {}

    def ground_status(self, topic, msg, values):
        """模式和着陆状态同戳不续期。此检查只约束地面预检与解锁。"""
        header = getattr(msg, "header", None)
        stamp = header.stamp.to_sec() if header is not None else 0.
        previous = self.ground.get(topic)
        if previous and stamp <= previous[0]:
            if stamp < previous[0] or values != previous[2]:
                self.ground[topic] = (previous[0], 0., values)
            return
        self.ground[topic] = (stamp, time.monotonic() + 3., values)

    def ground_fresh(self, now):
        return (len(self.ground) == 2 and all(
            stamp > 0 and -.05 <= now - stamp <= 3. and time.monotonic() <= deadline
            for stamp, deadline, _ in self.ground.values()))

    def feed(self, topic, msg, received, values, valid, checked):
        """按消息戳和本机单调时钟双重计时。相同戳不能续期或改写上一帧。"""
        now = time.monotonic()
        header = getattr(msg, "header", None)
        stamp = header.stamp.to_sec() if header is not None else 0.
        frame = getattr(header, "frame_id", "")
        age = received.to_sec() - stamp
        limit = 2. if topic == "EKF" else .35
        previous = self.last.get(topic)
        problem = ""
        if not valid:
            problem = "数据无效"
        elif not stamp > 0 or not -.05 <= age <= limit:
            problem = "时间戳异常或过期"
        elif previous:
            last_stamp, deadline, last_frame, last_values = previous
            if checked and (now > deadline or stamp - last_stamp > limit):
                self.fault = self.fault or "PX4 " + topic + "断流"
            if stamp < last_stamp:
                problem = "时间倒退"
            elif frame != last_frame:
                problem = "坐标系变化"
            elif stamp == last_stamp:
                if values == last_values:
                    return False
                problem = "重复时间戳的数据不一致"
            elif topic == "位姿":
                q, old = values[3:], last_values[3:]
                if (math.dist(values[:3], last_values[:3]) > C.POSE_JUMP_MAX
                        or abs(sum(a*b for a, b in zip(q, old))) < .96 * math.hypot(*q) * math.hypot(*old)):
                    problem = "位置或姿态跳变"
        if problem and checked:
            self.fault = self.fault or "PX4 " + topic + problem
            return False
        if not valid or not stamp > 0 or not -.05 <= age <= limit:
            return False
        timeout = min(limit - max(age, 0.), C.POSE_STALE_SEC if topic == "位姿" else limit)
        self.last[topic] = (stamp, now + timeout, frame, values)
        # 正常静置时 EKF 标志可完全相同。仅匹配位姿、四元数和速度全部不变。
        if topic != "EKF" and (not previous or previous[3] != values):
            self.changed = now
        return True

    def issue(self):
        now = time.monotonic()
        for topic in ("位姿", "速度", "EKF"):
            item = self.last.get(topic)
            if not item or now > item[1]:
                self.fault = self.fault or "PX4 " + topic + "缺失或断流"
        if self.changed is not None and now - self.changed >= 1.:
            self.fault = self.fault or "PX4 位姿和速度冻结"
        return self.fault


class MicoVIOProvider:
    name = "micovio"
    label = "MicoVIO"
    strict = True
    frame = "micovio_local"  # 任意水平原点与航向，只有向上 Z 增量可用于高度复核

    def __init__(self):
        self.guard = FusionGuard()
        self.lp = None
        self.stream = None
        self.checked = False

    def subscribe(self, tele):
        from vb09.flight import micovio
        self.stream = micovio.subscribe(tele)

    def check_source(self):
        from vb09.flight import micovio
        self.checked = False
        if not C.VISION_LOST_ENABLE or not 0 < C.VISION_LOST_LAND_S <= .6:
            raise ValueError("MicoVIO 须启用视觉断供保护，时限不超过 0.6 s")
        micovio.check_source(self.stream)
        if self.stream.lp not in (0, 1):
            raise ValueError("MicoVIO 预检未确认 MAV_ODOM_LP")
        self.lp = self.stream.lp
        self.checked = True

    @property
    def raw_required(self):
        # 未通过预检时禁止走无原始流的分支。
        return not self.checked or self.lp != 0

    def sample_issue(self, odom, now, max_age):
        if not self.checked:
            return self.reason
        if not self.raw_required:
            return "MAV_ODOM_LP=0，无原始视觉回传"
        if (getattr(odom.header, "frame_id", "") != self.frame
                or getattr(odom, "child_frame_id", "") != "base_link"):
            return "MicoVIO 观测坐标系错误"
        stamp = odom.header.stamp.to_sec()
        if stamp <= 0 or not -.05 <= now.to_sec() - stamp <= max_age:
            return "MicoVIO 采集时间异常或已过期"
        return ""

    @property
    def fault(self):
        return self.stream.fault if self.stream is not None else ""

    @property
    def reason(self):
        if not self.checked:
            return "MicoVIO 单源与融合预检尚未通过"
        return self.stream.reason or "未收到 MicoVIO 原始里程计"

    def close(self):
        if self.stream is not None:
            self.stream.close()
