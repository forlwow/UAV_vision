"""选择唯一的外部视觉源。控制位姿、速度和姿态始终取 PX4 的局部估计。"""
from pathlib import Path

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


class MicoVIOProvider:
    name = "micovio"
    label = "MicoVIO"
    strict = True
    frame = "micovio_local"  # 任意水平原点与航向，只有向上 Z 增量可用于高度复核

    def __init__(self):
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
        self.checked = True

    def sample_issue(self, odom, now, max_age):
        if not self.checked:
            return self.reason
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
