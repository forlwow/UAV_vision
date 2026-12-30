"""OWL2 FMUv4 1.12.3 独立视觉监测。只读 PX4，不将融合位姿当作视觉样本。"""
import fcntl
import math
from pathlib import Path
import re
import struct
import threading
import time

from scripts import micovio as bench
from vb09.flight import config as C


def check_graph():
    import rosgraph
    import rospy

    own = rospy.get_name()
    graph = rosgraph.Master(own).getSystemState()
    others = [[(topic, [name for name in names if name != own]) for topic, names in group]
              for group in graph]
    bench.inspect_graph(others)
    for topic, names in others[0]:
        if topic in ("/mavlink/from", "/mavlink/to"):
            bench.require(not set(names) - {"/mavros"}, "其他 MAVLink 发布者 " + str(names))


def _valid(xyz, q, velocity):
    return (len(q) == 4 and all(map(math.isfinite, xyz + q + velocity))
            and .98 <= math.hypot(*q) <= 1.02)


def _topic(text, name, limit):
    bench.require(re.findall(r"^\s*TOPIC:\s*(\w+)", text, re.M) == [name],
                  "PX4 控制台未返回唯一的 " + name)
    return bench.fresh(text, limit)


def read_visual(text, previous_us=None):
    """该固件的 timestamp_sample 是 FCU 开机微秒。不能使用打印里的无符号差值。"""
    data = bench.fields(text)
    stamp = int(data.get("timestamp_sample", 0))
    if stamp > 0 and stamp == previous_us:
        # listener 可能仍读到上次曝光。由最后一次有效样本的 deadline 判断供。
        _topic(text, "vehicle_visual_odometry", math.inf)
        return None
    published = _topic(text, "vehicle_visual_odometry", .25)
    bench.require(stamp > 0 and -50000 <= published - stamp <= 200000, "视觉采样时钟异常")
    bench.require(data.get("local_frame") == "1" and data.get("velocity_frame") == "3",
                  "需要地固局部 FRD 位姿和机体 FRD 速度")
    bench.require(data.get("reset_counter", "0") == "0", "视觉坐标重置")
    match = re.search(r"^\s*q:\s*\[([^\]]+)\]", text, re.M)
    bench.require(match, "视觉缺少姿态")
    q = tuple(map(float, match[1].split(",")))
    vec = tuple(float(data[k]) for k in ("x", "y", "z", "vx", "vy", "vz"))
    bench.require(_valid(vec[:3], q, vec[3:]), "视觉位姿或速度无效")
    return stamp, vec[:3], q, vec[3:]


class VisualStream:
    """两种外部视觉通道共用采样时钟和连续性检查。LOCAL_POSITION_NED 仅提供开机时钟。"""
    def __init__(self):
        self.anchor = self.last = None
        self.count = 0
        self.fault = ""
        self.reason = "没有收到 PX4 视觉回传"

    def feed(self, msg, now, received=None):
        if ((msg.sysid, msg.compid) != (1, 1) or msg.msgid not in (32, 331)
                or msg.framing_status != msg.FRAMING_OK or self.fault):
            return None
        data = struct.pack("<%dQ" % len(msg.payload64), *msg.payload64)[:msg.len]
        if msg.msgid == 32:
            if len(data) >= 4:
                # 该固件的 #32 time_boot_ms = lpos.timestamp / 1000，
                # #331 time_usec = odom.timestamp_sample。均以 FCU 启动为零点。
                boot = struct.unpack_from("<I", data)[0] * .001
                if self.anchor and boot <= self.anchor[1]:
                    if boot < self.anchor[1]:
                        self.fault = "飞控开机时间倒退"
                    return None
                self.anchor = (now if received is None else received, boot)
            return None
        if len(data) < 232 or data[231] != 2 or data[228] not in (1, 20) or data[229] != 12:
            self.reason = "现有视觉回传通道收到非视觉 ODOMETRY 或坐标系错误"
            if self.last:
                self.fault = self.reason
            return None
        if data[230] or (len(data) > 232 and data[232] == 0):
            self.fault = "视觉回传无效或重置"
            return None
        us, *v = struct.unpack_from("<Q10f", data)
        return self.sample(now, us, tuple(v[:3]), tuple(v[3:7]), tuple(v[7:]), data[228])

    def sample(self, now, us, xyz, q, velocity, frame=None):
        if self.last and us <= self.last[0]:
            if us < self.last[0]:
                self.fault = "视觉采样时间倒退"
            return None  # 重复曝光不更新计数、位姿或时限。
        t = us * 1.e-6
        anchor = self.anchor
        if not anchor or not -.05 <= now - anchor[0] <= .25:
            self.reason = "缺少 LOCAL_POSITION_NED 时间基准"
            return None
        age = anchor[1] + (now - anchor[0]) - t
        if not -.05 <= age <= .25 or us == 0:
            self.reason = "视觉采样时钟异常或过期"
            return None
        if not _valid(xyz, q, velocity):
            self.fault = "视觉位姿或速度无效"
            return None
        if self.last:
            dt = (us - self.last[0]) * 1.e-6
            if (frame != self.last[3] or math.dist(xyz, self.last[1]) > .15 + 3 * min(dt, .25)
                    or abs(sum(a*b for a, b in zip(q, self.last[2]))) < .96):
                self.fault = "视觉坐标系、位置或姿态跳变"
                return None
            if self.last[1:] == (xyz, q, frame, velocity):
                if t - self.unchanged >= 1.:
                    self.fault = "视觉位姿和速度冻结"
                    return None
            else:
                self.unchanged = t
        else:
            self.unchanged = t
        self.last = (us, xyz, q, frame, velocity)
        self.count += 1
        self.reason = ""
        if self.count < 3:
            return None
        x, y, z = xyz
        w, i, j, k = q
        vx, vy, vz = velocity
        # 本机 local_frame=1 是航向任意的地固 FRD。按 ENU 轴序换算，保持独立原点
        # 和航向，仅取上正高度增量供交叉复核。速度从机体 FRD 转到机体 FLU。
        s = math.sqrt(.5)
        return (now - age, (y, x, -z), (s*(i+j), s*(i-j), s*(w-k), s*(w+k)),
                (vx, -vy, -vz))


class Monitor:
    """预检启动唯一控制台线程。飞行线程只读取内存和单调时钟，任何故障均锁存。"""
    def __init__(self, tele):
        self.tele = tele
        self.visual = VisualStream()
        self.source = ""
        self.limit = min(.6, C.VISION_LOST_LAND_S)
        self._fault = ""
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.worker = threading.Thread(target=self._run, name="micovio", daemon=True)
        self.peer = self.deadline = self.checked = None
        self.count = self.peak = 0

    @property
    def reason(self):
        return self.fault or self.visual.reason

    @property
    def fault(self):
        now = time.monotonic()
        if not self._fault:
            if self.visual.fault:
                self._fail(self.visual.fault)
            elif self.deadline is not None and now > self.deadline:
                self._fail("视觉采样断供超过 %.2fs %s" % (self.limit, self.visual.reason))
            elif self.checked is not None and now - self.checked > 1.5:
                self._fail("单源或融合检查线程超时")
        return self._fault

    def _fail(self, reason):
        if not self._fault:
            self._fault = "MicoVIO " + str(reason)
        self.stop.set()
        self.ready.set()

    def close(self):
        self.stop.set()
        if self.worker.is_alive() and self.worker is not threading.current_thread():
            # 仅在 runner 最外层清理时等待。覆盖 Console.open 最坏握手
            # (5 + .2 + 1.8 + 2s)、单次 read (4s) 和关闭确认，勿带锁退出。
            self.worker.join(10.)
            if self.worker.is_alive():
                import rospy
                rospy.logerr("MicoVIO 监测线程未退出，请核对 ROS 主站和 PX4 控制台")

    def _callback(self, msg):
        if self.stop.is_set() or msg.msgid not in (32, 331):
            return
        if msg.msgid == 331 and self.source != "MicoVIO VISION":
            return
        try:
            import rospy
            now, received = rospy.Time.now().to_sec(), msg.header.stamp.to_sec()
            if -.05 <= now - received <= .15:
                self._deliver(self.visual.feed(msg, now, received))
        except Exception as exc:
            self._fail(exc)

    def _deliver(self, sample):
        if self.fault or self.stop.is_set() or sample is None:
            return
        import rospy
        from nav_msgs.msg import Odometry

        stamp, point, quat, velocity = sample
        now = time.monotonic()
        age = rospy.Time.now().to_sec() - stamp
        if self.deadline is not None:
            self.peak = max(self.peak, self.limit + now - self.deadline)
        discontinuity = self.count and (stamp <= self.stamp or now > self.deadline
                                        or stamp + age - self.stamp > self.limit)
        if not -.05 <= age < self.limit or discontinuity:
            self._fail("视觉采样过期或 ROS 时间倒退")
            return
        odom = Odometry()
        odom.header.stamp = rospy.Time.from_sec(stamp)
        odom.header.frame_id, odom.child_frame_id = "micovio_local", "base_link"
        p, q, v = odom.pose.pose.position, odom.pose.pose.orientation, odom.twist.twist.linear
        p.x, p.y, p.z = point
        q.x, q.y, q.z, q.w = quat
        v.x, v.y, v.z = velocity
        self.tele.set_visual_odom(odom, epoch=0)
        self.deadline = now + self.limit - max(0., age)
        self.stamp = stamp
        if not self.count:
            self.start = now
        self.count += 1

    def _read(self, console, command):
        bench.require(not self.stop.is_set(), "采样已取消")
        return console.read(command)

    def _uart(self, console):
        baud, peer = bench.uart(self._read(console, "mavlink status"))
        bench.require(baud == 921600 and peer and peer[1] < 250, "UART2 需要 921600 和新鲜的组件 197")
        bench.require(self.peer is None or peer[0] > self.peer, "UART2 组件 197 停更或重置")
        self.peer = peer[0]

    def _fusion(self, console):
        text = self._read(console, "listener estimator_status_flags")
        _topic(text, "estimator_status_flags", 2.)
        data = bench.fields(text)
        bench.require(data.get("cs_ev_pos") == data.get("cs_ev_yaw") == "True"
                      and data.get("reject_hor_pos") == data.get("reject_yaw") == "False",
                      "视觉位置或航向未融合，或估计器拒绝观测")

    def _prepare(self, console):
        bench.require(not self.stop.is_set(), "预检已取消")
        console.open()
        version = self._read(console, "ver all")
        bench.require(bench.FIRMWARE in version and "PX4_FMU_V4" in version, "未核对的 PX4 固件")
        bench.require(not self.stop.is_set(), "预检已取消")
        lp = bench.param(console, "MAV_ODOM_LP")[0]
        bench.require(lp in (0, 1), "未知 MAV_ODOM_LP")
        previous = 0
        for _ in range(2):
            bench.require(not self.stop.is_set(), "预检已取消")
            check_graph()
            self._uart(console)
            self._fusion(console)
            local = self._read(console, "listener vehicle_local_position")
            _topic(local, "vehicle_local_position", .5)
            data = bench.fields(local)
            bench.require(data.get("xy_valid") == data.get("v_xy_valid") == "True", "PX4 水平定位无效")
            visual = read_visual(self._read(console, "listener vehicle_visual_odometry"))
            bench.require(visual[0] > previous, "视觉采样时间停滞")
            previous = visual[0]
        self.checked = time.monotonic()
        self.source = "MicoVIO VISION" if lp else "MicoVIO uORB"

    def _monitor(self, console):
        import rospy
        graph = fusion = uart = self.checked
        # 交错查询，避免在两次视觉采样之间连续执行多条 shell 命令。
        while not self.stop.is_set() and not self.fault:
            if self.source == "MicoVIO uORB":
                previous = self.visual.last
                visual = read_visual(self._read(console, "listener vehicle_visual_odometry"),
                                     previous[0] if previous else None)
                if visual is not None:
                    self._deliver(self.visual.sample(rospy.Time.now().to_sec(), *visual))
                    bench.require(not self.visual.reason, self.visual.reason)
            now = time.monotonic()
            if now - graph >= .5:
                check_graph()
                graph = now
            if now - fusion >= 1.:
                self._fusion(console)
                fusion = now
            elif now - uart >= 2.5:
                self._uart(console)
                uart = now
            if self.fault:
                return
            self.checked = time.monotonic()
            if not self.ready.is_set() and self.count and self.checked - self.start >= 4.:
                hz = (self.count - 1) / (self.checked - self.start)
                bench.require(hz >= 4., "4 秒内有效视觉采样仅 %.1f Hz，要求至少 4 Hz" % hz)
                rospy.loginfo("%s，MAV_ODOM_LP=%d，只读采样 %.1f Hz，最大样本年龄 %.3f / %.2f s，速度 FLU"
                              % (self.source, int(self.source == "MicoVIO VISION"), hz, self.peak, self.limit))
                self.ready.set()
            self.stop.wait(.015 if self.source == "MicoVIO uORB" else .05)

    def _run(self):
        try:
            import rospy
            from mavros_msgs.msg import Mavlink
            path = Path.home() / ".cache" / "uav-localization.lock"
            path.parent.mkdir(exist_ok=True)
            with path.open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError("定位脚本或诊断工具正在使用 PX4 控制台")
                check_graph()
                console = bench.Console()
                sub = None
                try:
                    sub = rospy.Subscriber("/mavlink/from", Mavlink, self._callback, queue_size=400)
                    self._prepare(console)
                    self._monitor(console)
                except Exception as exc:
                    self._fail(exc)  # 先使上层立即拒绝使用观测，再释放 shell 和 ROS 连接。
                finally:
                    try:
                        console.close()
                    finally:
                        for handle in (sub, console.sub, console.pub):
                            if handle is not None:
                                handle.unregister()
        except Exception as exc:
            self._fail(exc)


def subscribe(tele):
    """仅构造。先等任务预检确认未解锁，再访问 PX4。"""
    return Monitor(tele)


def check_source(stream):
    """只在未解锁预检时等待实测。包括一次周期性 UART2 检查，不允许静默换源。"""
    stream.worker.start()
    if not stream.ready.wait(25.):
        stream._fail("等待连续采样超时 " + stream.visual.reason)
    bench.require(not stream.fault, stream.fault)
