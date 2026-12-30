"""OWL2 FMUv4 1.12.3 独立视觉监测。只读 PX4，不将融合位姿当作视觉样本。"""
from contextlib import ExitStack
import fcntl
import math
from pathlib import Path
import re
import struct
import threading
import time

from scripts import micovio as bench
from vb09.flight import config as C

# 仅用于地面 shell 读回间隔。飞行中 LP=1 被动回传仍按任务的视觉时限保护。
CONSOLE_GAP_S = .75
CONSOLE_WINDOW_S = 4.
CONSOLE_MIN_SAMPLES = 17
CONSOLE_TIMEOUT_S = 15.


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
    # listener 可能仍读到上次曝光。同戳也核查重置、坐标系与数值，
    # 由 VisualStream.sample 核对内容一致性，断供仍按最后有效样本判断。
    published = _topic(text, "vehicle_visual_odometry", math.inf if stamp == previous_us else .25)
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
            elif self.last[1:] != (xyz, q, frame, velocity):
                self.fault = "视觉重复时间戳的数据不一致"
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


class PreflightConsole(bench.Console):
    """握手重试和参数读取也需在发包前检查机况。释放控制台不受此限制。"""
    def __init__(self, guard):
        self.guard = guard
        try:
            super().__init__()
        except Exception:
            if getattr(self, "sub", None) is not None:
                self.sub.unregister()
            raise

    def _send(self, data, flags=6):
        if flags:
            self.guard()
        super()._send(data, flags=flags)

    def close(self):
        if self.opened:
            # SERIAL_CONTROL flags=0 无应答。始终尝试发送，已知发布链路断开则拒绝放行。
            try:
                connected = self.pub.get_num_connections()
            finally:
                super().close()
            bench.require(connected and self.pub.get_num_connections(), "释放控制台时 MAVROS 已断开")


class Monitor:
    """地面只读预检。飞行中仅检查 ROS 图及已有的 VISION 回传。"""
    def __init__(self, tele):
        self.tele = tele
        self.visual = VisualStream()
        self.lp = None
        self.limit = min(.6, C.VISION_LOST_LAND_S)
        self._fault = ""
        self.stop = threading.Event()
        self.closed = threading.Event()
        self.ready = threading.Event()
        self.worker = threading.Thread(target=self._run, name="micovio", daemon=True)
        self.graph_ready = threading.Event()
        self.graph_worker = threading.Thread(target=self._watch_graph, name="micovio-graph", daemon=True)
        self.peer = self.deadline = self.checked = None
        self.count = self.peak = 0

    @property
    def reason(self):
        return self.fault or self.visual.reason

    @property
    def fault(self):
        now = time.monotonic()
        deadline = self.deadline
        if not self._fault:
            if self.visual.fault:
                self._fail(self.visual.fault)
            elif deadline is not None and now > deadline:
                self._fail("视觉采样断供超过 %.2fs %s" % (self.limit, self.visual.reason))
            elif self.checked is not None and now - self.checked > 1.5:
                self._fail("ROS 单源检查超时")
        return self._fault

    def _fail(self, reason):
        if not self._fault:
            self._fault = "MicoVIO " + str(reason)
        self.stop.set()

    def close(self):
        self.stop.set()
        self.closed.set()
        if self.worker.is_alive() and self.worker is not threading.current_thread():
            # 只在预检失败或任务退出时等待。覆盖握手、在途 read 和释放。
            self.worker.join(10.)
            if self.worker.is_alive():
                import rospy
                rospy.logerr("MicoVIO 监测线程未退出，请核对 ROS 主站和 PX4 控制台")
        if self.graph_worker.is_alive() and self.graph_worker is not threading.current_thread():
            self.graph_worker.join(.2)  # 主站无响应时，后台只读查询不阻塞退出。

    def _watch_graph(self):
        # 主站 XML-RPC 可能阻塞。不得拖住控制台释放、飞行线程或用迟到的结果刷新时限。
        try:
            while not self.stop.is_set():
                started = time.monotonic()
                check_graph()
                if self.fault or self.stop.is_set():
                    return
                bench.require(time.monotonic() - started <= 1.5, "ROS 单源检查超时")
                self.checked = started
                self.graph_ready.set()
                self.stop.wait(.5)
        except Exception as exc:
            self._fail(exc)
        finally:
            self.graph_ready.set()

    def _ground(self):
        issue = self.fault
        bench.require(not issue and not self.stop.is_set(), issue or "预检已取消")
        state, landed = self.tele.fcu_status(preflight=True)
        if state is None or state.armed or state.mode != "MANUAL" or landed != 1:
            self._fail("只读预检要求新鲜的 MANUAL、未解锁、已落地状态")
            raise RuntimeError(self.fault)

    def _callback(self, msg):
        if self.stop.is_set() or msg.msgid not in (32, 331):
            return
        if (msg.msgid == 331 and self.lp != 1) or (self.lp == 0 and self.ready.is_set()):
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
        if self.lp == 1:
            # LP=0 的地面 uORB 样本只用于核查，不进入飞行遥测或高度证据。
            from nav_msgs.msg import Odometry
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
        self._ground()
        console.open()
        version = self._read(console, "ver all")
        bench.require(bench.FIRMWARE in version and "PX4_FMU_V4" in version, "未核对的 PX4 固件")
        bench.require(not self.stop.is_set(), "预检已取消")
        lp = bench.param(console, "MAV_ODOM_LP")[0]
        bench.require(lp in (0, 1), "未知 MAV_ODOM_LP")
        previous = 0
        for _ in range(2):
            bench.require(not self.stop.is_set(), "预检已取消")
            self._uart(console)
            self._fusion(console)
            local = self._read(console, "listener vehicle_local_position")
            _topic(local, "vehicle_local_position", .5)
            data = bench.fields(local)
            bench.require(data.get("xy_valid") == data.get("v_xy_valid") == "True", "PX4 水平定位无效")
            visual = read_visual(self._read(console, "listener vehicle_visual_odometry"))
            bench.require(visual[0] > previous, "视觉采样时间停滞")
            previous = visual[0]
        self.lp = int(lp)

    def _ground_sample(self, console):
        import rospy
        previous = self.visual.last
        raw = read_visual(self._read(console, "listener vehicle_visual_odometry"),
                          previous[0] if previous else None)
        sample = self.visual.sample(rospy.Time.now().to_sec(), *raw)
        bench.require(not self.fault, self.fault)
        return sample

    def _check_console_samples(self, console):
        """LP=0 的读取频率取决于 shell 往返。慢时多等，不能靠重复曝光凑数。"""
        import rospy
        # 4 秒、4 Hz 原来至少需要 17 帧。保留样本数和观察时长，取消读回速率硬门槛。
        end = time.monotonic() + CONSOLE_TIMEOUT_S
        last_received = last_stamp = None
        while not self.stop.is_set() and time.monotonic() < end:
            sample = self._ground_sample(console)
            now = time.monotonic()
            if now > end:
                break
            if sample is not None:
                stamp = sample[0]
                if last_stamp is not None:
                    bench.require(stamp > last_stamp, "视觉采样时间倒退")
                    gap = max(now - last_received, stamp - last_stamp)
                    if gap > CONSOLE_GAP_S:
                        rospy.logwarn("控制台有效读回间隔 %.3f s，重新累计地面观测" % gap)
                        self.count = self.peak = 0
                    else:
                        self.peak = max(self.peak, gap)
                if not self.count:
                    self.start = now
                self.count += 1
                last_received, last_stamp = now, stamp
                elapsed = now - self.start
                if elapsed >= CONSOLE_WINDOW_S and self.count >= CONSOLE_MIN_SAMPLES:
                    # 首尾各核对 UART 和融合，不让额外的命令挤占连续读回时间。
                    self._uart(console)
                    self._fusion(console)
                    # 末帧也必须新鲜。允许同一曝光或单次慢应答重读，不能沿用旧值。
                    final_end = time.monotonic() + CONSOLE_GAP_S
                    while True:
                        final = self._ground_sample(console)
                        bench.require(time.monotonic() <= final_end, self.visual.reason or "复查后视觉采样超时")
                        if final is not None and final[0] > stamp:
                            break
                        self.stop.wait(.015)
                    rospy.loginfo("MicoVIO LP=0 地面预检 %d 帧 / %.2f s，控制台读回 %.2f Hz，"
                                  "最大有效间隔 %.3f s" %
                                  (self.count, elapsed, (self.count - 1) / elapsed, self.peak))
                    return
            self.stop.wait(.015)
        raise RuntimeError(self.fault or self.visual.reason or "控制台未取得连续的新鲜视觉样本")

    def _monitor(self, console):
        if self.lp == 0:
            return self._check_console_samples(console)
        import rospy
        fusion = uart = time.monotonic()
        while not self.stop.is_set() and not self.fault:
            now = time.monotonic()
            if now - fusion >= 1.:
                self._fusion(console)
                fusion = now
            elif now - uart >= 2.5:
                self._uart(console)
                uart = now
            if self.fault:
                raise RuntimeError(self.fault)
            elapsed = time.monotonic() - self.start if self.count else 0.
            if elapsed >= 4.:
                hz = (self.count - 1) / elapsed
                bench.require(hz >= 4., "4 秒内有效视觉采样仅 %.1f Hz，要求至少 4 Hz" % hz)
                rospy.loginfo("MicoVIO 地面预检 MAV_ODOM_LP=%d，%.1f Hz，新样本年龄上限 0.25 s，"
                              "接收下一帧时上一帧年龄峰值 %.3f / %.2f s"
                              % (self.lp, hz, self.peak, self.limit))
                return
            self.stop.wait(.05)
        raise RuntimeError(self.fault or "预检已取消")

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
                self.graph_worker.start()
                bench.require(self.graph_ready.wait(1.5), "ROS 单源检查超时")
                self._ground()
                bench.require(self.checked is not None, "ROS 单源未核实")
                with ExitStack() as visual:
                    with ExitStack() as shell:
                        console = PreflightConsole(self._ground)
                        shell.callback(console.pub.unregister)
                        shell.callback(console.sub.unregister)
                        shell.callback(console.close)
                        sub = rospy.Subscriber("/mavlink/from", Mavlink, self._callback, queue_size=400)
                        visual.callback(sub.unregister)
                        self._prepare(console)
                        self._monitor(console)
                        self._ground()
                    if self.lp == 0:
                        visual.close()
                    # close、各 unregister 任一异常均不能发布成功信号。
                    self._ground()
                    rospy.loginfo("MicoVIO 控制台已释放，飞行中%s" %
                                  ("被动检查 VISION 回传和 ROS 单源" if self.lp else "仅检查 ROS 单源和 PX4 融合定位"))
                    self.ready.set()
                    # 故障会停止采样，但交接、降落期间仍须持有定位互斥锁。
                    self.closed.wait()
        except Exception as exc:
            self._fail(exc)
        finally:
            if not self.ready.is_set():
                self._fail("预检未完成")
                self.ready.set()


def subscribe(tele):
    """仅构造。先等任务预检确认未解锁，再访问 PX4。"""
    return Monitor(tele)


def check_source(stream):
    """只在未解锁预检时等待实测。包括 UART2 计数复查，不允许静默换源。"""
    stream.worker.start()
    if not stream.ready.wait(25.):
        stream._fail("等待连续采样超时 " + stream.visual.reason)
    if stream.fault or stream.stop.is_set():
        stream.close()
        raise RuntimeError(stream.fault or "MicoVIO 预检已取消")
