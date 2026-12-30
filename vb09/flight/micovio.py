"""FMUv4 1.12.3 的视觉回传守卫。绝不把飞控融合后的 ODOMETRY 当作视觉心跳。"""
import math
import struct


def check_graph():
    import rosgraph
    import rospy
    from scripts import micovio as bench

    own = rospy.get_name()
    graph = rosgraph.Master(own).getSystemState()
    bench.inspect_graph([[(topic, [name for name in names if name != own]) for topic, names in group]
                         for group in graph])


def check_source():
    """只在未解锁预检时读取串口对端、uORB 和实际融合标志。无参数写入。"""
    from scripts import micovio as bench

    console = bench.Console()
    try:
        console.open()
        version = console.read("ver all")
        bench.require(bench.FIRMWARE in version and "PX4_FMU_V4" in version, "未核对的 PX4 固件")
        bench.require(bench.param(console, "MAV_ODOM_LP")[0] == 1,
                      "需台架核对 MAV_ODOM_LP=1，默认 0 仅返回融合结果")
        previous = None
        for _ in range(2):
            check_graph()
            baud, peer = bench.uart(console.read("mavlink status"))
            bench.require(baud == 921600 and peer and peer[1] < 250, "UART2 需要 921600 和新鲜的组件 197")
            stamp = bench.check_sample(console.read("listener vehicle_visual_odometry"),
                                       console.read("listener estimator_status_flags"),
                                       console.read("listener vehicle_local_position"))
            if previous:
                bench.require(peer[0] > previous[0] and stamp > previous[1], "MicoVIO 对端或位姿停更")
            previous = peer[0], stamp
    finally:
        console.close()


class VisualStream:
    """用同一 FCU 的 LOCAL_POSITION_NED 校对开机时间。正常更新三次后才交给安全监视。"""
    def __init__(self):
        self.anchor = self.last = None
        self.count = 0
        self.fault = ""
        self.reason = "没有收到 PX4 视觉回传"

    def feed(self, msg, now):
        if ((msg.sysid, msg.compid) != (1, 1) or msg.msgid not in (32, 331)
                or msg.framing_status != msg.FRAMING_OK or self.fault):
            return None
        data = struct.pack("<%dQ" % len(msg.payload64), *msg.payload64)[:msg.len]
        if msg.msgid == 32:
            if len(data) >= 4:
                self.anchor = (now, struct.unpack_from("<I", data)[0] * .001)
            return None
        if len(data) < 232 or data[231] != 2 or data[228] not in (1, 20) or data[229] != 12:
            self.reason = "非视觉 ODOMETRY 或坐标系错误，请核对 MAV_ODOM_LP=1"
            if self.last:
                self.fault = self.reason
            return None
        us, x, y, z, w, i, j, k, vx, vy, vz = struct.unpack_from("<Q10f", data)
        t = us * 1.e-6
        if not self.anchor or not 0 <= now - self.anchor[0] <= .25:
            self.reason = "缺少 LOCAL_POSITION_NED 时间基准"
            return None
        age = self.anchor[1] + (now - self.anchor[0]) - t
        if not -.05 <= age <= .20 or us == 0:
            self.reason = "视觉曝光时钟异常或过期"
            return None
        xyz, q = (x, y, z), (w, i, j, k)
        if (not all(map(math.isfinite, xyz + q + (vx, vy, vz))) or not .98 <= math.hypot(*q) <= 1.02
                or data[230] or (len(data) > 232 and data[232] == 0)):
            self.fault = "视觉回传无效或重置"
            return None
        if self.last:
            dt = t - self.last[0]
            if dt == 0:
                return None
            if (dt < 0 or data[228] != self.last[3] or math.dist(xyz, self.last[1]) > .15 + 3 * min(dt, .25)
                    or abs(sum(a*b for a, b in zip(q, self.last[2]))) < .96):
                self.fault = "视觉时间倒退、位置或姿态跳变"
                return None
            if dt > .25:
                self.count = 0
        self.last = (t, xyz, q, data[228])
        self.count += 1
        if self.count < 3:
            return None
        # q_ENU_FLU = q_ENU_NED * q_NED_FRD * q_FRD_FLU (等价四元数可整体反号)
        s = math.sqrt(.5)
        return (now - max(age, 0.), (y, x, -z), (s*(i+j), s*(i-j), s*(w-k), s*(w+k)),
                (vx, -vy, -vz))


def subscribe(tele):
    import rospy
    from mavros_msgs.msg import Mavlink
    from nav_msgs.msg import Odometry

    stream = VisualStream()

    def callback(msg):
        now = rospy.Time.now().to_sec()
        if msg.msgid not in (32, 331) or not -.05 <= now - msg.header.stamp.to_sec() <= .15:
            return
        sample = stream.feed(msg, now)
        if sample:
            stamp, point, quat, velocity = sample
            odom = Odometry()
            odom.header.stamp = rospy.Time.from_sec(stamp)
            odom.header.frame_id, odom.child_frame_id = "world", "base_link"
            p, q, v = odom.pose.pose.position, odom.pose.pose.orientation, odom.twist.twist.linear
            p.x, p.y, p.z = point
            q.x, q.y, q.z, q.w = quat
            v.x, v.y, v.z = velocity
            tele.set_vins_odom(odom)

    def guard(event):
        # ROS 主站查询在独立定时线程运行，绝不阻塞设定点发布或键盘接管。
        if stream.fault:
            return
        try:
            check_graph()
        except Exception as exc:
            stream.fault = "MicoVIO 单源监视失败 " + str(exc)

    stream.guard = rospy.Timer(rospy.Duration(.5), guard)
    stream.sub = rospy.Subscriber("/mavlink/from", Mavlink, callback, queue_size=100)
    return stream
