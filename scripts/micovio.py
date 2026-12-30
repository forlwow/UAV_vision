"""OWL2 单视觉源台架切换。只在明确选择 --bench-switch 时允许改串口并重启。"""
import argparse
import math
import re
import subprocess
import sys
import time

if __package__:
    from ._px4_console import Console
else:
    from _px4_console import Console


FIRMWARE = "2e8918da66af37922ededee1cc2d2efffec4cfb2"
VINS = "/vins_estimator"
CONTROL = "/geometric_controller"
PLANNER = ("/ego_planner_node", "/traj_server", "/waypoint_generator", "/odom_visualization")
VISION = ("/mavros/vision_pose/", "/mavros/vision_speed/", "/mavros/mocap/",
          "/mavros/odometry/out", "/vins_estimator/odometry")
BAUD = "SER_TEL1_BAUD"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def uart(status):
    ports = [s for s in status.split("instance #") if "/dev/ttyS1 @" in s]
    require(len(ports) == 1, "无法唯一识别 PX4 UART2 /dev/ttyS1")
    match = re.search(r"/dev/ttyS1 @(\d+)\)", ports[0])
    require(match, "无法识别 UART2 实际波特率")
    peers = re.findall(r"received from sysid:\s*(\d+) compid:\s*(\d+)", ports[0])
    require(all(pair == ("1", "197") for pair in peers), "UART2 有未知设备，拒绝接管")
    peer = re.search(r"received from sysid:\s*1 compid:\s*197:\s*(\d+),.*?last (\d+) ms ago", ports[0])
    require(not peers or peer, "无法核对 UART2 对端计数")
    return int(match[1]), (int(peer[1]), int(peer[2])) if peer else None


def param(console, name):
    s = console.read("param show " + name)
    m = re.search(r"^([ x+*]*)" + name + r"\s*\[[^\]]+\]\s*:\s*([-+0-9.eE]+)\s*$", s, re.M)
    require(m, "参数回读失败 " + name)
    return float(m[2]), m[1].strip()


def fields(s):
    return dict(re.findall(r"^\s*(\w+):\s*([^\s]+)", s, re.M))


def fresh(s, limit):
    match = re.search(r"\btimestamp:\s*(\d+)\s*\(([0-9.]+) seconds ago\)", s)
    require(match and int(match[1]) > 0 and float(match[2]) <= limit, "PX4 样本缺失或过期")
    return int(match[1])


# 日常入口与飞前检查共用。临时台架切换仍允许原有气压主高。
VISION_PROFILE = {BAUD: 921600, "EKF2_AID_MASK": 56, "EKF2_HGT_MODE": 3,
                  "EKF2_RNG_AID": 0, "MPC_ALT_MODE": 0}


def check_profile(console):
    for key, expected in VISION_PROFILE.items():
        value, marker = param(console, key)
        # 本机 PX4 1.12 的 bit 5 只控制多旋翼阻力融合。其他位变化仍需复核。
        allowed = (expected, expected ^ (1 << 5)) if key == "EKF2_AID_MASK" else (expected,)
        require(value in allowed and "*" not in marker,
                "%s=%s (%s)，需要已保存的 %s" % (key, value, marker, " 或 ".join(map(str, allowed))))
        if value != expected:
            print("[定位] EKF2_AID_MASK=24，未启用阻力融合，继续核对实际视觉融合。", file=sys.stderr)



def check_fusion(status, vision_height=True):
    require(status.get("cs_ev_pos") == status.get("cs_ev_yaw") == "True"
            and status.get("reject_hor_pos") == status.get("reject_yaw") == "False",
            "视觉位置或航向未融合，或估计器拒绝观测")
    if vision_height:
        require(status.get("cs_ev_hgt") == "True" and all(status.get(k) == "False" for k in
                ("reject_ver_pos", "cs_baro_hgt", "cs_rng_hgt", "cs_gps_hgt", "cs_ev_vel")),
                "需要视觉主高且未拒绝垂直位置，关闭其他主高度与视觉速度融合")


def check_local(data, vision_height=True):
    require(data.get("xy_valid") == data.get("v_xy_valid") == "True", "PX4 水平位置或速度无效")
    if vision_height:
        require(data.get("z_valid") == data.get("v_z_valid") == "True"
                and all(math.isfinite(float(data.get(key, "nan"))) for key in ("z", "vz")),
                "PX4 高度或垂直速度无效")


def check_sample(visual, flags, local, vision_height=True):
    stamp = fresh(visual, .25)
    data = fields(visual)
    require(all(math.isfinite(float(data.get(k, "nan"))) for k in ("x", "y", "z", "vx", "vy", "vz")),
            "视觉位姿或速度无效，不能确认 MicoVIO")
    fresh(flags, 2)
    check_fusion(fields(flags), vision_height)
    fresh(local, .5)
    check_local(fields(local), vision_height)
    return stamp


def inspect_graph(graph, allowed=()):
    pubs, subs, services = graph
    nodes = {n for _, names in pubs + subs + services for n in names}
    require("/mavros" in nodes and "/flight_ctrl" not in nodes, "MAVROS 不在运行，或飞行任务尚未退出")
    for topic, names in pubs:
        if topic.startswith(VISION):
            unexpected = set(names) - ({VINS} & set(allowed))
        elif topic.startswith("/mavros/setpoint_") or topic in (
                "/mavros/actuator_control", "/mavros/manual_control/send", "/mavros/rc/override"):
            # MAVROS 自身发布 target_* 和 setpoint_trajectory/desired 等回报。
            unexpected = set(names) - {"/mavros"} - ({CONTROL} & set(allowed))
        else:
            continue
        require(not unexpected, "存在其他视觉或控制输入 %s %s" % (topic, sorted(unexpected)))
    require(VINS not in nodes or VINS in allowed, "检测到 VINS 仍在运行")
    return nodes


def stop_list(args):
    names = [CONTROL, *PLANNER]
    if not args.planner_only:
        names.append(VINS)
    if args.stop_captain:
        names.append("/captain")
    if args.stop_stereo:
        names.append("/stereo_cam")
    return names


def check_camera(graph, targets):
    if "/stereo_cam" in targets:
        users = {node for t, ns in graph[1] if t.startswith("/stereo_cam/") for node in ns}
        require(not users.difference(targets), "旧双目仍被其他节点使用 " + str(sorted(users.difference(targets))))


class Aircraft:
    def __init__(self):
        import rosgraph
        import rospy
        from mavros_msgs.msg import ExtendedState, State
        rospy.init_node("owl_micovio_setup", anonymous=True, disable_signals=True)
        self.ros = rospy
        self.master = rosgraph.Master(rospy.get_name())
        self.state_type = State
        self.ext_type = ExtendedState
        self.console = Console()

    def graph(self):
        return self.master.getSystemState()

    def ground(self):
        ros = self.ros
        state = ros.wait_for_message("/mavros/state", self.state_type, timeout=4)
        ext = ros.wait_for_message("/mavros/extended_state", self.ext_type, timeout=4)
        require(state.connected and not state.armed and state.mode == "MANUAL"
                and ext.landed_state == self.ext_type.LANDED_STATE_ON_GROUND,
                "需要已连接、MANUAL、落地、未解锁")
        for msg in (state, ext):
            require(0 < msg.header.stamp.to_sec() and -.1 <= (ros.Time.now() - msg.header.stamp).to_sec() < 3,
                    "飞控状态时间戳异常")

    def idle(self):
        self.ground()
        s = self.console.read("listener vehicle_land_detected")
        fresh(s, 2)
        d = fields(s)
        require(d.get("landed") == "True" and d.get("horizontal_movement") == "False"
                and d.get("vertical_movement") == "False", "飞机未静止落地")

    def connect(self):
        self.ground()
        self.console.open()
        version = self.console.read("ver all")
        require(FIRMWARE in version and "PX4_FMU_V4" in version, "仅适用已核对的 OWL2 PX4 1.12.3 固件")
        self.idle()

    def cleanup(self, targets):
        keep = [VINS] if VINS not in targets else []
        graph = self.graph()
        check_camera(graph, targets)
        nodes = inspect_graph(graph, targets + keep)
        pending = [n for n in targets if n in nodes]
        if pending:
            print("本次停用", " ".join(pending), flush=True)
            self.idle()
            graph = self.graph()
            inspect_graph(graph, targets + keep)
            check_camera(graph, targets)
            # 只停止列出的 ROS 节点。保留共享 ROS master、MAVROS、系统监测和网络。
            subprocess.run(["rosnode", "kill", *pending], check=True, timeout=15)
        for _ in range(20):
            graph = self.graph()
            if not set(targets).intersection(inspect_graph(graph, targets + keep)):
                inspect_graph(graph, keep)
                return
            time.sleep(.25)
        raise RuntimeError("目标节点未退出或被重新拉起，停止后续操作")


def wait_saved(c, expected):
    for _ in range(15):
        if param(c, BAUD) == expected:
            return
        time.sleep(.3)
    raise RuntimeError("UART2 启动参数未确认保存，请检查 " + BAUD)


def check_switch(c):
    require(param(c, BAUD) == (57600, "x"), "只支持出厂默认 57600，拒绝覆盖自定义设置")
    require(param(c, "MAV_1_CONFIG")[0] == 101 and param(c, "MAV_1_FORWARD")[0] == 0,
            "TELEM1 分配或转发配置与台架不符")
    require("auto save: on" in c.read("param status"), "未确认 PX4 参数自动保存")
    changed = c.read("param show -c", timeout=12)
    require("parameters used." in changed and not re.search(r"^[ x+]*\*", changed, re.M),
            "存在未保存参数或参数清单不完整，拒绝重启")


def wait_vision_off(air):
    # VINS 退出数秒后，EKF 仍可能短暂保留融合标志。
    deadline = time.monotonic() + 20
    while True:
        inspect_graph(air.graph())
        visual = air.console.read("listener vehicle_visual_odometry")
        age = re.search(r"\btimestamp:\s*\d+\s*\(([0-9.]+) seconds ago\)", visual)
        inactive = "never published" in visual.lower() or (age and float(age[1]) > 2)
        flags = air.console.read("listener estimator_status_flags")
        fresh(flags, 2)
        status = fields(flags)
        if inactive and status.get("cs_ev_pos") == status.get("cs_ev_yaw") == "False":
            return
        require(time.monotonic() < deadline, "视觉数据仍在更新或原视觉仍在融合，拒绝切换")
        time.sleep(.6)


def temporary_switch(air):
    """仅从本机原始默认值出发。重启后立即恢复下次启动值，绝不重试重启。"""
    c = air.console
    check_switch(c)
    require(uart(c.read("mavlink status")) == (57600, None), "串口状态已变化")
    wait_vision_off(air)
    air.idle()
    inspect_graph(air.graph())
    restore = True
    try:
        c.read("param set SER_TEL1_BAUD 921600")
        wait_saved(c, (921600, "x +"))
        air.idle()
        inspect_graph(air.graph())
        print("台架切换，等待飞控重新连接。若中断，请先核对 SER_TEL1_BAUD 并保持 VINS 关闭。", flush=True)
        restore = False
        c.reboot_once()
        time.sleep(6)
        deadline = time.monotonic() + 45
        while True:
            try:
                air.connect()
                restore = True
                break
            except (RuntimeError, air.ros.ROSException):
                c.close()
                if time.monotonic() > deadline:
                    raise RuntimeError("重连失败，启动值可能仍为 921600，禁止启动 VINS")
                time.sleep(1)
    finally:
        # 重启前中断也应尽可能撤销本次写入。不可在未知飞控或未重连时发送命令。
        if restore:
            air.idle()
            if param(c, BAUD)[0] == 921600:
                c.read("param reset SER_TEL1_BAUD")
            wait_saved(c, (57600, "x"))
            print("已恢复下次启动值 57600。运行速率另行核对。")
        else:
            print("未确认恢复，启动值可能仍为 921600，请勿重启机载端或运行 VINS。", file=sys.stderr)


def verify(air, targets, check_only=False, vision_height=True):
    c = air.console
    previous = None
    deadline = time.monotonic() + 22
    while True:
        nodes = inspect_graph(air.graph(), [CONTROL] if check_only else [])
        require(not set(targets).intersection(nodes), "原厂节点仍在运行")
        baud, peer = uart(c.read("mavlink status"))
        require(baud == 921600, "UART2 运行速率不是 921600")
        try:
            require(peer and peer[1] < 250, "UART2 没有新鲜的系统 1 / 组件 197 报文")
            stamp = check_sample(c.read("listener vehicle_visual_odometry"),
                                 c.read("listener estimator_status_flags"),
                                 c.read("listener vehicle_local_position"), vision_height)
            if previous and peer[0] > previous[0] and stamp > previous[1]:
                print("UART2 @921600，组件 197 持续更新，PX4 已融合视觉位置和航向。"
                      + ("视觉主高和垂直状态有效。" if vision_height else "台架未核验主高度。"))
                return
            previous = (peer[0], stamp)
            reason = "接收计数或采样时间没有前进"
        except RuntimeError as exc:
            previous = None
            reason = str(exc)
        require(time.monotonic() < deadline, reason)
        time.sleep(.5)


def wait_for_peer(air, targets):
    """冷启动可能尚未收到首帧。确认对端前保留现有节点，等待期间不改变配置。"""
    deadline = time.monotonic() + 22
    print("等待 MicoVIO 初始化，暂时保留原节点。", flush=True)
    while time.monotonic() < deadline:
        air.ground()
        inspect_graph(air.graph(), targets)
        baud, peer = uart(air.console.read("mavlink status"))
        require(baud == 921600, "等待期间 UART2 运行速率改变")
        if peer and peer[1] < 250:
            air.idle()
            return
        time.sleep(.5)
    raise RuntimeError("未见组件 197 的新报文，已保留原节点，请检查模块供电和串口")


def run(air, args):
    air.connect()
    c = air.console
    targets = stop_list(args)
    if args.planner_only:
        air.cleanup(targets)
        air.idle()
        print("原厂规划及竞争控制器已退出，未切换定位。")
        return
    baud, peer = uart(c.read("mavlink status"))
    print("UART2 实际 %d，参数 %d，MAVROS 地面站 %s" %
          (baud, param(c, BAUD)[0], air.ros.get_param("/mavros/gcs_url", "未知")))
    if args.vins_guard:
        require(baud == 57600 and not peer and param(c, BAUD)[0] == 57600
                and param(c, "EKF2_HGT_MODE")[0] == 0,
                "拒绝启动 VINS，请先恢复运行与保存的 57600 和气压主高并确认单源")
        inspect_graph(air.graph(), [CONTROL, VINS])
        return
    print("检测到待停节点", sorted(set(targets).intersection(inspect_graph(air.graph(), targets))))
    require(baud == 921600 or (baud == 57600 and args.bench_switch),
            "未切换到 921600。已保留原节点，台架切换须显式选择 --bench-switch")
    if not args.bench_switch:
        check_profile(c)
    if not args.check_only:
        if baud == 57600:
            require(not peer, "UART2 连接状态异常")
            check_switch(c)
            require(sys.stdin.isatty() and input("将临时写入波特率并重启飞控一次。确认已接 MicoVIO、拆桨或隔离动力，输入 BENCH 继续 > ") == "BENCH",
                    "未确认台架条件，取消切换")
        if baud == 921600 and (not peer or peer[1] >= 250):
            wait_for_peer(air, targets)
            if not args.bench_switch:
                check_profile(c)
        air.cleanup(targets)
        if baud == 57600:
            temporary_switch(air)
    verify(air, [] if args.check_only else targets, args.check_only, not args.bench_switch)
    print("当前视觉偏移，前 / 右 / 下 (m)", *(param(c, "EKF2_EV_POS_" + axis)[0] for axis in "XYZ"))
    air.idle()
    inspect_graph(air.graph(), [CONTROL] if args.check_only else [])
    if args.bench_switch:
        print("临时台架模式，未验证主高度配置，禁止起飞。")
    else:
        print("定位检查通过，未修改飞控参数。仍需执行任务预检。")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="只读查询，不停节点、不切换")
    mode.add_argument("--planner-only", action="store_true", help="仅清理原厂 EGO 和竞争控制器，保留定位")
    mode.add_argument("--bench-switch", action="store_true", help="仅台架，57600 时确认后临时切换并重启飞控")
    mode.add_argument("--vins-guard", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stop-stereo", action="store_true", help="同时停止旧定位双目")
    parser.add_argument("--stop-captain", action="store_true", help="同时停止原厂 captain，影响原厂云台联动")
    parser.add_argument("--dry-run", action="store_true", help="离线查看计划")
    args = parser.parse_args()
    if args.planner_only and args.stop_stereo:
        parser.error("--planner-only 保留 VINS，不能配合 --stop-stereo")
    if args.check_only and (args.stop_stereo or args.stop_captain):
        parser.error("--check-only 不接受停用节点选项")
    if args.dry_run:
        print("离线预览，不访问 ROS 或飞控。复用 MAVROS，检查 MANUAL / 落地 / 未解锁 / 静止。")
        if not args.check_only and not args.vins_guard:
            print("只停以下在运行的节点", *stop_list(args))
        if args.bench_switch:
            print("仅 57600 且人工确认 BENCH 后临时切换，重启飞控一次，恢复启动值。")
        if args.vins_guard:
            print("检查 UART2 运行与保存均为 57600、气压主高和单源。")
        elif not args.planner_only:
            print("检查 UART2 @921600、组件 197、视觉里程计和 EKF 融合。")
            if not args.bench_switch:
                print("只读检查视觉主高、Z/VZ 有效和已保存参数", VISION_PROFILE, "（阻力位可不同）")
        return
    air = Aircraft()
    try:
        run(air, args)
    finally:
        air.console.close()


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print("[定位] 未通过检查", error, "。请核对节点、实际速率和启动值，禁止起飞。", file=sys.stderr)
        sys.exit(1)
