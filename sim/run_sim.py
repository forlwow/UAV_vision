#!/usr/bin/env python3
"""
stage14_mission.py (原 stage12_gate.py) 离线仿真: 桩 rospy + 一个粗糙的 PX4 位置环 + 假识别 (延迟/噪声) + 纸。
  python3 run_sim.py normal|stuck|shadow|virtual|nonormal|oblique|noring|lowbatt|dock|dock_nonormal|dock_vscan|dock_reddot|dash_reddot|dock_reddot_side  [--set K=V ...]
红点场景 (dock_reddot / dash_reddot, 2026-11-08): 目标在 9 m 外, 假识别模拟桥里的 Locator —— 选点回显 (/gate/select)、候选列表、
σ 随距离变小、飞机横向 / 竖直换过 ≥ 0.4 m 视角才给法向; dash_reddot 另有一个低分干扰 (自动选点不该选它)。
20 cm 像素闭环: patrol_dot20_dock / patrol_dot20_dash / patrol_dot20_side_dash / patrol_dot20_loss
  (自动模拟终端输入，需 numpy、cv2、pyzmq、msgpack，见 tools/reddot_mission_test.py)。
降落按键场景见 LAND_KEYS。停靠或影子回手动后按 J 正常降落、L 直接交接，
  另测两种下降中的 L、起飞 L 和冲刺延迟交接。
不是飞行动力学仿真 —— 只用来跑通状态机、检查时间表/停止点/遥测字段和日志。
"""
import json
import math
import os
import random
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "stubs"))
sys.path.insert(1, os.path.dirname(HERE))

import rospy                                      # noqa: E402  (桩)
from mavros_msgs.msg import State, ExtendedState, EstimatorStatus  # noqa: E402
from geometry_msgs.msg import PoseStamped, TwistStamped  # noqa: E402
from nav_msgs.msg import Odometry                 # noqa: E402
from sensor_msgs.msg import BatteryState          # noqa: E402
from std_msgs.msg import String                   # noqa: E402

G = 9.81
scenario = sys.argv[1] if len(sys.argv) > 1 else "normal"
dropouts = None
drift = scenario == "patrol_dot20_laser_drift"
if drift:
    from laser_dropout import DriftDropout
    dropouts = DriftDropout()
if scenario in ("patrol_dot20_laser_resume", "patrol_dot20_laser_timeout"):
    from laser_dropout import Dropouts
    dropouts = Dropouts(timeout=scenario.endswith("_timeout"))
laser_primary = dropouts is not None or scenario in ("patrol_dot20_laser_dock", "patrol_dot20_laser_dash")
dot20_dash = scenario in ("patrol_dot20_dash", "patrol_dot20_side_dash", "patrol_dot20_laser_dash")
dot20_height = scenario == "patrol_dot20_dock_height"
dot20_follow = scenario in ("patrol_dot20_follow", "patrol_dot20_follow_loss")
dot20 = laser_primary or dot20_dash or dot20_height or dot20_follow or scenario in ("patrol_dot20_dock", "patrol_dot20_loss")
if dot20:
    import dot20 as fixture
patrol = dot20 or scenario in ("patrol", "patrol_fast", "patrol_nav_loss", "patrol_land", "patrol_handoff_dock", "patrol_pause_resume")
height_local = scenario in ("dock_height_local", "dock_height_local_estimate_loss")
# 每个字符串为一批伪终端输入。首批在指定阶段发送，次批在下降中发送。
LAND_KEYS = {
    "dock_height_j": ("j",), "shadow_height_j": ("j",),
    "dock_height_jj": ("JJJ", "jjj"), "dock_height_jl": ("j", "LLL"),
    "dock_height_l": ("LLLLL",), "dock_height_mixed": ("jLlJ",),
    "shadow_height_l": ("l",), "dock_height_ll": ("l", "llll"),
    "dock_local_j": ("j",), "dock_local_l": ("l",), "dock_local_jl": ("j", "lll"),
    "takeoff_l": ("lll",), "dash_l": ("ll",),
}
manual_land = scenario in LAND_KEYS
height_active = laser_primary or dot20_height or height_local or scenario in (
    "dock_height", "dock_height_blind", "dock_height_land_refused") or (
    manual_land and "_height_" in scenario)
if dot20 or height_active or manual_land:
    # 仅此独立模拟进程用单调时基，避免主机对时回跳破坏采集时间和 ROS 桩。
    epoch = time.time() - time.monotonic()
    time.time = lambda: epoch + time.monotonic()
height_blind = scenario == "dock_height_blind"
height_local_estimate_loss = scenario == "dock_height_local_estimate_loss"
extra = sys.argv[2:]
random.seed(3)


def unit(a):
    n = math.sqrt(sum(x * x for x in a))
    return [x / n for x in a]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


# ---------------- 场景 ----------------
RD = patrol or scenario in ("dock_reddot", "dash_reddot", "dock_reddot_side")      # 红点 (跟踪类目标, 飞行走 MODES_TRACKED)
C = [9.0, 0.4, 1.35] if RD else [5.0, 0.4, 1.35]    # 环心 (红点场景: 9 m 外发现 → 抵近)
N = unit([-1.0, -0.15, 0.0])               # 法向 (指向进近侧)
# 红点卡片再转这么多度: dock_reddot_side 固定 35° (水平范围 6.5 m, 法线上的停靠点放不下); 手动测试用 SIM_DOT_YAW
_yaw = os.environ.get("SIM_DOT_YAW") or ("35" if scenario == "dock_reddot_side" else None)
if RD and _yaw:
    _a = math.radians(float(_yaw))
    N = unit([N[0] * math.cos(_a) - N[1] * math.sin(_a), N[0] * math.sin(_a) + N[1] * math.cos(_a), 0.0])
if scenario == "oblique":
    N = unit([-1.0, -0.6, 0.0])            # 斜 31°: 进入方向会被限到 20°
if dot20:
    C = fixture.CENTER.tolist()
    face_yaw = {"patrol_dot20_dash": 70, "patrol_dot20_laser_dash": 70, "patrol_dot20_side_dash": 115}.get(scenario, 25)
    N = (-fixture.direction(face_yaw)).tolist()
d_ = [-N[0], -N[1], -N[2]]                 # 靶面轴: right = normalize(d × z), up = right × d
RIGHT = unit([d_[1], -d_[0], 0.0])
UP = [RIGHT[1] * d_[2] - RIGHT[2] * d_[1], RIGHT[2] * d_[0] - RIGHT[0] * d_[2],
      RIGHT[0] * d_[1] - RIGHT[1] * d_[0]]
AIM = C if dot20 else [C[i] + 0.08 * RIGHT[i] - 0.05 * UP[i] for i in range(3)]
D_BACK, L_F, L_R = 4.0, 0.30, 0.30
V_TEAR = 0.6 if scenario != "stuck" else 99.0
SCAN_Z = [1e9, -1e9]                       # dock_vscan: 看到目标以来飞机高度的 [最低, 最高]
SCAN_H = [1e9, -1e9]                       # 红点: 看到目标以来飞机横向 (沿靶面 RIGHT) 的 [最低, 最高]
# 红点: 桥的选点状态 (模拟)。开局 = 上一次运行留下的、已经挂不上的选点 (flight_0051): 不清掉的话桥什么都不发布
SEL = {"seq": 5, "mode": "track", "state": "lost", "trk_id": 7}
if RD:
    rospy.CONNECT_DELAY["/gate/select"] = 0.5     # 真 ROS: 发布器刚建好时订阅还没连上, 消息会丢 (flight_0052 / 0053)
DISTRACT = [C[0] + 0.3, C[1] - 1.2, C[2] + 0.2]                        # dash_reddot 的干扰 (分数低)

sites = tempfile.mkdtemp()
with open(os.path.join(sites, "sim.conf"), "w") as f:
    radius = 16 if dot20 else {"dash_reddot": 14, "dock_reddot_side": 6.5}.get(scenario, 10)
    f.write("task=穿环\nscene=室内\ntakeoff_h=1.5\nz_low=0.8\nz_high=2.2\nxy_radius=%g\n"
            % radius +
            "dash_v=2.5\nd_back=%.2f\nd_rear=2.0\nd_side=2.0\nl_f=%.2f\nl_r=%.2f\nw_half=0.25\n"
            % (D_BACK, L_F, L_R))
    if dot20_dash:
        f.write("mode=冲刺\n")
    elif dot20_follow:
        f.write("mode=停靠\ndock_hold=12\ndock_follow=跟随红点\n")
    elif scenario.startswith("dock") or patrol:
        f.write("mode=停靠\ndock_hold=6\n")          # 停靠: 字符串旋钮只能写在档案里
    if dropouts:
        f.write("agl_takeoff=激光辅助\nagl_landing=激光辅助\nagl_manual=激光定高\n"
                "agl_patrol=激光定高\nagl_dock=激光定高\nagl_surface=短草地\n"
                "agl_mode=启用\nagl_min_enable=启用\nagl_max_enable=启用\n")
    elif laser_primary:
        f.write("agl_primary=全局\nagl_surface=短草地\n")
    elif height_active:
        f.write("agl_mode=启用\nagl_min_enable=启用\nagl_max_enable=启用\nagl_takeoff=激光辅助\n")
        if not height_local:
            f.write("agl_landing=激光辅助\n")
    if scenario in ("dock_vscan", "dock_reddot"):
        f.write("vscan=0.3\n")                      # 停靠后上下扫描 (2026-11-05)
    if patrol:
        if dot20:
            plan = dict(version=1, heading_reference="takeoff_heading", speed_mps=0.5,
                        turn_rate_deg_s=25, scan_step_deg=45, dwell_s=1.5,
                        waypoints=[dict(id="P1", x_m=1.2, y_m=0., z_m=1.5)])
            if laser_primary and not dot20_dash:
                plan["waypoints"][0]["z_m"] = 1.70
        elif scenario == "patrol_fast":
            plan = dict(version=1, heading_reference="takeoff_heading", speed_mps=2.0,
                        turn_rate_deg_s=45, scan_step_deg=90, dwell_s=0.5,
                        waypoints=[dict(id="P1", x_m=3.5, y_m=0.5, z_m=1.8),
                                   dict(id="P2", x_m=5.5, y_m=-0.5, z_m=2.0)])
        else:
            plan = dict(version=1, heading_reference="takeoff_heading", speed_mps=0.5, scan_step_deg=90,
                        waypoints=[dict(id="P1", x_m=1.2, y_m=0.4, z_m=1.5, scan_step_deg=45),
                                   dict(id="P2", x_m=1.9, y_m=-0.3, z_m=1.7)])
        f.write("patrol_enabled=true\npatrol_plan=" + json.dumps(plan) + "\n")
    if RD:
        f.write("target=红点\n")                    # 飞行侧用红点判定 (reddot/judge.py) → MODES_TRACKED
os.environ["HOME"] = tempfile.mkdtemp()
sets = ["--patrol-live"] if patrol else ["--set", "GATE_CONFIRM_DASH=False"]
if scenario in ("shadow", "shadow_height_j", "shadow_height_l"):
    sets += ["--set", "GATE_SHADOW=True"]
if scenario == "virtual":
    sets += ["--set", "GATE_VIRTUAL_OFFSET=2.6"]
if scenario == "noring":
    sets += ["--set", "GATE_ACQ_TIMEOUT=12"]
sys.argv = ["stage14_mission.py", "--sites-dir", sites, "--site", "sim"] + sets + extra


# ---------------- 飞机 ----------------
class Vehicle(object):
    KP, KV, TAU_A = 1.0, 3.0, 0.08
    TILT_MAX = math.radians(25.0)

    def __init__(self):
        self.p = [0.0, 0.0, 0.0]
        self.v = [0.0, 0.0, 0.0]
        self.a = [0.0, 0.0, 0.0]
        self.yaw = 0.0
        self.armed = False
        self.mode = "POSCTL"
        self.sp = None
        self.sp_t = 0.0
        self.lock = threading.Lock()
        self.hist = []                  # (t, p, yaw) 给识别用
        self.paper = "intact"           # intact / torn / stuck
        self.cross = None               # 穿纸时的 (速度, h, v)
        self.max_past = -9.0            # 机头过纸面最远多少
        self.max_tilt = 0.0
        self.disarm_air = False
        self.land_requests = 0
        self.bias = self.bias_rate = self.tilt_x = self.tilt_y = 0.
        self.log = []

    def on_sp(self, m):
        with self.lock:
            self.sp, self.sp_t = m, time.time()

    def step(self, dt):
        if drift:
            self.bias, self.bias_rate, self.tilt_x, self.tilt_y = dropouts.disturbance()
        with self.lock:
            sp, fresh = self.sp, time.time() - self.sp_t < 0.5
        a_cmd = [0.0, 0.0, 0.0]
        if self.armed and self.mode == "OFFBOARD" and fresh and sp is not None:
            tm = sp.type_mask
            pos = [sp.position.x, sp.position.y, sp.position.z]
            vff = [0.0 if tm & 8 else sp.velocity.x, 0.0 if tm & 16 else sp.velocity.y,
                   0.0 if tm & 32 else sp.velocity.z]
            aff = [0.0, 0.0, 0.0] if tm & 448 else [sp.acceleration_or_force.x,
                                                    sp.acceleration_or_force.y,
                                                    sp.acceleration_or_force.z]
            vc = [vff[i] + (0.0 if tm & (1 << i) else self.KP * (pos[i] - self.p[i]))
                  for i in range(3)]
            if drift:
                vc[2] -= self.bias_rate + (0. if tm & 4 else self.KP * self.bias)
            a_cmd = [aff[i] + self.KV * (vc[i] - self.v[i]) for i in range(3)]
            if not tm & 1024:
                e = math.atan2(math.sin(sp.yaw - self.yaw), math.cos(sp.yaw - self.yaw))
                self.yaw += max(-2.0 * dt, min(2.0 * dt, e))
        elif self.armed and self.mode == "AUTO.LAND":
            a_cmd = [self.KV * (0 - self.v[0]), self.KV * (0 - self.v[1]),
                     self.KV * (-0.7 - self.v[2])]
        ah = math.hypot(a_cmd[0], a_cmd[1])
        amax = G * math.tan(self.TILT_MAX)
        if ah > amax:
            a_cmd[0] *= amax / ah
            a_cmd[1] *= amax / ah
        for i in range(3):
            self.a[i] += (a_cmd[i] - self.a[i]) * dt / self.TAU_A
        if not self.armed:
            self.a = [0.0, 0.0, 0.0]
            self.v = [0.0, 0.0, 0.0]
        # ---- 纸
        along = dot([self.p[i] - C[i] for i in range(3)], N)
        if dot20:
            scene.check_clearance(self.p, along)
        nose = along - L_F                   # 机头相对纸面 (正 = 还没到)
        vn = -dot(self.v, N)
        if self.paper == "intact" and nose <= 0.0 and vn > 0:
            q = [self.p[i] - C[i] for i in range(3)]
            h, vv = dot(q, RIGHT), dot(q, UP)
            self.cross = (vn, h - dot([AIM[i] - C[i] for i in range(3)], RIGHT),
                          vv - dot([AIM[i] - C[i] for i in range(3)], UP))
            if vn >= V_TEAR:
                self.paper = "torn"
                for i in range(3):
                    self.v[i] += 0.15 * N[i]   # 撕纸掉一点速度
            else:
                self.paper = "stuck"
        if self.paper == "stuck" and nose <= 0.0:
            # 纸顶住: 沿 −N 的速度/加速度清零
            vn = -dot(self.v, N)
            if vn > 0:
                for i in range(3):
                    self.v[i] += vn * N[i]
            an = -dot(self.a, N)
            if an > 0:
                for i in range(3):
                    self.a[i] += an * N[i]
        for i in range(3):
            self.v[i] += self.a[i] * dt
            self.p[i] += self.v[i] * dt
        if self.p[2] <= 0.0:
            self.p[2] = 0.0
            self.v[2] = max(self.v[2], 0.0)
            if self.armed and self.mode == "AUTO.LAND":
                self.armed = False
        self.max_past = max(self.max_past, -nose)
        tilt = math.atan(math.hypot(self.a[0], self.a[1]) / G)
        if self.armed and self.p[2] > 0.1:
            self.max_tilt = max(self.max_tilt, math.degrees(tilt))

    def quat(self):
        ah = [self.a[0] + G * self.tilt_x, self.a[1] + G * self.tilt_y, 0.0]
        n = math.hypot(ah[0], ah[1])
        th = math.atan(n / G)
        k = [-ah[1] / n, ah[0] / n, 0.0] if n > 1e-6 else [1.0, 0.0, 0.0]   # z × a_h
        s, c = math.sin(th / 2), math.cos(th / 2)
        qt = (k[0] * s, k[1] * s, 0.0, c)
        qy = (0.0, 0.0, math.sin(self.yaw / 2), math.cos(self.yaw / 2))
        x1, y1, z1, w1 = qt
        x2, y2, z2, w2 = qy
        return (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2)


veh = Vehicle()
if patrol:
    veh.yaw = math.radians(25.0)  # 检查非零起飞机头朝向下的路线旋转
rospy.Subscriber("/mavros/setpoint_raw/local", None, veh.on_sp)


def set_mode(custom_mode=""):
    class R: mode_sent = True
    if custom_mode == "AUTO.LAND":
        veh.land_requests += 1
    if ((custom_mode == "OFFBOARD" and time.time() - veh.sp_t > 0.5)
            or (custom_mode == "AUTO.LAND" and scenario == "dock_height_land_refused")):
        R.mode_sent = False
    else:
        veh.mode = custom_mode
    return R


def arming(value):
    class R: success = True; result = 0
    if veh.mode != "OFFBOARD":
        R.success = False
        return R
    veh.armed = bool(value)
    return R


def command(**kw):
    class R: success = True
    if kw.get("command") == 400 and kw.get("param2") == 21196.0:
        if veh.p[2] > 0.15:
            veh.disarm_air = True
        veh.armed = False
    return R


PARAMS = {"COM_OBL_ACT": ("i", 2), "MPC_TILTMAX_AIR": ("r", 25.0), "MPC_XY_VEL_MAX": ("r", 5.0)}
if height_active:
    PARAMS.update(COM_OBL_ACT=("i", 0), COM_OBL_RC_ACT=("i", 4), COM_OF_LOSS_T=("r", 1.0),
                  EKF2_HGT_MODE=("i", 0 if drift else 3), EKF2_RNG_AID=("i", 0), MPC_ALT_MODE=("i", 0))


def param_get(param_id=""):
    class V: integer = 0; real = 0.0
    class R: success = True; value = V()
    if param_id not in PARAMS:
        R.success = False
        return R
    t, v = PARAMS[param_id]
    if t == "i":
        R.value.integer = v
    else:
        R.value.real = v
    return R


rospy._services.update({"/mavros/set_mode": set_mode, "/mavros/cmd/arming": arming,
                        "/mavros/cmd/command": command, "/mavros/param/get": param_get})

telem = []
if manual_land:
    terminal, slave = os.openpty()
    sys.stdin = os.fdopen(slave)
    sent_keys = []


def on_telemetry(m):
    data = json.loads(m.data)
    telem.append(data)
    if dropouts:
        dropouts.operator(data, scene, veh)
    elif dot20:
        scene.operator(data, veh)
    if manual_land:
        seg = (data.get("gate") or {}).get("seg")
        decision = ((data.get("height_protection") or {}).get("latest") or {}).get("decision") or {}
        key = None
        batch = LAND_KEYS[scenario]
        if scenario == "takeoff_l":
            if not sent_keys and data["phase"] == "takeoff" and veh.p[2] > .5:
                key = batch[0]
        elif data["phase"] == "gate" and seg == "manual":
            if not sent_keys:
                key = "t"
            elif sent_keys == ["t"] and any((t.get("gate") or {}).get("seg") == "hold" for t in telem):
                key = batch[0]
        elif scenario == "dash_l" and seg == "dash" and sent_keys == ["t"]:
            key = batch[0]
        elif scenario == "dock_height_ll" and sent_keys == ["t", "l"] and data["phase"] == "auto_land":
            key = batch[1]
        elif (len(batch) == 2 and sent_keys == ["t", batch[0]] and data["phase"] == "descend"
              and (not height_active or decision.get("state") == "laser_landing")):
            key = batch[1]
        if key:
            os.write(terminal, key.encode())
            sent_keys.append(key)


rospy.Subscriber("/flight_ctrl/telemetry", None, on_telemetry)
config = []
rospy.Subscriber("/flight_ctrl/config", None, lambda m: config.append(json.loads(m.data)))


def _on_select(m):
    """红点: 飞行脚本的选点 → 模拟桥的回显 (轨迹 1 = 目标, 2 = 干扰)。"""
    c = json.loads(m.data)
    if c.get("mode") == "none":
        SEL.update(seq=c["seq"], mode="none", state="none", trk_id=None)
    else:
        SEL.update(seq=c["seq"], mode="track", state="bound" if c.get("trk_id") in (1, 2, 3) else "lost",
                   trk_id=c.get("trk_id"))


if dot20:
    scene = fixture.Scene(N, loss=scenario == "patrol_dot20_loss", follow=dot20_follow,
                          follow_loss=scenario == "patrol_dot20_follow_loss")
    vision_thread = threading.Thread(target=scene.process, daemon=True)
    vision_thread.start()
else:
    rospy.Subscriber("/gate/select", None, _on_select)


def reddot_status(st, p, dist, rel):
    """红点的 /gate/status (模拟桥里 Locator 的后验): σ 随距离变小, 深度有偏差 (远处偏短, 越近越小)。"""
    u = unit(rel)
    sd_al = 0.004 * dist * dist + 0.015 * dist           # 9 m 0.46 m, 3 m 0.08 m
    sd_lat = 0.004 * dist + 0.01
    e_al = -0.6 * sd_al + random.gauss(0, sd_al / 4)      # 远处偏近 (立体比例 / 视差), 后验 σ 内
    def est(P):
        return [P[i] + e_al * u[i] + random.gauss(0, sd_lat / 3) for i in range(3)]
    cov = [[sd_lat ** 2 * ((1.0 if i == j else 0.0) - u[i] * u[j]) + sd_al ** 2 * u[i] * u[j] for j in range(3)]
           for i in range(3)]
    aim = est(AIM)
    cands = [{"id": 1, "aim": aim, "score": 0.93, "hits": 50, "n_st": 50, "age": 0.0, "D": 0.15, "D_trk": 0.15, "uv": [480, 270]},
             # 假候选 (flight_0051–0053 那种): 分数不低, 但没双目、命中少、在 3 m 高 —— 不该算竞争者
             {"id": 3, "aim": [C[0] + 2.0, C[1] + 1.0, 3.0], "score": 0.84, "hits": 9, "n_st": 0, "D": 0.15,
              "D_trk": None, "uv": [700, 60]}]
    if scenario == "dash_reddot":
        cands.append({"id": 2, "aim": est(DISTRACT), "score": 0.45, "hits": 40, "n_st": 40, "D": 0.12, "D_trk": 0.12,
                      "uv": [300, 260]})
    st.update(kind="reddot", src="dot_fused", n_hit=50, n_cand=len(cands), age_ms=30.0, D_est=0.15,
              cands=cands, sel=dict(SEL), st_scale=1.02, n_bins=5, n_dir=3)
    pick = 1 if SEL["state"] == "none" else (SEL["trk_id"] if SEL["state"] == "bound" else None)
    if pick is not None and not any(c["id"] == pick for c in cands):
        pick = None
    if pick is None:
        st.update(stage="lost", published=False)
        st.pop("target", None)
        return
    c = next(c for c in cands if c["id"] == pick)
    st.update(target=c["aim"], aim=c["aim"], trk_id=pick, score=c["score"], cov=[x for row in cov for x in row],
              sd_cm=[100 * math.sqrt(cov[i][i]) for i in range(3)], dist=round(dist, 3), published=True)
    # 法向: 飞机在 4 m 内横向或竖直换过 ≥ 0.4 m 视角才有 (感知侧 normal_consensus)
    h = dot([p[i] - C[i] for i in range(3)], RIGHT)
    if dist < 4.0:                                       # 远处红点像素小, 出不了法向: 4 m 内的横移才算换视角
        SCAN_H[0], SCAN_H[1] = min(SCAN_H[0], h), max(SCAN_H[1], h)
    if dist < 4.0 and (p[2] >= 1.45 or SCAN_Z[0] < 1e8):
        SCAN_Z[0], SCAN_Z[1] = min(SCAN_Z[0], p[2]), max(SCAN_Z[1], p[2])
    if SCAN_H[1] - SCAN_H[0] >= 0.4 or SCAN_Z[1] - SCAN_Z[0] >= 0.4:
        st.update(n=unit([N[i] + random.gauss(0, 0.01) for i in range(3)]), n_sd_deg=2.2, n_state="ok")
    else:
        st.pop("n", None)
        st.update(n_state="few", n_why="视角桶 1 < 3 (sim)")


def sim_loop():
    dt = 0.005
    nxt = time.time()
    k = 0
    det_q = []
    vins_lost = False
    while not rospy.is_shutdown():
        veh.step(dt)
        now = time.time()
        k += 1
        q = veh.quat()
        if drift:
            dropouts.sense(k, now, q, ground_clearance + veh.p[2])
            veh.max_tilt = max(veh.max_tilt, dropouts.peak_tilt)
        veh.hist.append((now, list(veh.p), veh.yaw))
        if len(veh.hist) > 2000:
            del veh.hist[:1000]
        if k % 7 == 0:                                   # ~30Hz pose / vel
            m = PoseStamped()
            m.header.stamp = rospy.Time(now)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (
                veh.p[0] + random.gauss(0, 0.001), veh.p[1] + random.gauss(0, 0.001),
                veh.p[2] + veh.bias + random.gauss(0, 0.001))
            (m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z,
             m.pose.orientation.w) = q
            rospy._pub("/mavros/local_position/pose", m)
            t = TwistStamped()
            if height_active or patrol:
                t.header.stamp = m.header.stamp
            t.twist.linear.x, t.twist.linear.y, t.twist.linear.z = veh.v
            t.twist.linear.z += veh.bias_rate
            rospy._pub("/mavros/local_position/velocity_local", t)
        vins_lost = scenario == "patrol_nav_loss" and (veh.p[0] > 0.35 or vins_lost)
        if k % 20 == 0 and not vins_lost:                  # 10Hz vins
            o = Odometry()
            o.header.stamp = rospy.Time(now)
            o.header.frame_id = "world"
            o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = veh.p
            rospy._pub("/vins_estimator/odometry", o)
        if k % 40 == 0:
            s = State()
            s.armed, s.mode = veh.armed, veh.mode
            rospy._pub("/mavros/state", s)
            e = ExtendedState()
            e.landed_state = 1 if veh.p[2] < 0.05 else 2
            rospy._pub("/mavros/extended_state", e)
            if height_active or patrol:
                est = EstimatorStatus()
                est.attitude_status_flag = est.velocity_horiz_status_flag = est.velocity_vert_status_flag = True
                est.pos_vert_abs_status_flag = est.pos_horiz_rel_status_flag = True
                est.pos_horiz_abs_status_flag = est.const_pos_mode_status_flag = False
                if height_local_estimate_loss and F.height is not None:
                    frame = F.height.latest
                    if frame is not None and frame["phase"] == "descend":
                        est.pos_vert_abs_status_flag = False
                rospy._pub("/mavros/estimator_status", est)
        if scenario == "lowbatt" and math.hypot(veh.v[0], veh.v[1]) > 2.0:
            b = BatteryState()
            b.voltage = 13.0                              # 冲刺中掉电压 → LAND 请求
            rospy._pub("/mavros/battery", b)
        elif k % 200 == 0:
            rospy._pub("/mavros/battery", BatteryState())
            rospy._pub("/vision_bridge/cam", String(json.dumps({"cfg": {"mode": "gate_gcs"}})))
        if k % 13 == 0 and dot20:
            scene.capture(now, veh.p, q)
        elif k % 13 == 0 and scenario != "noring":         # ~15Hz 识别, 延迟 0.25s
            p, yaw = list(veh.p), veh.yaw
            rel = [C[i] - p[i] for i in range(3)]
            dist = math.sqrt(dot(rel, rel))
            brg = math.atan2(rel[1], rel[0])
            vis = (dot([-r for r in rel], N) > 0.3 and 0.8 < dist < (12.0 if RD else 9.0)
                   and abs(math.atan2(math.sin(brg - yaw), math.cos(brg - yaw))) < math.radians(40))
            st = {"t": now, "stage": "mid" if vis else "search", "pose": "ok", "sim": False}
            if vis:
                sd = 0.8 + 0.25 * dist
                nn = unit([N[i] + random.gauss(0, 0.01) for i in range(3)])
                st.update(target=[C[i] + random.gauss(0, sd / 200) for i in range(3)],
                          dist=round(dist, 3), sd_cm=[sd, sd, sd], published=True,
                          aim=[AIM[i] + random.gauss(0, sd / 200) for i in range(3)],
                          n_sd_deg=1.0)
                if RD:
                    reddot_status(st, p, dist, rel)
                elif scenario == "dock_vscan":
                    # 红点: 单个视角法向分不开 → 飞机高度扫过 0.4 m 以上才给 n (感知侧见 reddot/locate.normal_consensus)
                    zr = SCAN_Z                       # 起飞到位 (≥ 1.45 m) 之后才算: 爬升本身不算换视角
                    if p[2] >= 1.45 or zr[0] < 1e8:
                        zr[0], zr[1] = min(zr[0], p[2]), max(zr[1], p[2])
                    if zr[1] - zr[0] >= 0.4:
                        st["n"] = nn
                    else:
                        st["n_why"] = "视角跨度不够 (sim)"
                elif scenario not in ("nonormal", "dock_nonormal"):
                    st["n"] = nn
            det_q.append((now + 0.25 + random.uniform(-0.03, 0.08), st))
        while det_q and det_q[0][0] <= now:
            rospy._pub("/gate/status", String(json.dumps(det_q.pop(0)[1])))
        if k % 40 == 0:
            veh.log.append((now, list(veh.p), list(veh.v), veh.mode, veh.armed, veh.paper))
        nxt += dt
        d = nxt - time.time()
        if d > 0:
            time.sleep(d)
        else:
            nxt = time.time()


rospy.PRINT[0] = os.environ.get("SIM_QUIET") != "1"
import stage14_mission as S                       # noqa: E402  (档案 setup 在 import 时)
from vb09.flight.ctx import F  # noqa: E402
if height_active:
    from vb09.flight import runner
    from vb09.flight.ground_clearance_input import BootstrapInput, GroundClearanceInput
    from vb09.flight.height_config import TakeoffBootstrap
    from vb09.perception.ground_clearance import GroundClearanceObservation

    ground_clearance = .18
    sensor_offset = .13 if height_blind else .04
    ground_slant = ground_clearance - sensor_offset

    def simulated_clearance():
        if drift:
            return dropouts.sensor.snapshot(rospy.Time.now().to_sec())
        if dropouts and time.monotonic() < dropouts.until:
            return GroundClearanceObservation(reason="stale_range")
        clearance = ground_clearance + veh.p[2]
        if dropouts and time.monotonic() < dropouts.false_until:
            clearance += .35
        if laser_primary and F.sub_mode_ref[0] in ("commit", "dash", "brake"):
            clearance = .30  # 纸张/下沿进入下视光路，不能改写轨迹。
        slant = clearance - sensor_offset
        if height_blind and slant < .10:
            # 注入会通过协议门限的盲区假值。
            slant, clearance = .25, .25 + sensor_offset
        return GroundClearanceObservation(rospy.Time.now().to_sec(), slant, clearance,
                                          valid=True, reason="ok", beam_down_cos=1.0)

    def simulated_reference():
        clearance = ground_clearance + veh.p[2]
        return GroundClearanceObservation(rospy.Time.now().to_sec(), clearance, clearance,
                                          valid=True, reason="ok", beam_down_cos=1.0)

    bootstrap = None
    if height_blind:
        bootstrap = BootstrapInput(TakeoffBootstrap(.20, 2.5, .48, .025),
                                   simulated_reference, lambda: True)
    source = GroundClearanceInput(simulated_clearance, (.23 if height_blind else .14, 4.0),
                                  (ground_slant - .01, ground_slant + .01), bootstrap=bootstrap)
    runner.start_ground_clearance = lambda _: source
threading.Thread(target=sim_loop, daemon=True).start()
if os.environ.get("SIM_WEB_SEL"):                 # 手动测试: 起飞前网页选点 (轨迹号), Detect 应优先用它
    def _web_sel():
        time.sleep(3.0)
        rospy._pub("/flight_ctrl/select", String(json.dumps({"mode": "track", "trk_id": int(os.environ["SIM_WEB_SEL"])})))
    threading.Thread(target=_web_sel, daemon=True).start()
t_start = time.time()
rc = S.main()
if dropouts and dropouts.timeout:
    # 故障退出只等到飞控确认接管。继续运行模拟机，另外检查自动降落到触地上锁。
    until = time.monotonic() + 6.
    while veh.armed and veh.mode == "AUTO.LAND" and time.monotonic() < until:
        time.sleep(.02)
rospy.signal_shutdown("done")
if manual_land:
    os.close(terminal)
    sys.stdin.close()
if dot20:
    scene.queue.put(None)
    vision_thread.join(timeout=2.)
    assert not vision_thread.is_alive()
    os.close(scene.tty)
    sys.stdin.close()
time.sleep(0.1)

# ---------------- 结果 ----------------
print("\n" + "=" * 70)
print("场景 %s  rc=%s  用时 %.0fs  墙在纸面后 %.2fm" % (scenario, rc, time.time() - t_start, D_BACK))
print("纸: %s  穿纸时 %s" % (veh.paper, ("v=%.2fm/s 离瞄点 h=%+.3f v=%+.3f m" % veh.cross)
                          if veh.cross else "-"))
print("机头最远过纸面 %.2fm (墙 %.2fm → 余 %.2fm)   最大倾角 %.1f°   空中停桨 %s   最后 armed=%s mode=%s"
      % (veh.max_past, D_BACK, D_BACK - veh.max_past, veh.max_tilt, veh.disarm_air,
         veh.armed, veh.mode))
segs = []
for t in telem:
    g = t.get("gate") or {}
    s = g.get("seg")
    if s and (not segs or segs[-1] != s):
        segs.append(s)
print("遥测 task=%s schema=%s  段序列 %s  帧数 %d" % (telem[-1].get("task"), telem[-1].get("schema"),
                                                 " → ".join(segs), len(telem)))
need = ["seg", "gate_used", "along", "off", "pred_cross", "pred_sd_cm", "ttc", "v_along_meas",
        "v_along_cmd", "gate_age", "commit", "plan", "brake", "t"]
lastg = None
for t in telem:
    if (t.get("gate") or {}).get("plan"):
        lastg = t["gate"]
if lastg:
    print("gate 段缺字段: %s" % [k for k in need if k not in lastg])
    print("plan.pts=%s" % [[round(x, 2) for x in p] for p in lastg["plan"]["pts"]])
dk = None
for t in telem:
    if (t.get("gate") or {}).get("dock"):
        dk = t["gate"]["dock"]
if dk and dk.get("vscan"):
    vs = dk["vscan"]
    print("上下扫描: 高度 %s 视角跨度 %s° 法向 %s 和停靠方向差 %s° 原因 %s"
          % (vs.get("z"), vs.get("span_deg"), "有" if vs.get("n") else "无", vs.get("dev_deg"), vs.get("why")))
if dk and dk.get("follow"):
    print("跟随: 最后位置指令 %s  设定间距 %.2fm  已结束 %s" % (dk["S"], dk["d"], dk["done"]))
elif dk:
    print("停靠: S=%s 距离 %.2fm 方向按%s  误差 中位 %s / 最大 %s cm  aim 抖动 %s  done=%s ok=%s  遥测 mode=%s"
          % (dk.get("S"), dk.get("d"), dk.get("dir_src"), dk.get("err_cm"), dk.get("err_max_cm"),
             dk.get("aim_sd_cm"), dk.get("done"), dk.get("ok"), telem[-1].get("mode")))
tk = None
for t in telem:
    if (t.get("gate") or {}).get("track"):
        tk = t["gate"]["track"]
if tk:
    print("跟踪类目标: 最后一步 %s  选点 %s  换视角 %s 轮  σ %s  重锁 %s  原因 %s"
          % (tk.get("step"), (tk.get("sel") or {}).get("trk_id"), tk.get("rounds"), tk.get("sig"), tk.get("relock"),
             tk.get("why")))
cfg = config[-1] if config else {}
print("config task=%s  derived.gate=%s" % (cfg.get("task"), bool((cfg.get("derived") or {}).get("gate"))))
# 冲刺段的 20Hz
ts = [t["t"] for t in telem if (t.get("gate") or {}).get("seg") in ("dash", "brake")]
if len(ts) > 2:
    print("冲刺/制动段遥测 %.1f Hz" % ((len(ts) - 1) / (ts[-1] - ts[0])))
logs = os.path.join(os.environ["HOME"], "uav_logs")
d = sorted(os.listdir(logs))[-1]
with open(os.path.join(logs, d, "gate.csv")) as f:
    rows = f.read().splitlines()
print("gate.csv %d 行, 列 %d" % (len(rows) - 1, len(rows[0].split(","))))
print("日志目录", os.path.join(logs, d))
with open(os.path.join(logs, d, "sim_config_msg.json"), "w") as f:      # 等价验证用 (tools/baseline)
    json.dump(config[-1] if config else None, f, ensure_ascii=False, indent=1, sort_keys=True)

if manual_land:
    prefix = [] if scenario == "takeoff_l" else ["t"]
    batches = LAND_KEYS[scenario]
    print("手动降落按键", sent_keys, "LAND 原因", F.land_reason[0], "交接", F.landing_handoff[0])
    assert sent_keys == prefix + list(batches)
    assert rc == 0 and veh.land_requests == 1 and not veh.armed and not veh.disarm_air
    assert F.landing_handoff[0] == "confirmed"
    assert any(t.get("landing_handoff") == "confirmed" for t in telem)
    direct = "l" in batches[-1].lower()
    assert F.direct_land.is_set() == direct
    assert any(t["phase"] == "descend" for t in telem) == ("l" not in batches[0].lower())
    if direct:
        stage = ("takeoff" if scenario == "takeoff_l" else "gate" if "l" in batches[0].lower()
                 else "laser_descend" if height_active else "descend")
        assert F.land_reason[0] == stage + " L 键"
    else:
        assert F.land_reason[0] is None
    if scenario == "dash_l":
        assert any(t["phase"] == "gate" and (t.get("gate") or {}).get("seg") == "brake"
                   and t["gate"].get("land_deferred") for t in telem)
        assert segs.index("dash") < segs.index("brake")
    if scenario == "dock_local_j":
        assert any(t["phase"] == "descend" and t["setpoint"]["mode"] == "ZHOLD"
                   and t["setpoint"]["pz"] < .6 for t in telem)

if height_active:
    with open(os.path.join(logs, d, "height_control.jsonl"), encoding="utf-8") as f:
        height_frames = [r for r in map(json.loads, f) if "decision" in r]
    states = {r["decision"]["state"] for r in height_frames}
    print("高度状态 %s · AUTO.LAND 请求次数 %d · 交接 %s" %
          (", ".join(sorted(states)), veh.land_requests, F.landing_handoff[0]))
    assert {"laser_takeoff", "takeoff_reached"} <= states
    if dropouts:
        dropouts.verify(height_frames)
        if dropouts.timeout:
            assert rc != 0 and veh.land_requests == 1 and veh.mode == "AUTO.LAND"
            assert F.landing_handoff[0] == "confirmed" and not veh.disarm_air
            assert not veh.armed and veh.p[2] < .05, "模拟飞控接管后未触地上锁"
            assert "patrol_review" not in segs and "hold" not in segs and not scene.bound
            print("持续断流按期结束巡逻，仅交接 PX4 一次")
            sys.exit(0)
    if laser_primary:
        flying = [r for r in height_frames if r["effective"]["mode"] == "LASER_VZ"]
        stages = {r["laser_hold"]["stage"] for r in flying}
        assert {"manual", "patrol"} <= stages and ("dock" in stages) == (not dot20_dash), stages
        assert all(r["effective"]["pz"] is None and r["effective"]["vx"] == r["requested"]["vx"]
                   and r["effective"]["vy"] == r["requested"]["vy"] for r in flying)
        assert not any(r["segment"] in ("wait", "align", "commit", "dash", "brake") for r in flying)
        assert not any(r["laser_hold"]["fault"] for r in height_frames)
        if not dot20_dash:
            review = [r["laser_hold"] for r in flying if r["segment"] == "patrol_review"]
            assert review and abs(review[-1]["filtered_m"] - 1.88) < .07, review[-1:]
            assert any(r["effective"]["vz"] > .05 for r in flying if r["segment"] == "patrol_transit")
        print("激光主高度阶段", sorted(stages), "发布帧数", len(flying))
    if manual_land and "l" in batches[0].lower():
        assert "laser_landing" not in states and "land_handoff" not in states
    elif manual_land or dot20_height:
        assert any(r["phase"] == "descend" and r["decision"]["state"] == "laser_landing"
                   and r["effective"]["vz"] < 0 for r in height_frames)
        if scenario == "dock_height_jl":
            assert F.land_reason[0] == "laser_descend L 键" and "land_handoff" not in states
        else:
            assert F.land_reason[0] is None and "land_handoff" in states
    elif height_local:
        assert any(r["decision"]["reason"] == "local_z_descent" and r["effective"].get("pz") is not None
                   for r in height_frames)
    else:
        assert {"laser_landing", "land_handoff"} <= states
    assert ("takeoff_bootstrap" in states) == height_blind
    assert all(r["effective"].get("pz") is None for r in height_frames
               if r["decision"]["state"] in ("takeoff_bootstrap", "laser_takeoff", "laser_landing"))
    assert veh.land_requests == 1 and not veh.disarm_air
    if scenario == "dock_height_land_refused":
        assert rc != 0 and F.landing_handoff[0] == "unconfirmed"
    elif height_local_estimate_loss:
        fault = next(i for i, r in enumerate(height_frames)
                     if r["phase"] == "descend" and r["decision"]["reason"] == "estimate_invalid")
        assert height_frames[fault]["effective"]["mode"] == "WITHHELD"
        assert all(r["effective"].get("pz") is None for r in height_frames[fault:])
        assert rc != 0 and veh.mode == "AUTO.LAND" and F.landing_handoff[0] == "confirmed"
    else:
        assert rc == 0 and not veh.armed and F.landing_handoff[0] == "confirmed"


if patrol:
    progress = [t["patrol"] for t in telem if t.get("patrol")]
    assert any(p["state"] == "waiting" for p in progress), "没有进入终端待命"
    assert any(p["state"] == "patrol_transit" for p in progress), "没有收到终端 T 或没有开始巡航"
    assert veh.land_requests == 1 and not veh.armed and not veh.disarm_air
    if dot20:
        scene.verify(veh, telem, segs, dot20_dash)
        if dropouts:
            handoff = next(p for p in progress if p["state"] == "patrol_handoff")
            summary = handoff["summary"]
            assert (handoff["waypoint_id"], handoff["sector_index"]) == ("P1", 2)
            assert summary["completed_sectors"] == 1 and summary["review_count"] == (2 if drift else 3), summary
            if drift:
                assert 5. < summary["laser_wait_s"] < 10., summary
            else:
                assert 5.5 < summary["laser_wait_s"] < 9., summary
        assert rc == 0, rc
    elif scenario == "patrol_handoff_dock":
        assert any(p["state"] == "patrol_review" for p in progress), "没有进入人工确认阶段"
        assert any(p["state"] == "patrol_handoff" and p.get("track_id") == 1 for p in progress), "没有触发巡逻移交"
        assert tk is not None and tk.get("step") == "locked" and (tk.get("sel") or {}).get("trk_id") == 1, f"红点未锁定: {tk}"
        assert "hold" in segs, f"停靠未进入悬停段: {segs}"
        assert rc == 0, f"巡逻移交停靠退出码异常: {rc}"
        assert not any(p["state"] == "patrol_return" for p in progress)
    elif scenario in ("patrol", "patrol_pause_resume", "patrol_fast"):
        assert not any((t.get("gate") or {}).get("plan") for t in telem), "巡逻进入了其他任务步骤"
        scans = {(p.get("waypoint_id"), p.get("sector_index")) for p in progress if p["state"] == "patrol_scan"}
        if scenario == "patrol_fast":
            expected_scans = {("P1", s) for s in range(1, 5)} | {("P2", s) for s in range(1, 5)}
            p1_xy, p2_xy, n_sectors = complex(3.5, 0.5), complex(5.5, -0.5), 8
        else:
            expected_scans = {("P1", s) for s in range(1, 9)} | {("P2", s) for s in range(1, 5)}
            p1_xy, p2_xy, n_sectors = complex(1.2, 0.4), complex(1.9, -0.3), 12
        assert scans == expected_scans
        at_p1 = next(t for t in telem if (t.get("patrol") or {}).get("state") == "patrol_scan")
        rot = complex(math.cos(math.radians(25)), math.sin(math.radians(25)))
        expected_p1 = p1_xy * rot
        expected_p2 = p2_xy * rot
        sp = at_p1["setpoint"]
        assert abs(complex(sp["px"], sp["py"]) - expected_p1) < 0.02
        assert any((p.get("last_observation") or {}).get("frames", 0) > 0 for p in progress)
        observations = {tuple(p["last_observation"]["track_ids"])
                        for p in progress if p.get("last_observation")}
        assert (1,) in observations and all(3 not in ids for ids in observations)
        assert not any(p["state"] == "patrol_return" for p in progress), "当前版本不应执行返航"
        if scenario == "patrol_pause_resume":
            assert any(p["state"] == "paused" for p in progress), "没有记录手动暂停状态"
        last_p = progress[-1]
        assert last_p["state"] == "complete" and last_p.get("waypoint_id") == "P2"
        assert last_p.get("landing_policy") == "land_in_place"
        assert abs(complex(veh.p[0], veh.p[1]) - expected_p2) < 0.25, f"终点原地降落偏移: {veh.p[:2]}"
        summary = last_p.get("summary") or {}
        assert summary.get("planned_sectors") == n_sectors and summary.get("completed_sectors") == n_sectors
        assert summary.get("valid_obs_sectors", 0) > 0 and summary.get("end_reason") == "completed_land_in_place"
        if scenario == "patrol_fast":
            assert summary.get("transit_s", 999) < 12.0, f"快巡逻航行耗时偏慢: {summary}"
    else:
        assert not any((t.get("gate") or {}).get("plan") for t in telem), "巡逻进入了其他任务步骤"
        assert progress[-1]["state"] == "aborted"
        if scenario == "patrol_nav_loss":
            assert "VINS" in progress[-1]["reason"] or "巡逻定位失效" in progress[-1]["reason"]
        else:
            assert "L 键" in progress[-1]["reason"]
        assert not any(t.get("phase") == "descend" for t in telem)
        assert not any(p["state"] == "patrol_return" for p in progress)
    print("巡逻结果", progress[-1], "降落 XY", [round(x, 2) for x in veh.p[:2]])
