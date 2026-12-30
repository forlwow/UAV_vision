# -*- coding: utf-8 -*-
"""
vb09/flight/runner.py —— 飞行主序列 main(): 订阅 / 发布 / 服务 → 预检 → prime → OFFBOARD → 解锁 → 起飞 → 任务 → 降落 → cleanup
===============================================================================
2026-10-30 从 stage12_gate.py 原样搬来 (第 4.2 步, tools/dev/split_stage12.py 生成);
共享状态改成 F.名字 (vb09/flight/ctx.py 的 FlightContext 单例), 参数是 C.名字。
"""

import os
import signal
import threading
import time
import traceback

import rospy
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import TwistStamped
from mavros_msgs.msg import ActuatorControl
from mavros_msgs.msg import PositionTarget
from mavros_msgs.msg import State
from mavros_msgs.msg import ExtendedState
from mavros_msgs.msg import EstimatorStatus
from mavros_msgs.msg import StatusText
from mavros_msgs.srv import CommandBool
from mavros_msgs.srv import CommandLong
from mavros_msgs.srv import ParamGet
from mavros_msgs.srv import SetMode
try:
    from mavros_msgs.srv import ParamPull
except ImportError:                       # 很老的 mavros_msgs
    ParamPull = None
from sensor_msgs.msg import BatteryState
from std_msgs.msg import String
from vb09.flight import config as C

from vb09.flight.ctx import F
from vb09.flight.ctx import SEV_FATAL, SEV_LAND, check_abort, set_phase, statustext_cb, telem_put
from vb09.flight.ground_clearance_input import start_ground_clearance
from vb09.flight.height_config import HeightConfig
from vb09.flight.height_control import HeightControl, HeightFault
from vb09.flight.localization import check_startup, provider_for
from vb09.flight.log import drain_height_log
from vb09.flight.log import drain_gate_queue, drain_timing_queue, ekf_logger_loop, fsync_all_logs, fsync_loop, gate_logger_loop, init_log_dir, last_fsync, last_zdrop_trigger, main_logger_loop, publish_config, publisher_loop, status_loop, telemetry_loop, timing_logger_loop, visual_logger_loop
from vb09.flight.mission import phase_gate
from vb09.flight.phases import arm_with_confirm, cleanup_decision, confirm_auto_land, disarm_on_ground, emergency_land, force_disarm_with_timeout, phase_auto_land, phase_descend, phase_handover, phase_takeoff, pose_cb, restore_ground_mode, single_instance_guard
from vb09.flight.preflight import preflight, print_config_summary
from vb09.flight.safety import safety_monitor
from vb09.flight.terminal_output import configure_terminal_output
from vb09.profile.patrol import live_route


# =============================================================================
# =================================   Main   ==================================
# =============================================================================
def _verify_arm():
    """每次尝试解锁前重查。等待操作员重试期间源、状态和原点都可能变化。"""
    provider = F.tele.localization
    check_startup(provider.name)
    if not (provider.strict or F.window or live_route(F.site_report) is not None):
        return
    now = rospy.Time.now()
    if provider.strict:
        state, landed = F.tele.fcu_status(preflight=True)
        if F.land_flag.is_set() or state is None or state.armed or state.mode != "OFFBOARD" or landed != 1:
            raise RuntimeError("解锁前飞控状态未确认")
    if F.window and not F.window.fresh(now.to_sec()):
        raise RuntimeError("解锁前窗户链路或视觉源失效")
    est = F.tele.navigation_estimate(now, C.VISION_LOST_LAND_S)
    if est is None:
        issues = F.tele.diagnose_estimate(now, C.VISION_LOST_LAND_S)
        detail = "；".join(issues) if issues else "位姿/速度或 EKF 状态无效"
        raise RuntimeError(f"解锁前定位不可用（{detail}）")
    if est.reset_count != F.site_report["patrol_reset_count"]:
        if provider.strict:
            raise RuntimeError("解锁前局部坐标重置，请重新预检")
        rospy.logwarn(
            f"[arm] 地面未解锁期间检测到局部坐标重置 "
            f"({F.site_report['patrol_reset_count']} -> {est.reset_count})，"
            f"已重新锚定起飞原点 ({est.position[0]:+.3f}, {est.position[1]:+.3f}, {est.position[2]:+.3f})"
        )
        F.INITIAL_X, F.INITIAL_Y, F.INITIAL_Z = est.position
        F.INITIAL_YAW = est.yaw
        F.site_report["patrol_reset_count"] = est.reset_count
        if F.height is not None:
            F.height.policy.reset_count = est.reset_count
        F.setpoint.set_zhold_mode(F.INITIAL_X, F.INITIAL_Y, F.INITIAL_Z, F.INITIAL_YAW, 0.0, 0.0)


def main():
    single_instance_guard()
    # disable_signals=True: Ctrl+C 不再让 rospy 先把 ROS 关掉, 而是在主线程抛
    # KeyboardInterrupt → 走下面的 except/finally, 这时服务还能调 (切 AUTO.LAND /
    # 还原模式才发得出去)。进程退出前在 __main__ 里 signal_shutdown。
    rospy.init_node(C.NODE_NAME, disable_signals=True)
    # disable_signals 同时关掉了 rospy 对 SIGTERM 的处理; 让 SIGTERM (kill) 和 Ctrl+C
    # 走同一条路, 否则进程会被直接杀掉、cleanup 一行都不执行。
    def _sigterm(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _sigterm)
    try:
        provider = provider_for(F.site_report)
        check_startup(provider.name)
    except (OSError, ValueError) as exc:
        rospy.logerr("定位源核对失败，取消任务 " + str(exc))
        return 1
    if (provider.strict or (F.site_report or {}).get("window_live")) and rospy.get_param("/use_sim_time", False):
        rospy.logerr("当前定位源或窗户在线入口不接受仿真时钟")
        return 1
    F.tele.localization = provider
    try:
        return _run(provider)
    finally:
        provider.close()


def _run(provider):
    init_log_dir()
    F.terminal = configure_terminal_output()
    if F.terminal:
        rospy.loginfo("[终端] 底部显示当前操作，完整记录见 events.log")

    rospy.Subscriber("/mavros/state", State, F.tele.set_state)
    rospy.Subscriber("/mavros/local_position/pose", PoseStamped, pose_cb)
    rospy.Subscriber("/mavros/local_position/velocity_local",
                     TwistStamped, F.tele.set_velocity)
    rospy.Subscriber("/mavros/battery", BatteryState, F.tele.set_battery)
    rospy.Subscriber("/mavros/target_actuator_control",
                     ActuatorControl, F.tele.set_actuator)
    rospy.Subscriber("/mavros/setpoint_raw/target_local",
                     PositionTarget, F.tele.set_target_local)
    report = F.site_report or {}
    rospy.Subscriber("/mavros/estimator_status", EstimatorStatus,
                     F.tele.set_estimator_status)
    rospy.Subscriber("/mavros/extended_state", ExtendedState,
                     F.tele.set_extended_state)
    provider.subscribe(F.tele)
    if report.get("window_live"):
        from vb09.flight.window_link import Link, fingerprint
        control = rospy.Publisher("/window/control", String, queue_size=1)
        F.window = Link(fingerprint(), control.publish)
        rospy.Subscriber("/window/status", String,
                         lambda m: F.window.receive(m.data, rospy.Time.now().to_sec()), queue_size=1)
        if report["window_live"] == "drive":
            if input("将执行解锁和起飞。已确认飞手、场地及接管，输入 FLY 后回车继续 > ") != "FLY":
                return 1
    rospy.Subscriber(C.GATE_STATUS_TOPIC, String, F.gate_in.on_status, queue_size=5)
    rospy.Subscriber("/flight_ctrl/select", String, F.gate_in.on_web_select, queue_size=5)   # 网页选点 (2026-11-08)
    F.gate_in.init_select()            # /gate/select 发布器先连上; 跟踪类目标清掉桥里上一次的选点 (2026-11-09)
    rospy.Subscriber(C.CAM_STATUS_TOPIC, String, F.gate_in.on_cam, queue_size=1)
    rospy.Subscriber("/mavros/statustext/recv", StatusText, statustext_cb, queue_size=50)

    pub = None
    if report.get("window_live") != "check":
        pub = rospy.Publisher("/mavros/setpoint_raw/local", PositionTarget, queue_size=10)
    status_pub = rospy.Publisher(C.STATUS_TOPIC, String, queue_size=1)
    # 网页监控。遥测线程最先起来 —— preflight 阶段网页就能看到状态。
    telem_pub = rospy.Publisher(C.TELEMETRY_TOPIC, String, queue_size=1)
    config_pub = rospy.Publisher(C.CONFIG_TOPIC, String, queue_size=1, latch=True)
    try:
        read_ground_clearance = start_ground_clearance(rospy)
    except Exception as e:
        rospy.logwarn(f'离地观测配置或订阅失败: {e}')
        read_ground_clearance = None
    effective_height = (report.get("derived") or {}).get("height_protection")
    height_config = HeightConfig.from_knobs(effective_height or report.get("knobs", {}))
    if height_config.requires_range or height_config.agl_mode == "只记录" or read_ground_clearance is not None:
        F.height = HeightControl(height_config, read_ground_clearance, F.tele.height_estimate,
                                 visual_source=provider.name)
        if height_config.laser_takeoff:
            F.height.policy.takeoff_sample = F.tele.takeoff_sample
    threading.Thread(target=telemetry_loop, args=(telem_pub, read_ground_clearance), daemon=True).start()
    publish_config(config_pub)

    rospy.loginfo("Waiting for services...")
    for name in ["/mavros/set_mode", "/mavros/cmd/arming",
                 "/mavros/cmd/command", "/mavros/param/get"]:
        rospy.wait_for_service(name, timeout=10.0)
    set_mode  = rospy.ServiceProxy("/mavros/set_mode", SetMode)
    arm_srv   = rospy.ServiceProxy("/mavros/cmd/arming", CommandBool)
    cmd_long  = rospy.ServiceProxy("/mavros/cmd/command", CommandLong)
    param_get = rospy.ServiceProxy("/mavros/param/get", ParamGet)
    param_pull = None
    if ParamPull is not None:
        try:
            rospy.wait_for_service("/mavros/param/pull", timeout=2.0)
            param_pull = rospy.ServiceProxy("/mavros/param/pull", ParamPull)
        except Exception as e:
            rospy.logwarn(f"/mavros/param/pull 不可用 ({e}) —— 参数缓存没就绪时只能拒绝起飞")

    last_zdrop_trigger[0] = rospy.Time(0)
    last_fsync[0] = rospy.Time.now()

    patrol = live_route(F.site_report)
    if patrol is not None:
        telem_put("patrol", {"state": "preflight"})
    F.phase_ref[0] = "preflight"          # 网页显示用 (safety_monitor 此时还没起)
    if F.height is not None:
        F.height_log = open(os.path.join(F.log_dir, "height_control.jsonl"), "w", encoding="utf-8")
    try:
        preflight_ok = preflight(param_get, set_mode, param_pull)
    finally:
        drain_height_log()
    if not preflight_ok:
        if F.height_log is not None:
            F.height_log.close()
            F.height_log = None
        F.phase_ref[0] = "preflight_failed"
        if patrol is not None:
            telem_put("patrol", {"state": "preflight_failed"})
        rospy.logerr(f"起飞前检查未通过，飞机未解锁。日志目录：{F.log_dir}")
        rospy.sleep(0.5)                # 让网页来得及看到预检失败
        return 1

    publish_config(config_pub)          # 原点已确定, 再发一次
    print_config_summary()

    if report.get("window_live") == "check":
        from vb09.flight.window_link import bench
        try:
            return bench()
        finally:
            if F.height_log is not None:
                F.height_log.close()
                F.height_log = None

    F.setpoint.set_velocity_mode(0.0, 0.0, 0.0, 0.0)

    rospy.loginfo("=" * 64)
    rospy.loginfo(f"起飞前检查通过。日志目录：{F.log_dir}")
    rospy.loginfo("2 秒后开始。按 Ctrl+C 可中止。")
    rospy.loginfo("=" * 64)
    rospy.sleep(2.0)

    threads = [
        threading.Thread(target=publisher_loop, args=(pub,), daemon=True),
        threading.Thread(target=status_loop, args=(status_pub,), daemon=True),
        threading.Thread(target=safety_monitor, daemon=True),
        threading.Thread(target=main_logger_loop, daemon=True),
        threading.Thread(target=visual_logger_loop, daemon=True),
        threading.Thread(target=ekf_logger_loop, daemon=True),
        threading.Thread(target=timing_logger_loop, daemon=True),
        threading.Thread(target=gate_logger_loop, daemon=True),
        threading.Thread(target=fsync_loop, daemon=True),
    ]
    for t in threads:
        t.start()

    entered_offboard = False
    landing_complete = False

    try:
        set_phase("prime")
        rospy.loginfo(f"[prime] flooding setpoint ({C.PRIME_SECONDS}s @ "
                      f"{C.SP_PUB_HZ}Hz = {int(C.PRIME_SECONDS*C.SP_PUB_HZ)} 条)")
        rospy.sleep(C.PRIME_SECONDS)

        check_startup(provider.name)
        if F.window or provider.strict:
            state, landed = F.tele.fcu_status(preflight=True)
            now = rospy.Time.now()
            est = F.tele.navigation_estimate(now, C.VISION_LOST_LAND_S)
            if (state is None or state.armed or state.mode != "MANUAL" or landed != 1 or est is None
                    or (F.window and not F.window.fresh(now.to_sec()))
                    or (provider.strict and (F.land_flag.is_set() or est.reset_count != report["patrol_reset_count"]))):
                reason = F.tele.localization_status(now)["reason"] if provider.strict else provider.fault
                raise RuntimeError("切 OFFBOARD 前机况、定位或窗户链路变化，取消起飞 " + reason)
        set_phase("offboard_switch")
        rospy.loginfo("[offboard] switching")
        r = set_mode(custom_mode="OFFBOARD")
        if not r.mode_sent:
            raise RuntimeError("SetMode OFFBOARD not sent")
        t_end = rospy.Time.now() + rospy.Duration(max(C.OFFBOARD_TIMEOUT, 3.0))
        while rospy.Time.now() < t_end:
            check_abort()
            if F.tele.state and F.tele.state.mode == "OFFBOARD":
                entered_offboard = True
                break
            rospy.sleep(0.05)
        if not entered_offboard:
            cur = F.tele.state.mode if F.tele.state else "?"
            raise RuntimeError(f"OFFBOARD not entered, mode={cur}")
        rospy.loginfo("[offboard] OK")

        set_phase("arm")
        arm_with_confirm(arm_srv, verify=_verify_arm)
        rospy.logwarn("*** ARMED ***")
        if provider.strict:
            now = rospy.Time.now()
            est = F.tele.navigation_estimate(now, C.VISION_LOST_LAND_S)
            if est is None or est.reset_count != report["patrol_reset_count"]:
                raise RuntimeError("解锁后定位失效或坐标重置，取消起飞 " + F.tele.localization_status(now)["reason"])

        # ---------------- 飞行序列 ----------------
        z_top = phase_takeoff()
        gx, gy = F.tele.xy()
        gz, gyaw = z_top, F.INITIAL_YAW

        if F.takeover[0] is None and not F.land_flag.is_set():
            check_abort()
            gx, gy, gz, gyaw = phase_gate(z_top)

        check_abort()

        # 穿环之后不返航: 不管成功/放弃/LAND, 都在当前位置原地降落
        if F.takeover[0] is None:
            if F.land_flag.is_set():
                rospy.logwarn(f"[main] LAND 路径: {F.land_reason[0]}")
                if F.height is not None and F.height.config.active:
                    F.height.hold_for_handoff(F.land_reason[0] or "land_requested")
                    landing_complete = phase_auto_land(set_mode)
                elif F.direct_land.is_set() or (patrol is not None and not (F.site_report or {}).get("patrol_handed_off")):
                    # 交接前撤销原起飞、移动或轨迹指令。重复 L 不再次切模式。
                    F.setpoint.set_velocity_mode(0.0, 0.0, 0.0, 0.0)
                    landing_complete = phase_auto_land(set_mode)
                else:
                    landing_complete = emergency_land(set_mode, gz, gyaw)
            else:
                phase_descend(gz, gyaw, gx, gy)
                landing_complete = phase_auto_land(set_mode)
        # 任何阶段 (包括上面的降落过程中) 被接管 → 只看不动
        if F.takeover[0] is not None:
            phase_handover()

    except KeyboardInterrupt:
        # disable_signals=True 后 Ctrl+C 落到这里, ROS 仍活着 → 下面 cleanup 的
        # 切 AUTO.LAND / 还原模式都能真正发出去。和普通异常同等处理: 不停桨。
        rospy.logerr("[EXCEPTION] Ctrl+C / SIGTERM")
        F.exc_reason[0] = "Ctrl+C / SIGTERM"

    except HeightFault as e:
        if F.height is not None:
            F.height.enrich_fault(e)
            F.height.fault(str(e))
            F.height.hold_for_handoff(str(e))
        F.exc_reason[0] = str(e)
        rospy.logerr(f"[高度保护] {e.terminal_message()}。已停止当前阶段，开始处理 PX4 接管。")
        for line in e.format_report(
            action="已停止当前阶段并保持悬停，开始请求 PX4 AUTO.LAND 接管",
            log_dir=F.log_dir,
        ).splitlines():
            rospy.logerr(line)

    except Exception as e:
        rospy.logerr(f"[EXCEPTION] {e}")
        rospy.logerr(traceback.format_exc())       # 完整堆栈 → events.log
        # 普通异常不是 FATAL (FATAL 只认 request_abort), 不停桨。
        F.exc_reason[0] = str(e)

    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)     # cleanup 期间再按 Ctrl+C 不能打断它
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        fatal = F.abort_flag.is_set()          # 只有 request_abort 会置它 (在下面置位之前读)
        st, landed = F.tele.fcu_status()
        last_state = F.tele.state
        armed = st.armed if st is not None else bool(last_state and last_state.armed)
        mode = st.mode if st else "?"
        grounded = landed == ExtendedState.LANDED_STATE_ON_GROUND
        action = cleanup_decision(fatal, F.takeover[0], armed, grounded, mode)
        # 穿环后多半落在离起飞点几米外: cleanup 不再按起飞点查水平围栏 (否则落地后还报越界)
        set_phase("cleanup", horiz=1e9, vel=1e9)

        if fatal:
            rospy.logerr(f"ABORT PATH [{SEV_FATAL}]: {F.abort_reason[0]} — motors stop NOW")
        elif F.takeover[0] is not None:
            rospy.logwarn(f"TAKEOVER PATH: 控制权在 {F.takeover[0]}")
        elif F.exc_reason[0] is not None:
            rospy.logerr(f"EXCEPTION PATH: {F.exc_reason[0]}")
        elif F.land_reason[0] is not None:
            rospy.logwarn(f"LAND PATH: {F.land_reason[0]}")
        rospy.logwarn(f"cleanup: armed={armed} 模式={mode} 在地上={grounded} → {action}")

        # 请求 AUTO.LAND 必须在停发设定点之前: 停发后 PX4 会走 OFFBOARD 丢失保护
        if action == "auto_land":
            if confirm_auto_land(set_mode):
                rospy.logwarn("cleanup: PX4 已接管降落，触地与上锁待确认")
            elif F.landing_handoff[0] == "unconfirmed":
                rospy.logerr("cleanup: AUTO.LAND 未确认，停发后由飞控 Offboard 失联保护处理")
        elif action == "ground_disarm":
            if disarm_on_ground(arm_srv):
                action = "none"
            else:
                rospy.logerr("cleanup: 地面普通上锁未确认")

        # 地上已上锁 (arm 被拒 / 解锁前出错 / 正常降落后): 停发设定点**之前**切回开局模式。
        # 否则停在 OFFBOARD 停发设定点 → 地上触发 offboard 丢失保护 → 下一次开局模式乱跳。
        if action == "none":
            try:
                restore_ground_mode(set_mode, grounded)
            except Exception as e:
                rospy.logwarn(f"cleanup: 还原模式异常 (忽略): {e}")

        F.abort_flag.set()                     # 停 setpoint 发布 / 监控 / 日志线程
        time.sleep(0.1)                      # 不用 rospy.sleep: 不依赖 ROS 时钟
        drain_timing_queue()
        drain_gate_queue()
        drain_height_log()

        if action == "disarm":
            rospy.logwarn("Executing force disarm (STOP)")
            ok = force_disarm_with_timeout(cmd_long, overall_timeout=2.0)
            if not ok:
                rospy.logerr("!!! FORCE DISARM FAILED OR TIMED OUT !!!")
                rospy.logerr("!!! Pull battery or hit QGC E-STOP NOW !!!")
            elif grounded:
                # 地上停桨后同样还原模式。等 /mavros/state 反映出已上锁再切。
                t_end = time.time() + 1.5
                while time.time() < t_end and F.tele.state and F.tele.state.armed:
                    time.sleep(0.05)
                try:
                    restore_ground_mode(set_mode, grounded)
                except Exception as e:
                    rospy.logwarn(f"cleanup: 还原模式异常 (忽略): {e}")
        elif action == "leave":
            rospy.logwarn(f"cleanup: 不动电机 —— 当前由 {F.takeover[0] or mode} 控制")

        if fatal:
            rospy.logerr(f"Terminated [{SEV_FATAL}]: {F.abort_reason[0]}")
        elif F.takeover[0] is not None:
            rospy.logwarn(f"Terminated [TAKEOVER]: 控制权在 {F.takeover[0]}")
        elif F.exc_reason[0] is not None:
            rospy.logerr(f"Terminated [EXCEPTION]: {F.exc_reason[0]}")
        elif F.land_reason[0]:
            rospy.logwarn(f"Terminated [{SEV_LAND}]: {F.land_reason[0]}")
        elif landing_complete:
            rospy.loginfo("*** FLIGHT COMPLETE ***")
        else:
            rospy.logerr("FLIGHT INCOMPLETE: 触地与上锁未确认")

        for f in (F.csv_main, F.csv_visual, F.csv_ekf, F.csv_timing, F.csv_gate, F.height_log):
            if f:
                try:
                    f.flush()
                except Exception:
                    pass
        fsync_all_logs()                     # close() 只到内核缓存; 撞机后马上拔电池也要留住
        for f in (F.csv_main, F.csv_visual, F.csv_ekf, F.csv_timing, F.csv_gate, F.height_log):
            if f:
                try:
                    f.close()
                except Exception:
                    pass
        rospy.loginfo(f"All logs closed (fsync 完成). Dir: {F.log_dir}")
        fsync_all_logs()                     # 把上面这行 events.log 也落盘

        # 恢复 Python 默认的 Ctrl+C 行为 (抛 KeyboardInterrupt)。SIG_DFL 会直接杀进程。
        signal.signal(signal.SIGINT, signal.default_int_handler)

    ok_end = (landing_complete and F.abort_reason[0] is None
              and F.exc_reason[0] is None and F.takeover[0] is None)
    return 0 if ok_end else 1
