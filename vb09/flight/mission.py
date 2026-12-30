# -*- coding: utf-8 -*-
"""
vb09/flight/mission.py —— 穿环任务: 一次尝试的状态机 (GateRun) 和 phase_gate (第 4.4 步换成 Step + run_mission)
===============================================================================
2026-10-30 从 stage12_gate.py 原样搬来 (第 4.2 步, tools/dev/split_stage12.py 生成);
共享状态改成 F.名字 (vb09/flight/ctx.py 的 FlightContext 单例), 参数是 C.名字。
"""

import sys
import json
import math
import time

import rospy
import gate_plan as gp      # 同目录, 纯函数
from vb09.flight import config as C
from vb09.flight import mode_spec as _ms

from vb09.flight.ctx import F
from vb09.flight.ctx import _f, check_abort, request_abort, request_land, set_phase, stop_requested, telem_put, tilt_limit
from vb09.flight.log import gate_queue
from vb09.flight.steps.base import StepBack, StepFail
from vb09.flight.devices import KeyReader, clamp, tilt_deg_from_quat, wrap_pi
from vb09.flight.height_control import HeightFault, RestartMission
from vb09.flight.window_link import WindowJog
from vb09.flight.terminal_output import log_progress
from vb09.profile.patrol import live_route


# =============================================================================
# ==========================   穿环: 状态机   =================================
# =============================================================================
# 2026-10-30 (第 4.4 步): GateStop / GateBack 改名 StepFail / StepBack, 定义在 steps/base.py; 老名字留着
GateStop, GateBack = StepFail, StepBack


class _ManualLanding(Exception):
    """手动段正常结束，交给主序列下降。不可设置或清除故障 LAND 标志。"""


def _l3(v):
    return [_f(x) for x in v] if v is not None else None


class MissionCtx:
    """
    步骤看到的 ctx (原 GateRun)。run_mission() 创建它, 依次 ctx.enter(step); lock = step.run(ctx, lock)。
    步骤只能通过它下指令: pos / vel / hold / yaw_step / set_seg / fail / tick / setpoint / gate_in / again。
    tick() 统一做: 键盘、冲刺前的停止条件、遥测 gate 段、gate.csv、按 GATE_LOOP_HZ 节拍。
    任务状态 (acq / locked / plan / passed / dash_state …) 也在这里, 遥测 gate 段按它们拼。
    """

    def __init__(self, z_hold, patrol=False):
        self.patrol = patrol
        self.z_hold = z_hold
        self.seg = ""
        p = self.pos()
        self.p_hover = p
        self.yaw_sp = F.tele.yaw_measured()
        self.acq = None          # ACQUIRE 粗估 (gate_plan.fuse_samples 的结果)
        self.locked = None       # ALIGN 锁定值 (+ t_lock)
        self.plan = None
        self.plan_seq = 0
        self.t0 = None           # 冲刺起点 (ROS 秒)
        self.lvl = 0             # 0 正常 / 1 卡纸处置 (L1)
        self.passed = False
        self.dash_state = None   # (t, s_plan, v_plan, s_est, v_est)
        self.land_deferred = None
        self.outcome = ""
        self.dock = None         # 停靠: {S, d, d_in_src, err_cm, aim_sd_cm, t_end} (遥测 gate.dock)
        self.track = None        # 跟踪类目标的步骤状态 (steps/track.py; 遥测 gate.track, 只有它们用)
        self.keys = None
        self.flags = set()
        self.move = None         # 本拍最后一个方向/悬停键 (手动段用)
        self.nkeys = 0           # 本拍读到几个字符 (手动段: 有键 = 重新计时)
        self.back_ok = False     # True = 冲刺前的段, M / 移动键 → 回手动段
        self.n_try = 0           # 第几次 (按 T 开始一次 +1)
        self.last_why = ""       # 上一次放弃的原因 (遥测 gate.why)
        self.pre = None          # 手动段预规划结果 (遥测 gate.pre)
        self.rate = rospy.Rate(C.GATE_LOOP_HZ)
        self.last_t = rospy.Time.now().to_sec()
        self.t_log = 0.0
        self.origin = (F.INITIAL_X, F.INITIAL_Y, F.INITIAL_Z)
        self.params = gp.params_from_globals(vars(C))
        self.step = None         # 当前步骤 (enter 设)
        self._again = None       # 步骤要求"做完回手动段"的原因 (影子档), 见 again()
        self.mission_state = "idle"
        self.mission_stage = "patrol" if patrol else C.MISSION_MODE
        self.pending_decision = None
        self.pause_reason = ""
        self._patrol_step = None
        self._anchor_error = ""
        self._manual_paused = False
        self.manual_deadline = None
        self.commit_prompt = None
        self.hold_deadline = None
        self.laser_ref = None
        self.laser_pause_s = 0.
        self._back_after_laser = False
        self.takeoff_datum = z_hold - C.TAKEOFF_HEIGHT

    def set_mission_state(self, state, *, stage=None, pending=None, reason=""):
        """统一记录并发布任务生命周期状态：idle / running / paused / cancelled / completed / aborted / takeover。"""
        self.mission_state = state
        if stage is not None:
            self.mission_stage = stage
        self.pending_decision = pending
        self.pause_reason = reason or ""
        paused_wp = self._patrol_step.paused_waypoint() if (
            self._patrol_step is not None and hasattr(self._patrol_step, "paused_waypoint")
        ) else None
        status = {
            "state": self.mission_state,
            "stage": self.mission_stage,
            "pending_decision": self.pending_decision,
            "reason": self.pause_reason,
            "paused_waypoint": paused_wp,
        }
        anchor = getattr(self._patrol_step, "anchor", None)
        if anchor is not None:
            p, yaw = anchor
            status["patrol_anchor"] = {"position": _l3(p), "yaw_deg": _f(math.degrees(yaw))}
        telem_put("mission", status)

    def clear_pending_auth(self, *, clear_selection=False, why=""):
        """退出人工确认并清空残留按键/待执行网页选点，防止异常或暂停恢复继承旧授权。"""
        if self.keys is not None:
            if hasattr(self.keys, "end_review"):
                self.keys.end_review()
            if hasattr(self.keys, "drain"):
                self.keys.drain()
        self.flags, self.move, self.nkeys = set(), None, 0
        if getattr(F.gate_in, "tracked", False):
            if hasattr(F.gate_in, "take_web_select"):
                F.gate_in.take_web_select()
            if clear_selection and hasattr(F.gate_in, "send_select"):
                F.gate_in.send_select({"mode": "none"}, why=why or "清理旧选点授权")

    # ---------------- 步骤 ----------------
    def enter(self, step):
        """
        进入一个步骤。平台白名单属性在这里生效 (步骤只声明):
          committed (冲刺) → 速度包络放开到冲刺档, 不能再回手动段, 停桨线换成 GATE_DASH_TILT_DEG;
                             tick() 推迟 LAND 到刹停后
          vel_lim "pre"    → 冲刺前的速度包络 GATE_PRE_VEL_LIM
        """
        self.wait_height_protection()
        self.step = step
        if step.committed:
            set_phase("gate")                                  # 速度包络放开到冲刺档
            self.back_ok = False
            F.dash_tilt_on[0] = True                             # 停桨线换成 GATE_DASH_TILT_DEG
        elif step.vel_lim == "pre":
            set_phase("gate", vel=C.GATE_PRE_VEL_LIM)

    def again(self, why):
        """步骤做完后回手动段 (能回的话), why 显示在手动段提示里。"""
        self._again = why

    @property
    def setpoint(self):
        return F.setpoint

    @property
    def gate_in(self):
        return F.gate_in

    # ---------------- 小工具 ----------------
    def pos(self):
        p = F.tele.pose
        if p is None:
            return (F.INITIAL_X, F.INITIAL_Y, self.z_hold if hasattr(self, "z_hold") else F.INITIAL_Z)
        q = p.pose.position
        return (q.x, q.y, q.z)

    def vel(self):
        v = F.tele.velocity
        if v is None:
            return (0.0, 0.0, 0.0)
        l = v.twist.linear
        return (l.x, l.y, l.z)

    def set_seg(self, name, msg=None):
        if name != self.seg:
            if name == "commit":
                self.wait_height_protection()
            self.seg = name
            F.sub_mode_ref[0] = name
            rospy.loginfo(f"[gate] ── 段 {name}" + (f": {msg}" if msg else ""))

    def yaw_step(self, target, dt):
        """yaw 设定值以 GATE_YAW_RATE 朝 target 走一步。→ 剩余误差 (rad)。"""
        err = wrap_pi(target - self.yaw_sp)
        step = C.GATE_YAW_RATE * dt
        self.yaw_sp = wrap_pi(self.yaw_sp + clamp(err, -step, step))
        return wrap_pi(target - F.tele.yaw_measured())

    def hold(self, p):
        self.move_sp(p)

    def move_sp(self, p, vx_ff=0.0, vy_ff=0.0):
        F.setpoint.set_zhold_mode(p[0], p[1], p[2], self.yaw_sp, vx_ff, vy_ff,
                                  laser_ref=self.laser_ref)

    def begin_fixed_dock(self):
        if F.height is not None and F.height.config.primary_for("dock"):
            self.laser_ref = ("dock", None)

    def laser_status(self):
        return F.height.laser_status()

    def check_laser(self):
        h = F.height
        if h is None or not h.config.has_hold or h.laser_released:
            return
        h.decision()
        fault = h.laser_status()["fault"]
        if not fault:
            return
        est = F.tele.height_estimate(rospy.Time.now())
        if not est.valid or est.reset_count != h.policy.reset_count or self.keys is None:
            raise HeightFault("激光主高度失效，无法转手动：" + fault)
        h.release_laser(F.setpoint, est)
        self.clear_pending_auth(clear_selection=True, why="激光主高度失效")
        rospy.logerr(f"[定高] {fault}，转局部 Z 手动，本次禁止自动任务。J 正常降落 / L 紧急降落")
        raise GateBack("激光主高度失效：" + fault)

    def wait_laser(self):
        """保持任务调用栈，等待发布器验证回波。此处不推进计时、航段或授权。"""
        h = F.height
        if self.laser_ref is None or h is None or not h.laser_status()["paused"]:
            return
        started = time.monotonic()
        correcting = False
        rospy.logwarn(f"[定高] {self.seg} 暂停，锁定局部位置，等待可信测距，旧确认无效")
        while True:
            self._poll_operator(dash=False)
            self.wait_height_protection()
            self.check_laser()
            if ((self.patrol or F.tele.localization.strict)
                    and F.tele.navigation_estimate(rospy.Time.now(), C.VISION_LOST_LAND_S) is None):
                raise HeightFault("estimate_invalid")
            if h.resume_laser(F.setpoint, self.laser_ref):
                break
            status = h.laser_status()
            if status.get("restoring") and not correcting:
                rospy.logwarn(f"[定高] 原始视觉复核通过，保持水平位置，缓慢恢复到 {status['target_m']:.2f} m 净空")
            correcting = status.get("restoring", False)
            extra = C.LaserRecovery.MAX_S if status.get("drift_recovery") else 0.
            if time.monotonic() - started > h.laser.timeout + extra + .2:
                raise HeightFault("激光接管未响应")
            self.rate.sleep()
        self.clear_pending_auth(clear_selection=self.patrol, why="激光恢复，清除旧授权")
        self.laser_pause_s += time.monotonic() - started
        self.last_t = rospy.Time.now().to_sec()
        self.yaw_sp = F.tele.yaw_measured()
        if getattr(self, "_back_after_laser", False):
            self._back_after_laser = False
            raise GateBack("测距复核期间请求回手动")
        if h.config.agl_recovery == "恢复后转手动" and self.seg != "manual":
            if self.keys is None:
                raise HeightFault("激光恢复后无法转手动，终端不可用")
            raise GateBack("测距恢复，按档案回手动")
        rospy.loginfo(f"[定高] 可信测距已恢复，继续 {self.seg}，暂停 {time.monotonic()-started:.2f} s")

    def fail(self, why):
        raise GateStop(why)

    @staticmethod
    def _raw_sigma(f, smp):
        """
        样本是桥每帧的环心观测 (ring_w, 没经过桥的滤波) 时, 多帧中值的 σ ≈ 单帧 σ / √k。
        样本是桥的融合估计 (老版桥 / target) 时, 每帧的 σ 已经是融合后的, 不再除。
        """
        sg = f.get("sig_hva")
        if sg and smp and all(s.get("raw") for s in smp):
            k = max(1, len(smp))
            f["raw"] = True
            f["sig_hva_frame"] = sg
            # 多帧中值的标准误: 用实际散布 (p90−p10 ≈ 2.56σ, 中值效率 ≈ 1.25) 和桥报的单帧 σ 取大的
            sp = f.get("spread_hva") or (0.0, 0.0, 0.0)
            f["sig_hva"] = tuple(max(x, 1.25 * y / 2.56) / math.sqrt(k) for x, y in zip(sg, sp))

    @staticmethod
    def _sd_fields(f):
        """融合结果里给遥测用的 σ 字段。sd_hva_cm = 靶面 (横 h, 竖 v, 深度) σ 中位数。"""
        sg = f.get("sig_hva")
        if sg:
            f["sd_hva_cm"] = [round(x, 2) for x in sg]
            f["sd_cm_xyz"] = [round(max(sg[0], sg[1]), 2)] * 3

    @staticmethod
    def _sig_txt(f):
        sg = f.get("sig_hva")
        return f"横{sg[0]:.1f}/竖{sg[1]:.1f}/深{sg[2]:.1f}cm" if sg else "?"

    def used(self):
        """遥测 / 规划用的环: 锁定值 > 粗估 > 最新一帧。→ dict 或 None"""
        if self.dock and self.dock.get("follow"):
            if self.seg != "hold" or not self.dock.get("following"):
                return None
            return {"c": self.dock["aim"], "aim": self.dock["aim"], "sig": self.track["sig"],
                    "n": gp.vmul(self.locked.d_in, -1.)}
        if self.locked:
            return self.locked
        if self.acq:
            return self.acq
        s = F.gate_in.latest_valid()
        if s is None:
            return None
        return {"c": s["c"], "aim": s["aim"], "n": s["n"], "k": 1, "spread_cm": None,
                "sig": s.get("sig")}

    def n_used(self, u, p):
        """→ (法向, 来源)。没有法向时用"−进入方向"或视线方向代替 (网页靠它画靶面)。"""
        if u and self.dock and self.dock.get("follow"):
            return u["n"], "dock_dir"
        if u and u.get("n") is not None:
            return u["n"], "bridge"
        if self.plan is not None and self.plan.dir is not None:
            return gp.vmul(self.plan.dir, -1.0), "plan_dir"
        if u:
            d = gp.hunit(gp.vsub(p, u["c"]))
            if d is not None:
                return d, "los"
        return None, None

    # ---------------- 每拍 ----------------
    def _poll_operator(self, dash, allow_back=True):
        if self.keys is not None:
            move, flags, eof, nk = self.keys.poll()
            if 'x' in flags:
                request_abort(f"gate X 键 (段 {self.seg})")
            if eof:
                request_land("gate stdin EOF (SSH 断连?)")
            if 'l' in flags:
                request_land("gate L 键", direct=True)
            elif ('j' in flags and not dash and allow_back and self.seg == "manual"
                  and not stop_requested() and F.takeover[0] is None
                  and (F.height is None or not F.height.decision().blocks_mission)):
                raise _ManualLanding()
            self.flags, self.move, self.nkeys = flags, move, nk
        else:
            self.flags, self.move, self.nkeys = set(), None, 0
        check_abort()
        if F.takeover[0] is not None:
            raise GateStop("控制权被接管", retry=False)
        if F.land_flag.is_set():
            if not dash:
                raise GateStop(f"LAND 请求: {F.land_reason[0]}", retry=False)
            if self.land_deferred is None:
                self.land_deferred = F.land_reason[0]
                rospy.logwarn(f"[gate] LAND 请求 ({F.land_reason[0]}) —— 冲刺中, 推迟到刹停后执行")
        if allow_back and not dash and self.back_ok and ('m' in self.flags or self.move is not None):
            if getattr(self, "laser_ref", None) is not None and F.height is not None and F.height.laser_status()["paused"]:
                # 回手动不能重新开始断流计时。L/X/飞手接管已在上面优先处理。
                self._back_after_laser = True
                self.flags, self.move = set(), None
                return
            raise GateBack("操作员按了 %s" % ("M" if 'm' in self.flags else "移动键"))

    def wait_height_protection(self):
        if F.height is None or not F.height.config.active:
            return
        while True:
            decision = F.height.decision()
            if not decision.blocks_mission:
                return
            self._poll_operator(dash=False, allow_back=False)
            if decision.state == "ready" and F.height.restart_mission(F.setpoint):
                rospy.loginfo("[height] 净空已恢复，从当前位置重新规划")
                raise RestartMission()
            self.rate.sleep()

    def tick(self, dash=None):
        """dash=None: 按当前步骤 committed 决定 (冲刺中 LAND 推迟、不响应 M)。"""
        if dash is None:
            dash = bool(self.step is not None and self.step.committed)
        now = rospy.Time.now().to_sec()
        dt = min(max(now - self.last_t, 0.0), 0.2)
        self.last_t = now
        self._poll_operator(dash)
        self.wait_height_protection()
        self.check_laser()
        try:
            self._telem_and_log(now)
        except Exception as e:
            rospy.logwarn_throttle(C.THROTTLE_S, f"[gate] 遥测/日志出错 (不影响飞行): {e}")
        self.rate.sleep()
        if self.laser_ref is not None:
            self.wait_laser()
        return dt

    def _telem_and_log(self, now):
        p, v = self.pos(), self.vel()
        u = self.used()
        n, n_src = self.n_used(u, p)
        g = {"seg": self.seg}
        along = off = pred = ttc = v_al = None
        if u is not None and n is not None:
            h_, v_, along = gp.to_plane(p, u["c"], n)
            off = [h_, v_]
            right, up = gp.gate_axes(n)
            v_al = -gp.vdot(v, n)
            if self.seg in ("dash", "brake") and v_al > 0.2 and along > 0:
                ttc = along / v_al
                pred = [h_ + gp.vdot(v, right) * ttc, v_ + gp.vdot(v, up) * ttc]
            elif self.plan is not None and self.plan.ok:
                ah, av, _ = gp.to_plane(self.plan.aim, u["c"], n)
                pred = [ah, av]                       # 计划从瞄点穿过
            else:
                pred = list(off)
            sd = u.get("sd_cm_xyz") or [C.GATE_SD_MAX_CM] * 3
            hva = u.get("sd_hva_cm") or (list(u["sig"]) if u.get("sig") else None)
            sdh, sdv = (hva[0], hva[1]) if hva else (max(sd), max(sd))
            g.update({
                "gate_used": {
                    "c": _l3(u["c"]), "n": _l3(n), "n_src": n_src,
                    "aim": _l3(u.get("aim") or u["c"]),
                    "sd_cm": _l3(sd), "sd_hva_cm": _l3(hva), "n_sd_deg": _f(u.get("n_spread_deg")),
                    "locked": bool(self.locked), "t_lock": (self.locked or {}).get("t_lock"),
                    "r_in": C.R_IN, "r_out": C.R_OUT, "spread_cm": _f(u.get("spread_cm")),
                    "k": u.get("k")},
                "along": _f(along), "off": _l3(off), "pred_cross": _l3(pred),
                "pred_sd_cm": [_f(math.hypot(sdh, 5.0)), _f(math.hypot(sdv, 5.0))],
                "ttc": _f(ttc), "v_along_meas": _f(v_al),
            })
        ds = self.dash_state
        g["v_along_cmd"] = _f(ds[2]) if ds and self.seg in ("dash", "brake") else 0.0
        lv = F.gate_in.latest_valid()
        g["gate_age"] = _f(now - lv["t"]) if lv else None
        if self.plan is not None and self.plan.ok:
            P = self.plan
            g["commit"] = {"d": _f(P.d_run), "passed": bool(self.passed),
                           "abort_ok": self.seg in ("manual", "wait", "align", "commit", "abort")}
            g["plan"] = {"seq": self.plan_seq,
                         "pts": [_l3(self.p_hover), _l3(P.S), _l3(P.aim), _l3(P.E)],
                         "labels": ["悬停点", "起跑点", "穿越点", "制动终点"],
                         "mode": "dash",
                         "v": _f(P.v), "summary": P.summary(), "dir_why": P.dir_why,
                         "v_set": _f(C.DASH_V),
                         "slow": bool(P.v < C.DASH_V - 1e-9),
                         "slow_why": P.slow_why,
                         "need_confirm": bool(P.need_confirm),
                         "v_hit": _f(P.v_hit_nom), "v_hit_worst": _f(P.v_hit_worst),
                         "virtual": C.GATE_VIRTUAL_OFFSET > 0}
            g["brake"] = {"end": _l3(P.E), "dist": _f(P.brake_dist), "acc": _f(C.BRAKE_ACC),
                          "s_b": _f(P.traj.s_b), "s_stop": _f(P.s_stop),
                          "pass_run": _f(C.PASS_RUN),
                          "pass_lag": _f(P.pass_lag), "pass_actual": _f(P.pass_actual),
                          "wall_left": _f((P.tol or 0.0) + C.M_BACK)}
        nv, nr, rej = F.gate_in.counters()
        g["det"] = {"n_valid": nv, "n_rej": nr, "rej": rej}
        if ds:
            g["dash"] = {"t": _f(ds[0]), "s_plan": _f(ds[1]), "v_plan": _f(ds[2]),
                         "s_est": _f(ds[3]), "v_est": _f(ds[4])}
        g["lvl"] = self.lvl
        g["why"] = self.last_why        # 上一次放弃的原因 (回手动段后网页提示行显示)
        if self.seg == "manual" and self._anchor_error:
            g["patrol_anchor_error"] = self._anchor_error
        if self.seg == "manual" and self.pre:
            pr = self.pre
            g["pre"] = {"ok_full": bool(pr["ok_full"]), "v_set": _f(C.DASH_V), "v_room": _f(pr["v_room"]),
                        "why": pr["why"], "xy_need": _f(pr["xy_need"]), "d_back_need": _f(pr["d_back_need"])}
        g["land_deferred"] = self.land_deferred
        g["shadow"] = bool(C.GATE_SHADOW)
        g["mode"] = C.MISSION_MODE
        if self.dock is not None:
            g["dock"] = dict(self.dock)           # 拷贝: 遥测线程序列化时步骤还在改它
        if self.track is not None:
            g["track"] = dict(self.track)
        if F.window and self.seg == "window":
            row = F.window.fresh(now)
            g["window"] = ({k: row.get(k) for k in ("stage", "reason", "seq", "plane_m", "t")}
                           if row else {"stage": "WAIT"})
        telem_put("gate", g)
        if F.terminal:
            F.operator_hint = dict(seg=self.seg, t=now, back=self.back_ok,
                                   patrol=self.patrol, route=self._patrol_step is not None,
                                   manual_end=self.manual_deadline, commit=self.commit_prompt,
                                   hold_end=self.hold_deadline,
                                   tid=getattr(self.locked, "trk_id", None),
                                   seq=getattr(self.locked, "sel_seq", None))

        # ---- gate.csv
        if F.writer_gate is None:
            return
        st, age = F.gate_in.latest()
        det = (st or {}).get("target") if st else None
        mode, spp, _, _, yaw_sp = F.setpoint.snapshot()
        nan = float("nan")

        def fx(x, fmt="%.3f"):
            return (fmt % x) if isinstance(x, (int, float)) and x == x else "nan"
        cc = (u or {}).get("c") or (nan,) * 3
        aa = ((u or {}).get("aim") or cc) if u else (nan,) * 3
        nn = n or (nan,) * 3
        q = F.tele.pose.pose.orientation if F.tele.pose else None
        sg_ = (lv or {}).get("sig") or (nan,) * 3
        rw_ = (st or {}).get("ring_w") or (nan,) * 3
        row = [
            "%.3f" % now, self.seg, fx(along), fx(off[0] if off else None),
            fx(off[1] if off else None), fx(pred[0] if pred else None),
            fx(pred[1] if pred else None), fx(ttc), fx(v_al), fx(g.get("v_along_cmd")),
            fx((now - lv["t"]) * 1000 if lv else None, "%.0f"),
            fx(cc[0]), fx(cc[1]), fx(cc[2]), fx(nn[0], "%.4f"), fx(nn[1], "%.4f"), fx(nn[2], "%.4f"),
            fx(aa[0]), fx(aa[1]), fx(aa[2]), int(bool(self.locked)),
            {0: "V", 1: "P", 2: "T"}.get(mode, "?"), self.lvl,
            fx(ds[1] if ds else None), fx(ds[2] if ds else None),
            fx(ds[3] if ds else None), fx(ds[4] if ds else None),
            fx(spp[0]), fx(spp[1]), fx(spp[2]), fx(p[0]), fx(p[1]), fx(p[2]),
            fx(math.degrees(F.tele.yaw_measured()), "%.1f"),
            fx(tilt_deg_from_quat(q) if q else None, "%.1f"),
            fx((st or {}).get("dist") if st else None),
            fx(det[0] if det else None), fx(det[1] if det else None), fx(det[2] if det else None),
            fx(age * 1000 if st else None, "%.0f"), nv, nr, int(self.land_deferred is not None),
            fx(sg_[0], "%.2f"), fx(sg_[1], "%.2f"), fx(sg_[2], "%.2f"),
            fx(tilt_limit()[0], "%.0f"),
            "%s|%s" % ((st or {}).get("src") or "", (st or {}).get("ring_src") or ""),
            fx(rw_[0]), fx(rw_[1]), fx(rw_[2]),
            int(bool(((st or {}).get("ring") or {}).get("partial"))) if st else "nan",
            json.dumps((st or {}).get("diag") or {}, ensure_ascii=False, separators=(",", ":"))
            if isinstance((st or {}).get("diag"), dict) else "",
        ]
        gate_queue.append(row)           # deque.append 线程安全, 不碰磁盘

    # ---------------- ACQUIRE ----------------
    # ---------------- MANUAL (手动段) ----------------
    def _reanchor_patrol(self):
        # 移交后 origin.z 可能已按激光起飞高度对齐。范围校验始终用原始起飞点。
        origin = (F.INITIAL_X, F.INITIAL_Y, F.INITIAL_Z)
        try:
            if self.flags != {"v"} or self.move is not None:
                raise ValueError("请单独按 V 设置巡逻 A，再单独按 T 启动")
            p, yaw = self._patrol_step.reanchor(origin)
        except ValueError as exc:
            self._anchor_error = str(exc)
            rospy.logwarn(f"[巡逻] 未更改 A 点：{exc}")
            return False
        self.clear_pending_auth(clear_selection=True, why="重新设置巡逻 A 点")
        self.patrol = True
        if F.site_report is not None:
            F.site_report["patrol_handed_off"] = False
        self.origin, self.rear_origin = origin, None
        self.p_hover, self.z_hold, self.yaw_sp = p, p[2], yaw
        self.acq = self.locked = self.plan = self.dock = self.track = self.pre = None
        self.outcome = self.last_why = self._anchor_error = ""
        # 手动循环在本拍统一更新设定值。V 不重建激光基准，也不清空滤波和故障计时。
        reason = (f"新 A 相对起飞点 ({p[0]-origin[0]:+.2f}, {p[1]-origin[1]:+.2f}, "
                  f"{p[2]-origin[2]:+.2f}) m，局部航向 {math.degrees(yaw):+.1f}°，航点高度不变")
        self.set_mission_state("idle", stage="patrol", pending="start_or_switch", reason=reason)
        telem_put("patrol", {"state": "waiting", "reason": "航点高度不变，按 T 从头巡逻", "next_mode": C.MISSION_MODE})
        rospy.logwarn(f"[巡逻] {reason}。核对航线后单独按 T 从第一航点开始。")
        return True

    def manual(self, why=""):
        """
        手动段: 键 (机体系 WASD 平移 / R F 升降 / Q E 转向 / 空格悬停),
        按 T 返回 = 开始或恢复任务; 巡逻阶段按 N = 结束巡逻直接进入后续模式; 按 C = 取消暂停进度/清选点。
        所有按键都是"给速度, 按 dt 积分", 松键 TELEOP_DEADMAN 后速度归零、位置冻结。
        GATE_MANUAL_TIMEOUT 内一个键都没按 → 降落。
        没有终端键盘 → 直接返回 (= 老行为: 起飞后马上找环)。
        """
        self.back_ok = False
        self._anchor_error = ""
        self._back_after_laser = False
        F.dash_tilt_on[0] = False
        set_phase("gate", vel=C.GATE_PRE_VEL_LIM)
        has_paused_patrol = bool(
            self.patrol and self._patrol_step is not None
            and hasattr(self._patrol_step, "has_progress") and self._patrol_step.has_progress()
        )
        paused_wp = self._patrol_step.paused_waypoint() if has_paused_patrol else None
        mode_label = (_ms.MODE_SPECS.get(C.MISSION_MODE) or {}).get("label", C.MISSION_MODE)
        start_label = (f"恢复原巡逻（继续前往 {paused_wp}）" if has_paused_patrol
                       else "在 A 点悬停后开始巡逻" if self.patrol
                       else f"开始{mode_label}模式")
        prompt = (f"巡逻已暂停于 {paused_wp}，T 恢复 / N 切{mode_label} / C 取消 / J 正常降落 / L 紧急降落" if has_paused_patrol
                  else f"在 A 点悬停后按 T 开始巡逻，或按 N 直接进入{mode_label}" if self.patrol
                  else "按 T 开始找环/规划")
        if F.window:
            prompt = start_label = "开始找窗，画面点选，SSH K 回车授权"
        self.set_seg("manual", why or prompt)
        self.clear_pending_auth(clear_selection=False)
        manual_only = F.height is not None and F.height.laser_released
        if manual_only:
            self.set_mission_state("aborted", pending="manual_or_land", reason=why)
        elif has_paused_patrol:
            self.set_mission_state("paused", stage="patrol", pending="resume_switch_or_cancel",
                                   reason=why or f"已暂停于 {paused_wp}")
            telem_put("patrol", {"state": "paused", "waypoint_id": paused_wp,
                                 "reason": why, "next_mode": C.MISSION_MODE})
        elif self.patrol:
            self.set_mission_state("idle", stage="patrol", pending="start_or_switch", reason=why)
            telem_put("patrol", {"state": "waiting", "reason": why, "next_mode": C.MISSION_MODE})
        else:
            self.set_mission_state("paused" if self._manual_paused else "idle",
                                   stage=C.MISSION_MODE, pending="start_or_land", reason=why)
        self.manual_select()                      # 没有键盘时也要把排队的网页点选发出去
        if F.window and self.keys is None:
            raise GateStop("窗户抵近必须有终端键盘", retry=False)
        if self.patrol and self.keys is None:
            raise GateStop("巡逻需要终端按键确认", retry=False)
        if self.keys is None:
            rospy.logwarn("[gate] 没有终端键盘 —— 跳过手动段, 直接找环")
            return "start"
        if why:
            rospy.logwarn(f"[gate] ── 手动段: {why}")
        landing_mode = F.height.config.agl_landing if F.height is not None else "局部 Z"
        landing_keys = f"J = 正常降落（{landing_mode}） | L = 请求 PX4 紧急降落 | X = 停桨"
        if manual_only:
            rospy.logwarn(f"[gate] 激光失效，仅限局部 Z 手动 WASD / RF / QE / 空格悬停 | {landing_keys}")
        elif F.window:
            rospy.logwarn(f"[窗户] 手动 WASD/RF/QE，空格悬停，T 找窗，M 回手动 | {landing_keys}")
            rospy.logwarn(f"[窗户] 远距 P 开始，逗号左前 / 句号右前 / 斜杠正前，"
                          f"合速度 ≤{C.TELEOP_XY_SPEED:g} m/s，P 或直接 T 起共 {C.WINDOW_TASK_TIMEOUT:g}s")
        elif has_paused_patrol:
            rospy.logwarn(f"[gate] ★ 手动段（巡逻已暂停于 {paused_wp}）: W前 S后 A左 D右 | R升 F降 | Q左转 E右转 | 空格悬停 | "
                          f"T = 恢复原巡逻 | N = 结束巡逻进入{mode_label} | C = 取消巡逻进度 | {landing_keys}")
        elif self.patrol:
            rospy.logwarn(f"[gate] ★ 手动段: W前 S后 A左 D右 | R升 F降 | Q左转 E右转 | 空格悬停 | "
                          f"T = {start_label} | N = 跳过巡逻进入{mode_label} | {landing_keys}")
        else:
            rospy.logwarn(f"[gate] ★ 手动段: W前 S后 A左 D右 | R升 F降 | Q左转 E右转 | 空格悬停 | "
                          f"T = 开始找环规划 | C = 清除选点 | {landing_keys}")
        if self._patrol_step is not None and not manual_only:
            rospy.logwarn("[巡逻] V = 用当前位置和机头方向设置新 A（有暂停进度先按 C），再按 T 从头巡逻")
        if self.patrol and self.n_try == 0 and not why and not has_paused_patrol:
            tx, ty, tz = self.origin[0], self.origin[1], self.z_hold
        else:
            tx, ty, tz = self.pos()
        yaw = self.yaw_sp
        vbx = vby = vz = yr = 0.0
        t0 = rospy.Time.now().to_sec()
        t_key = t0
        dt = 0.0
        action = "start"
        jog = WindowJog() if F.window and not manual_only else None
        if F.window:
            F.window.task_deadline = None
        if F.height is not None and F.height.config.primary_for("manual") and not manual_only:
            self.laser_ref = ("manual", self.takeoff_datum if not why and self.n_try == 0 else None)
            if self.laser_ref[1] is not None:
                tz = self.z_hold
        while True:
            now = rospy.Time.now().to_sec()
            if manual_only and self.flags.intersection({"t", "n", "v", "c"}):
                rospy.logwarn("[定高] 激光失效，本次仅允许手动和降落")
                self.flags = set()
            if 'v' in self.flags and self._patrol_step is not None:
                # V 不放行。同批 T/N/移动键不能启动、切模式或改变新 A。
                t_key = now
                if self._reanchor_patrol():
                    tx, ty = self.p_hover[:2]
                    if self.laser_ref is None:
                        tz = self.p_hover[2]
                    yaw = self.yaw_sp
                    start_label = "从新 A 点开始巡逻"
                self.flags, self.move = set(), None
                vbx = vby = vz = yr = 0.0
            remote = None
            if jog is not None:
                clock = time.monotonic()
                remote, event = jog.update(clock, self.flags, self.move, self.nkeys,
                                           F.window.fresh(now) is not None, dt)
                if event == "timeout":
                    raise GateStop("窗户任务超时")
                if event:
                    # 丢弃上个运动源的积分目标和前馈，保持局部 Z 和航向。
                    tx, ty = self.pos()[:2]
                    vbx = vby = vz = yr = 0.
                    if event == "stop":
                        self.flags.discard("t")
                        rospy.logwarn("[窗户] 远距已停发，停稳后单按 T 交接，继续远距须重新 P")
                    else:
                        rospy.logwarn(f"[窗户] 远距已启用，任务剩余 {jog.deadline-clock:.1f}s")
                if remote is None and self.move is None and self.flags and self.flags.issubset("p,./"):
                    self.nkeys = 0   # 已停的自动重复键不能延长手动闲置时间
            if F.window and (self.flags != {"t"} or self.move is not None or self.nkeys != 1):
                self.flags.discard("t")
            if 't' in self.flags:
                if jog is not None:
                    F.window.task_deadline = jog.handoff(clock)
                action = "resume" if has_paused_patrol else "start"
                rospy.logwarn(f"[gate] ★ T → {start_label}")
                break
            if 'n' in self.flags and self.patrol:
                action = "switch_mode"
                rospy.logwarn(f"[gate] ★ N → 结束巡逻，以当前位置直接进入{mode_label}模式")
                break
            if 'c' in self.flags:
                self._anchor_error = ""
                if has_paused_patrol:
                    self._patrol_step.reset_progress()
                    has_paused_patrol = False
                    paused_wp = None
                    start_label = "在 A 点悬停后开始巡逻"
                    self.clear_pending_auth(clear_selection=True, why="手动取消原巡逻进度")
                    self.set_mission_state("cancelled", stage="patrol", pending="start_or_switch",
                                           reason="操作员取消原巡逻进度")
                    telem_put("patrol", {"state": "cancelled", "reason": "操作员取消原巡逻进度",
                                         "next_mode": C.MISSION_MODE})
                    rospy.logwarn(f"[gate] ★ C → 已取消原巡逻进度并清除旧授权。"
                                  f"可按 V 重设 A、回 A 后按 T 重新巡逻、按 N 直接进入{mode_label}，或按 J 正常降落。")
                elif not self.patrol and getattr(F.gate_in, "tracked", False):
                    self.clear_pending_auth(clear_selection=True, why="手动清除旧选点")
                    self.set_mission_state("cancelled", stage=C.MISSION_MODE, pending="start_or_land",
                                           reason="操作员清除当前目标选点")
                    rospy.logwarn("[gate] ★ C → 已清除当前目标选点，重新选点后按 T 或按 J 正常降落。")
            if self.nkeys > 0:
                t_key = now
            self.manual_select()
            mv = self.move
            if remote is not None:
                vbx, vby = remote
                vz = yr = 0.
            elif mv is not None:
                vbx = vby = vz = yr = 0.0
                if mv == 'w':
                    vbx = C.TELEOP_XY_SPEED
                elif mv == 's':
                    vbx = -C.TELEOP_XY_SPEED
                elif mv == 'a':
                    vby = C.TELEOP_XY_SPEED
                elif mv == 'd':
                    vby = -C.TELEOP_XY_SPEED
                elif mv == 'r':
                    vz = C.TELEOP_Z_SPEED
                elif mv == 'f':
                    vz = -C.TELEOP_Z_SPEED
                elif mv == 'q':
                    yr = C.TELEOP_YAW_RATE
                elif mv == 'e':
                    yr = -C.TELEOP_YAW_RATE
            idle = now - t_key
            self.manual_deadline = t_key + C.GATE_MANUAL_TIMEOUT
            if idle > C.TELEOP_DEADMAN:
                vbx = vby = vz = yr = 0.0
            if idle > C.GATE_MANUAL_TIMEOUT:
                raise GateStop(f"手动段 {C.GATE_MANUAL_TIMEOUT:.0f}s 没有按键", retry=False)
            cy, sy = math.cos(yaw), math.sin(yaw)
            vx, vy = vbx * cy - vby * sy, vbx * sy + vby * cy
            tx += vx * dt
            ty += vy * dt
            yaw = wrap_pi(yaw + yr * dt)
            ddx, ddy = tx - F.INITIAL_X, ty - F.INITIAL_Y
            r = math.hypot(ddx, ddy)
            if r > C.TELEOP_XY_MAX:
                tx, ty = F.INITIAL_X + ddx * C.TELEOP_XY_MAX / r, F.INITIAL_Y + ddy * C.TELEOP_XY_MAX / r
                vx = vy = 0.0
            datum = self.origin[2]
            if self.laser_ref is not None:
                cap = F.height.config.agl_cruise_vz
                vz = clamp(vz, -cap, cap)
                # 重新接入时按一次性标定的离地基准限幅，避免局部 Z 漂移挪动手动高度带。
                datum = self.laser_ref[1]
                if datum is None:
                    status = self.laser_status()
                    if status["stage"] == "manual":
                        datum = status["datum_z"]
            if datum is not None:
                tz = datum + clamp(tz + vz * dt - datum, C.TELEOP_DZ_MIN, C.TELEOP_DZ_MAX)
            self.yaw_sp = yaw
            self.move_sp((tx, ty, tz), vx, vy)
            if now - self.t_log > 1.0:
                self.t_log = now
                pn = self.pos()
                lv = F.gate_in.latest_valid()
                self._rej_snap, rtxt = F.gate_in.rej_since(getattr(self, "_rej_snap", None))
                if manual_only:
                    seen = "激光失效，仅限局部 Z 手动和降落"
                elif has_paused_patrol:
                    seen = f"巡逻已暂停于 {paused_wp}（T 恢复 / N 切{mode_label} / C 取消）"
                elif self.patrol:
                    seen = f"巡逻待启动（V 重设 A / A 点悬停按 T 开始 / N 直接进入{mode_label}）"
                elif F.window:
                    seen = "T 找窗 / J 降落"
                elif lv is not None and now - lv["recv"] < 1.0:
                    dc = math.hypot(lv["c"][0] - pn[0], lv["c"][1] - pn[1])
                    if _ms.uses(C.MISSION_MODE, "dash"):        # 2026-11-06: 起跑提示只对冲刺类模式
                        dmin = gp.d_run_for(C.DASH_V, self.params)
                        hint = ("就地起跑" if dmin <= dc <= max(dmin, C.D_RUN_MAX) else
                                ("会后退到 %.1fm" % dmin) if dc < dmin else ("会前进到 %.1fm" % max(dmin, C.D_RUN_MAX)))
                    else:
                        hint = "停靠点在目标前 %.1fm" % C.GATE_DOCK_D if _ms.uses(C.MISSION_MODE, "dock") else "—"
                    seen = f"看到环: 水平 {dc:.2f}m 高差 {lv['c'][2] - pn[2]:+.2f}m ({hint})"
                    seen += "  " + self.manual_precheck(pn, now)
                else:
                    seen = rtxt or "没看到环"
                    self.pre = None
                log_progress(f"    [manual] d=({pn[0]-F.INITIAL_X:+.2f},{pn[1]-F.INITIAL_Y:+.2f},"
                             f"{pn[2]-F.INITIAL_Z:+.2f}) yaw={math.degrees(yaw):+.0f}°  {seen}  "
                             f"(无按键 {idle:.0f}s / {C.GATE_MANUAL_TIMEOUT:.0f}s)")
            pause_before = self.laser_pause_s
            dt = self.tick()
            if self.laser_pause_s != pause_before:
                # 丢弃失效前的长按速度和未到达的平移目标，不追赶暂停期间的键盘输入。
                tx, ty = self.pos()[:2]
                yaw = self.yaw_sp
                vbx = vby = vz = yr = dt = 0.
                t_key += self.laser_pause_s - pause_before
        self.check_laser()
        # T 后到巡逻核高的间隙保持名义高度和原参考，清掉平移前馈。
        if (self.laser_ref is not None and self.patrol and action in ("start", "resume")
                and F.height.config.primary_for("patrol")):
            self.hold((tx, ty, tz))
        else:
            if self.laser_ref is not None:
                tz = self.pos()[2]
            F.setpoint.set_zhold_mode(tx, ty, tz, yaw, 0.0, 0.0)
        self.laser_ref = None
        return action

    def manual_select(self):
        """
        跟踪类目标 (红点): 手动段里的选点立即发给桥 (2026-11-08) —— 网页点选 / 终端数字键 1–5 (按候选分数排序)。
        桥马上只发布选中的那条, 手动飞的视点照常进它的估计; 按 T 后 Detect 沿用这个选点 (不再自动重选)。环: 什么都不做。
        """
        if self.patrol:
            return
        gi = F.gate_in
        if not gi.tracked:
            return
        req = gi.take_web_select()
        if req is not None:
            gi.send_select(req, why="网页 (手动段)")
        pick = next((int(k) for k in self.flags if k in "12345"), None)
        if pick is None:
            return
        st, age = gi.latest()
        cands = [c for c in ((st or {}).get("cands") or []) if c.get("aim")] if age < C.GATE_STATUS_MAX_AGE else []
        cands.sort(key=lambda c: -float(c.get("score") or 0.0))
        if pick <= len(cands):
            gi.send_select({"mode": "track", "trk_id": int(cands[pick - 1]["id"])}, why="终端键 %d (手动段)" % pick)
        else:
            rospy.logwarn(f"[gate] 键 {pick}: 现在只有 {len(cands)} 个候选")

    def manual_precheck(self, pn, now):
        """
        手动段里 (2026-10-21) 每 2s 按飞机当前位置、最近 1s 的识别中值预规划一次:
        按 T 之前就知道 设定速度放不放得下 / 瞄点高度在不在带内, 不用 T 了才发现。
        → 一段日志文字; 结果放进 self.pre (遥测 gate.pre, 网页提示行显示)。
        """
        if not _ms.uses(C.MISSION_MODE, "dash"):
            return ""                # 2026-11-06: 不冲刺的模式 (停靠) 不按冲刺预规划
        if self.pre is not None and now - self.pre.get("_t", 0) < 2.0:
            return self.pre.get("_txt", "")
        smp = F.gate_in.valid_since(now - 1.0)
        if len(smp) < 3:
            return ""
        try:
            c = tuple(gp.median([s["c"][i] for s in smp]) for i in range(3))
            aims = [s["aim"] for s in smp if s.get("aim")]
            aim = tuple(gp.median([a[i] for a in aims]) for i in range(3)) if aims else c
            r = gp.preflight_check(aim, c, None, self.origin, self.params, 0.0,
                                   virtual_offset=C.GATE_VIRTUAL_OFFSET, p_now=pn,
                                   rear_origin=getattr(self, "rear_origin", None))
        except Exception as e:
            return f"(预规划出错: {e})"
        if r["ok_full"]:
            txt = f"按 {C.DASH_V:.1f} m/s: ✓ 放得下"
        else:
            txt = (f"按 {C.DASH_V:.1f} m/s: ✗ {r['why'] or '不可行'} → 最高 "
                   + (f"{r['v_room']:.1f} m/s" if r["v_room"] is not None else "—")
                   + (f", 满速要 xy_radius ≥ {r['xy_need']:.1f}" if r["xy_need"] and r["xy_need"] > C.GATE_XY_MAX else ""))
            if not (self.pre or {}).get("_warned"):
                rospy.logwarn(f"[gate] ★ 预规划 (按 T 之前): {txt}")
                r["_warned"] = True
            elif self.pre:
                r["_warned"] = True
        r.update(_t=now, _txt=txt, v_set=C.DASH_V)
        self.pre = r
        return txt

    def new_attempt(self):
        """按 T 之后: 清掉上一次的估计/计划, 以当前位置为悬停点开始。"""
        p = self.pos()
        self.p_hover = p
        self.z_hold = p[2]
        self.acq = self.locked = self.plan = None
        self.commit_prompt = self.hold_deadline = None
        self.dock = None
        self.track = None
        self.lvl = 0
        self.passed = False
        self.dash_state = None
        self.outcome = ""
        self.n_try += 1
        self.last_why = ""
        self.back_ok = self.keys is not None
        self.step = None
        self._again = None
        if self.n_try > 1:
            rospy.logwarn(f"[gate] ── 第 {self.n_try} 次")

def run_mission(z_hold, steps, patrol=None, patrol_step=None):
    """
    执行一个任务 (MODES[mode] 的步骤列表)。返回 (x, y, z, yaw) —— 结束时的悬停点, main 从这里原地降落。
    2026-10-30: 原 phase_gate, 中间写死的段序列换成 `for step in steps: ctx.enter(step); lock = step.run(ctx, lock)`。

    流程 (2026-10-19): 手动段 ─T→ 找环 → 规划 → 摆位 → 锁定 → 等 G → 冲刺 → 刹停悬停
      冲刺前放弃 (GateStop.retry) 或按 M / 移动键 (GateBack) → 回手动段, 可以 T 重来;
      LAND / 接管 / 手动段超时 → 原地悬停后返回 (降落)。影子模式做完也回手动段。
      FATAL (X 键 / 倾角 / 断链) 照常抛 RuntimeError 给 main 的 cleanup。
    巡逻模式: 先在 run.patrol=True 阶段执行 patrol_step; 终端确认红点后移交 (run.patrol=False),
      重锚悬停点与后方空间参考点, 无缝进入当前模式对应的 steps (停靠 / 冲刺 / 影子)。
      巡逻中途按 M / 移动键暂停或离地保护恢复回手动段后，可按 T 恢复原巡逻、N 切换进入后续模式、C 取消进度或 J 正常降落。
    """
    set_phase("gate", vel=C.GATE_PRE_VEL_LIM)
    run = MissionCtx(z_hold, patrol=patrol_step is not None)
    run._patrol_step = patrol_step
    run.rear_origin = None
    if F.site_report is not None:
        F.site_report["patrol_handed_off"] = False
    if sys.stdin.isatty():
        try:
            run.keys = KeyReader(preserve_pending=True)
            run.keys.__enter__()
        except Exception as e:
            rospy.logwarn(f"[gate] 键盘不可用 ({e})")
            run.keys = None
    if patrol_step is not None:
        mode_label = (_ms.MODE_SPECS.get(C.MISSION_MODE) or {}).get("label", C.MISSION_MODE)
        rospy.loginfo(f"[巡逻] T 开始/恢复巡逻，N 直接进入{mode_label}模式，C 取消暂停进度。"
                      f"等待红点确认时输入 y 进入{mode_label}模式，或 n 继续巡逻，均需回车。M 暂停回手动，L 请求 PX4 紧急降落。")
    elif F.window:
        rospy.loginfo("[窗户] T 搜索，点选后 SSH 按 K 并回车，M / 移动键回手动，J 手动降落，L 紧急降落")
    else:
        rospy.loginfo("[gate] 键盘: 手动段 WASD/RF/QE/空格 + T = 开始 | 冲刺前 M 或 WASD/RF/QE/空格 = 回手动段 | "
                  "G = 确认冲刺 | J = 手动段正常降落 | L = 请求 PX4 紧急降落（冲刺中延后） | X = 停桨")
    can_retry = run.keys is not None and C.GATE_ABORT_TO_MANUAL
    manual_on = patrol_step is not None or C.GATE_MANUAL_START
    patrol_vel = None if patrol is None else max(C.GATE_PRE_VEL_LIM, C.VEL_ENVELOPE_RATIO * patrol["speed_mps"])
    why_manual = ""
    try:
        while True:
            try:
                run.laser_ref = None
                action = "start"
                if manual_on:
                    action = run.manual(why_manual) or "start"
                if action == "switch_mode" and run.patrol:
                    if patrol_step is not None and hasattr(patrol_step, "reset_progress"):
                        patrol_step.reset_progress()
                    run.patrol = False
                    if F.site_report is not None:
                        F.site_report["patrol_handed_off"] = True
                    run.clear_pending_auth(clear_selection=True, why="手动结束巡逻切换后续模式")
                    cur = run.pos()
                    run.p_hover = cur
                    run.z_hold = cur[2]
                    run.rear_origin = cur
                    run.hold(cur)
                    telem_put("patrol", {"state": "patrol_handoff", "mode": C.MISSION_MODE,
                                         "reason": "操作员手动切换后续模式"})
                run.new_attempt()
                run._manual_paused = False
                if run.patrol:
                    set_phase("gate", vel=patrol_vel)
                    run.set_mission_state("running", stage="patrol")
                    run.enter(patrol_step)
                    resume_patrol = (
                        action == "resume"
                        and hasattr(patrol_step, "has_progress")
                        and patrol_step.has_progress()
                    )
                    handoff = (patrol_step.run(run, None, resume=True) if resume_patrol
                               else patrol_step.run(run, None))
                    run.check_laser()
                    laser_patrol = run.laser_ref is not None
                    run.laser_ref = None
                    if handoff is None:
                        run.set_mission_state("completed", stage="patrol", reason="巡逻完成，终点原地降落")
                        break
                    # 终端已确认红点：退出巡逻阶段，移交当前档案所选模式的步骤链
                    run.patrol = False
                    if F.site_report is not None:
                        F.site_report["patrol_handed_off"] = True
                    goal = tuple(handoff["goal"])
                    if laser_patrol:
                        goal = (*goal[:2], run.pos()[2])
                    run.p_hover = goal
                    run.z_hold = goal[2]
                    run.rear_origin = goal
                    z_ground = handoff.get("z_ground")
                    if isinstance(z_ground, (int, float)) and math.isfinite(z_ground):
                        run.origin = (run.origin[0], run.origin[1], float(z_ground))
                    run.hold(goal)
                run.set_mission_state("running", stage=C.MISSION_MODE)
                lock = None
                for step in steps:
                    run.enter(step)
                    lock = step.run(run, lock)
                    run.check_laser()
                    run.laser_ref = None
                if run._again is not None and can_retry:
                    manual_on = True
                    run._manual_paused = False
                    why_manual = run._again
                    continue
                run.set_mission_state("completed", stage=C.MISSION_MODE, reason=run.outcome or "completed")
                break
            except _ManualLanding:
                run.laser_ref = None
                # 不走重试、任务收尾等待或故障 LAND。就地消除手动速度前馈，
                # runner 在进入 descend 前仍会检查急停、接管和异步 LAND。
                p = run.pos()
                run.yaw_sp = F.tele.yaw_measured()
                run.hold(p)
                reason = "手动段 J 结束任务，按档案正常降落"
                run.set_mission_state("cancelled" if run.patrol or not run.outcome else "completed",
                                      reason=reason)
                if run.patrol:
                    telem_put("patrol", {"state": "cancelled", "reason": reason})
                rospy.loginfo(f"[gate] {reason}")
                return p[0], p[1], p[2], run.yaw_sp
            except RestartMission:
                run._manual_paused = True
                run.clear_pending_auth(clear_selection=not run.patrol, why="离地保护恢复清除旧授权")
                manual_on = bool(F.window) or run.patrol or run.seg == "manual"
                why_manual = "离地保护恢复"
                run.yaw_sp = F.tele.yaw_measured()
                if F.dash_tilt_on[0]:
                    F.dash_tilt_on[0] = False
                    set_phase("gate", vel=C.GATE_PRE_VEL_LIM)
                run.set_mission_state("paused", stage="patrol" if run.patrol else C.MISSION_MODE,
                                      reason="离地保护恢复")
                run.set_seg("replan", "离地保护恢复")
                continue
            except GateStop as e:
                run.laser_ref = None
                back = isinstance(e, GateBack)
                if (back or (e.retry and can_retry)) and F.takeover[0] is None and not F.land_flag.is_set():
                    run.hold(run.pos())
                    run._manual_paused = True
                    run.clear_pending_auth(clear_selection=False)
                    if back:
                        rospy.logwarn(f"[gate] {e.args[0]} —— 暂停并回手动段")
                        why_manual = str(e) if F.height is not None and F.height.laser_released else "操作员暂停并回手动段"
                    else:
                        rospy.logerr(f"[gate] 这一次放弃: {e.args[0]} —— 回手动段 (T 重来 / J 正常降落 / L 紧急降落)")
                        why_manual = f"上一次放弃: {e.args[0]}"
                    run.last_why = str(e.args[0])
                    run.outcome = ""
                    manual_on = True
                    continue
                run.outcome = run.outcome or "abort"
                if F.takeover[0] is not None:
                    run.set_mission_state("takeover", stage="patrol" if run.patrol else C.MISSION_MODE,
                                          reason=str(F.takeover[0]))
                else:
                    run.set_mission_state("aborted", stage="patrol" if run.patrol else C.MISSION_MODE,
                                          reason=str(e.args[0]))
                if run.patrol:
                    payload = {"state": "aborted", "reason": str(e.args[0])}
                    if patrol_step is not None and hasattr(patrol_step, "summary"):
                        payload["summary"] = patrol_step.summary()
                    telem_put("patrol", payload)
                run.set_seg("abort", str(e.args[0]))
                landing = "请求 PX4 紧急降落" if F.direct_land.is_set() else "请求就地降落"
                rospy.logerr(f"[gate] 放弃: {e.args[0]} —— {landing}")
                if F.takeover[0] is None:
                    if run.patrol and F.land_flag.is_set():
                        F.setpoint.set_velocity_mode(0.0, 0.0, 0.0, 0.0)
                    else:
                        run.hold(run.pos())
                break
        run.back_ok = False
        # 收尾: 以当前位置重锚 (冲刺中 VIO 可能跳过, 不回规划的 E 点)
        if (F.takeover[0] is None and not F.abort_flag.is_set()
                and not (run.patrol and F.land_flag.is_set())):
            hp = run.pos()
            run.hold(hp)
            if run.seg not in ("abort",):
                run.set_seg("hold", f"在当前位置悬停 {C.GATE_HOLD_S:.1f}s 后降落")
            set_phase("gate", vel=patrol_vel if run.patrol else None)
            t_end = rospy.Time.now().to_sec() + C.GATE_HOLD_S
            while not stop_requested():
                wait_height = False
                if F.height is not None and F.height.config.agl_mode == "启用":
                    decision = F.height.decision()
                    wait_height = decision.blocks_mission or decision.state in ("observe", "rearming", "pending")
                if rospy.Time.now().to_sec() >= t_end and not wait_height:
                    break
                run.hold(hp)
                try:
                    run.tick(dash=not run.patrol)
                except RestartMission:
                    hp = run.pos()
                except GateStop:
                    break
        F.dash_tilt_on[0] = False                   # 降落段回到平时的停桨线
        if run.land_deferred:
            rospy.logwarn(f"[gate] 冲刺中推迟的 LAND: {run.land_deferred} —— 现在降落")
        rospy.loginfo(f"[gate] 结束: {run.outcome or 'abort'}  (共 {run.n_try} 次)")
        p = run.pos()
        return p[0], p[1], p[2], run.yaw_sp
    finally:
        F.dash_tilt_on[0] = False
        if run.keys is not None:
            run.keys.__exit__(None, None, None)


def phase_gate(z_hold):
    """穿环: 按 C.MISSION_MODE (档案 mode; 旧写法 GATE_SHADOW = True → shadow) 选步骤列表。
    2026-11-08: 判定插件声明 TRACKED (红点) → 用 MODES_TRACKED (边飞边估的步骤链, 见 modes.py)。"""
    if F.window:
        from vb09.flight.steps.window import WindowStep
        return run_mission(z_hold, [WindowStep()])
    from vb09.flight.modes import steps_for
    steps = steps_for(C.MISSION_MODE, F.gate_in.tracked)
    route = live_route(F.site_report)
    if route is not None:
        from vb09.flight.steps.patrol import PatrolObserve
        patrol_step = PatrolObserve(route, F.site_report["patrol_reset_count"], F.INITIAL_YAW, z_hold)
        rospy.loginfo("[gate] 步骤 (巡逻 → %s): PatrolObserve → %s"
                      % (C.MISSION_MODE, " → ".join(type(s).__name__ for s in steps)))
        return run_mission(z_hold, steps, patrol=route, patrol_step=patrol_step)
    if F.gate_in.tracked:                 # 环的日志模板不变 (log_compare)
        rospy.loginfo("[gate] 步骤 (跟踪类目标): %s" % " → ".join(type(s).__name__ for s in steps))
    return run_mission(z_hold, steps)


GateRun = MissionCtx          # 老名字
