# -*- coding: utf-8 -*-
"""
vb09/flight/steps/dock.py —— 停靠: STANDOFF 飞到目标前方停住对正 / HOLD 悬停记录检测
===============================================================================
2026-10-31 (PLAN_refactor_v2 第 7 步)。MODES["dock"] = [Acquire, StandOff, VScan, Hold]。步骤里没有
目标类型判断 —— 只用 Lock 的 aim / n (ArUco / 红点给同样的 Lock 就能直接用)。

StandOff  停靠点 S = aim − dir·GATE_DOCK_D (水平), 高度 = aim 的高度
            dir = −n 的水平分量 (朝目标飞为正); Lock 没有 n → 用当前视线方向
          复用 common.move_to (≤ GATE_REPO_V, 机头盯目标, 全程在目标前 ≥ |REPO_X_MAX|) + turn_to 对正
          S 出了水平范围 (GATE_XY_MAX) / 高度带 [GATE_Z_MIN_DZ, GATE_Z_MAX_DZ] → 放弃 (回手动段)
VScan     (2026-11-05, GATE_VSCAN_DZ > 0 才做; = 0 时什么都不做, 也不改遥测段)
          在 S 只改高度: 降到 S−dz → 升到 S+dz → 回 S (GATE_VSCAN_V, 机头盯目标), 高度夹在手动段高度带里。
          目的是给感知换视角: 红点椭圆的法向单个视角有两个镜像解, 视线变 ≥ 10° 才分得开
          (3 m 处 ±0.3 m ≈ 11°; 原地转头不行 —— 光心只挪几 cm)。扫完再等 GATE_VSCAN_WAIT_S 秒拿法向:
            拿到 → lock["n"] 换成它 (以后的冲刺按法向进入), 打印它和停靠方向的夹角
            没拿到 → 打印原因 (/gate/status 的 n_why), 照旧按视线方向, 不算失败
Hold      启用跟随时，仅跟踪类目标在锁定后随目标平移。否则在 S 悬停 GATE_DOCK_HOLD_S 秒，结束时打印验收数:
            停靠误差 (飞机位置离 S, 中位数 / 最大)   要求 < 20 cm
            aim 横向抖动 (每帧观测投到靶面 h / v 的标准差)   要求 < 3 cm
          然后回手动段 (换位置 T 再来 / J 正常降落 / L 紧急降落), 和影子模式一样
"""
import math

import rospy
import gate_plan as gp
from vb09.common import geom
from vb09.flight import config as C
from vb09.flight.steps.base import Step
from vb09.flight.steps.common import move_to, turn_to
from vb09.flight.terminal_output import log_progress

DOCK_ERR_OK_CM = 20.0          # 验收线 (PLAN_refactor_v2 第 7 步), 只用于打印 ✓ / ✗
DOCK_AIM_SD_OK_CM = 3.0


def _r(v, nd=3):
    return [round(float(x), nd) for x in v] if v is not None else None


class StandOff(Step):
    name = "align"
    vel_lim = "pre"

    def run(self, ctx, lock):
        lock = lock if lock is not None else ctx.acq
        if lock is None or lock.get("c") is None:
            ctx.fail("停靠: 没有目标估计")
        p = ctx.pos()
        aim = tuple(float(v) for v in lock.aim[:3])
        d_in, src = None, "法向"
        if lock.n is not None:
            d_in = geom.hunit(geom.vmul(lock.n, -1.0))
        if d_in is None:
            d_in, src = geom.hunit(geom.vsub(aim, p)), "视线"
        if d_in is None:
            ctx.fail("停靠: 目标在正上 / 正下方, 定不了停靠方向")
        D = C.GATE_DOCK_D
        S = (aim[0] - d_in[0] * D, aim[1] - d_in[1] * D, aim[2])
        o = ctx.origin
        r_xy = math.hypot(S[0] - o[0], S[1] - o[1])
        dz = S[2] - o[2]
        ctx.dock = {"S": _r(S), "aim": _r(aim), "d": round(D, 3), "dir": _r(d_in, 4), "dir_src": src,
                    "err_cm": None, "aim_sd_cm": None, "done": False}
        if r_xy > C.GATE_XY_MAX:
            ctx.fail(f"停靠点离起飞点水平 {r_xy:.2f}m > 水平范围 {C.GATE_XY_MAX:.2f}m")
        if not (C.GATE_Z_MIN_DZ <= dz <= C.GATE_Z_MAX_DZ):
            ctx.fail(f"停靠点高度 dz={dz:.2f}m 不在 [{C.GATE_Z_MIN_DZ:.2f}, {C.GATE_Z_MAX_DZ:.2f}] (相对起飞点)")
        rospy.loginfo(f"[gate] 停靠点 ({S[0]:+.2f},{S[1]:+.2f},{S[2]:+.2f}): 目标前 {D:.2f}m (方向按{src}), "
                      f"现在离它 {geom.vnorm(geom.vsub(S, p)):.2f}m")
        move_to(ctx, S, "ring", C.GATE_REPO_TIMEOUT, "停靠", ref=(aim, d_in))
        turn_to(ctx, gp.yaw_of(d_in), S, "对正目标")
        lock.standoff = S                    # 属性, 不进 dict (遥测 / gate.csv 不变)
        lock.d_in = d_in
        return lock


class VScan(Step):
    name = "align"
    vel_lim = "pre"

    def run(self, ctx, lock):
        dz = float(C.GATE_VSCAN_DZ)
        if dz <= 0 or lock is None:
            return lock                                  # 不扫: 不改段名, 不打日志 (和以前一模一样)
        S = getattr(lock, "standoff", None) or ctx.pos()
        aim = tuple(float(v) for v in lock.aim[:3])
        d_in = getattr(lock, "d_in", None) or geom.hunit(geom.vsub(aim, S))
        if d_in is None:
            ctx.fail("上下扫描: 目标在正上 / 正下方")
        o = ctx.origin
        z_lo = max(S[2] - dz, o[2] + C.TELEOP_DZ_MIN)
        z_hi = min(S[2] + dz, o[2] + C.TELEOP_DZ_MAX)
        info = {"dz": round(dz, 3), "z": [round(z_lo, 3), round(z_hi, 3)], "span_deg": None,
                "n": None, "n_sd_deg": None, "dev_deg": None, "why": None, "done": False}
        if ctx.dock is not None:
            ctx.dock["vscan"] = info
        if z_hi - z_lo < 0.2:
            info.update(why="高度带太窄", done=True)
            rospy.logwarn(f"[gate] 上下扫描: 高度带只剩 {z_hi - z_lo:.2f}m (起飞点 +{C.TELEOP_DZ_MIN:.1f} … "
                          f"+{C.TELEOP_DZ_MAX:.1f}m), 不扫")
            return lock
        dh = math.hypot(aim[0] - S[0], aim[1] - S[1])
        span = math.degrees(math.atan2(z_hi - aim[2], dh) - math.atan2(z_lo - aim[2], dh))
        info["span_deg"] = round(span, 1)
        clip = "" if (z_lo, z_hi) == (S[2] - dz, S[2] + dz) else "  (被高度带截了)"
        rospy.loginfo(f"[gate] 上下扫描: 高度 {z_lo:.2f} → {z_hi:.2f} → {S[2]:.2f}m{clip}, "
                      f"离目标 {dh:.2f}m → 视角跨度 ≈ {span:.1f}°")
        if span < C.GATE_VSCAN_SPAN_DEG:
            rospy.logwarn(f"[gate] 上下扫描: 视角跨度 {span:.1f}° < {C.GATE_VSCAN_SPAN_DEG:.0f}°, 法向可能定不下来 "
                          f"(加大扫描幅度 vscan, 或停近一点)")
        t0 = rospy.Time.now().to_sec()
        ref = (aim, d_in)
        for z, lab in ((z_lo, "上下扫描: 下降"), (z_hi, "上下扫描: 上升"), (S[2], "上下扫描: 回停靠点")):
            move_to(ctx, (S[0], S[1], z), "ring", C.GATE_REPO_TIMEOUT, lab, ref=ref, v=C.GATE_VSCAN_V)
        ctx.set_seg("align", f"上下扫描: 等法向 (≤ {C.GATE_VSCAN_WAIT_S:.0f}s)")
        t_end = rospy.Time.now().to_sec() + C.GATE_VSCAN_WAIT_S
        smp_n = None
        while rospy.Time.now().to_sec() < t_end:
            ctx.hold(S)
            got = [s for s in ctx.gate_in.valid_since(t0) if s.get("n") is not None]
            if got:
                smp_n = got[-1]
                break
            ctx.tick()
        if smp_n is None:
            last = ctx.gate_in.last or {}
            why = last.get("n_why") or ("法向不确定度 %.1f° > %.0f°" % (last["n_sd_deg"], C.GATE_N_SD_MAX_DEG)
                                        if isinstance(last.get("n_sd_deg"), (int, float)) else "没有法向")
            info.update(why=why, done=True)
            rospy.logwarn(f"[gate] ★ 上下扫描: 没拿到法向 ({why}) —— 照旧按视线方向")
            return lock
        n = tuple(float(v) for v in smp_n["n"][:3])
        n_sd = smp_n.get("n_sd")
        dev = gp.ang_deg(geom.hunit(geom.vmul(n, -1.0)), d_in) if geom.hunit(n) else None
        info.update(n=_r(n, 4), n_sd_deg=round(float(n_sd), 2) if isinstance(n_sd, (int, float)) else None,
                    dev_deg=round(dev, 1) if dev is not None else None, done=True)
        lock["n"] = n                                    # 以后的步骤 / 冲刺按这个法向
        rospy.logwarn(f"[gate] ★ 上下扫描: 法向 ({n[0]:+.3f},{n[1]:+.3f},{n[2]:+.3f})"
                      + (f" ±{n_sd:.1f}°" if isinstance(n_sd, (int, float)) else "")
                      + (f", 和现在的停靠方向差 {dev:.1f}°" if dev is not None else ""))
        return lock


def _sd(xs):
    if len(xs) < 2:
        return float("nan")
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _follow_sample(ctx, lock, seq, now):
    """跟随只认本轮切换后、新鲜且实际命中的同一条双目轨迹。"""
    st, s = ctx.gate_in.current_observation()
    if (not s or not st or st.get("stage") != "follow" or st.get("published") is not True
            or st.get("ver_bad") or st.get("pose") != "ok" or st.get("age_ms") != 0
            or s.get("src") not in ("dot_fused", "dot_stereo")):
        return None, "等待有效双目命中"
    sel = s.get("sel") or {}
    if (sel.get("mode") != "follow" or sel.get("state") != "bound" or sel.get("seq") != seq
            or sel.get("trk_id") != lock.trk_id or st.get("trk_id") != lock.trk_id):
        return None, "选点或轨迹已改变"
    if (not -0.05 <= now - s["recv"] <= C.GATE_STATUS_MAX_AGE
            or not -0.05 <= now - s["t"] <= min(C.GATE_STATUS_MAX_AGE, C.GATE_CAP_MAX_AGE)):
        return None, "观测过期"
    sig = s["sig"]
    if (not all(math.isfinite(x) for x in (*s["aim"], *sig)) or min(sig) < 0
            or max(sig[:2]) > 2 * C.GATE_LOCK_SD_LAT_CM or sig[2] > C.GATE_LOCK_SD_ALONG_CM):
        return None, "双目位置不确定度过大"
    return s, None


def _follow(ctx, lock):
    """锁定方向固定。相对停靠点随三维目标平移，机头限速转向当前视线。"""
    chosen = (ctx.track or {}).get("sel") or {}
    if (not lock or not lock.get("locked") or getattr(lock, "d_in", None) is None or type(lock.trk_id) is not int
            or type(getattr(lock, "sel_seq", None)) is not int or chosen.get("seq") != lock.sel_seq
            or chosen.get("trk_id") != lock.trk_id):
        ctx.fail("停靠跟随缺少一致的锁定轨迹")
    direction, D = lock.d_in, C.GATE_DOCK_D
    start = rospy.Time.now().to_sec()
    end = start + C.GATE_DOCK_HOLD_S
    speed = min(C.GATE_DOCK_FOLLOW_V, C.GATE_REPO_V)
    ctx.set_seg("hold", f"跟随红点 {C.GATE_DOCK_HOLD_S:g}s，保持 {D:.2f}m，指令 ≤ {speed:.2f}m/s")
    sp, aim = ctx.pos(), lock.aim
    ctx.dock = dict(follow=True, d=D, dir_src="锁定方向", S=_r(sp), t_end=round(end, 2), done=False)
    ctx.track.update(step="follow", why="等待视觉桥确认", sig=None, S=_r(sp), aim=None)
    seq = ctx.gate_in.send_select(dict(mode="follow", trk_id=lock.trk_id, from_seq=lock.sel_seq),
                                  why="停靠跟随")
    last_good, last_stamp, dt = start, None, 0.
    hits, active = 0, False
    try:
        while True:
            now = rospy.Time.now().to_sec()
            p = ctx.pos()
            s, why = _follow_sample(ctx, lock, seq, now)
            if s and geom.vnorm(geom.vsub(s["aim"], aim)) > C.GATE_APPR_JUMP:
                s, why = None, "目标跳变"
            if not s:
                hits = 0
                if active:
                    sp = p                  # 仅重锚一次，不能逐拍跟着漂移
                    rospy.logwarn("[gate] 跟随暂停，定点等待：" + why)
                active = False
            elif s["t"] != last_stamp:
                last_stamp = s["t"]
                hits += 1
                # 每张新图只滤一次，重获时同样要求连续三张。
                aim = geom.vadd(aim, geom.vmul(geom.vsub(s["aim"], aim), .45))
                if hits >= 3:
                    if not active:
                        rospy.loginfo("[gate] 已连续收到三帧双目观测，开始跟随")
                    last_good, active = now, True
            if active:
                goal = geom.vsub(aim, geom.vmul(direction, D))
                off = geom.vsub(goal, ctx.origin)
                if (math.hypot(*off[:2]) > C.GATE_XY_MAX
                        or not C.GATE_Z_MIN_DZ <= off[2] <= C.GATE_Z_MAX_DZ
                        or geom.vdot(geom.vsub(aim, p), direction) <= 0):
                    ctx.hold(p)
                    ctx.fail("跟随停靠点超出范围或目标已在身后")
                delta = geom.vsub(goal, sp)
                length = geom.vnorm(delta)
                if length > .02:
                    trial = geom.vadd(sp, geom.vmul(delta, min(1., speed * dt / length)))
                    if geom.vnorm(geom.vsub(trial, p)) <= C.GATE_REPO_LEASH:
                        sp = trial
                    else:
                        ctx.hold(p)
                        ctx.fail("跟随指令与实际位置偏差过大")
                ctx.yaw_step(math.atan2(aim[1] - p[1], aim[0] - p[0]), dt)
                ctx.dock.update(aim=_r(aim), err_cm=round(100 * geom.vnorm(geom.vsub(goal, p)), 1),
                                distance=round(math.hypot(aim[0] - p[0], aim[1] - p[1]), 3))
                ctx.track.update(aim=_r(aim), sig=_r(s["sig"], 1))
            else:
                why = why or "等待连续双目命中"
                ctx.dock.update(distance=None, err_cm=None, aim=None)
                ctx.track.update(aim=None, sig=None)
            ctx.track.update(why=why, S=_r(sp))
            ctx.dock.update(S=_r(sp), following=active)
            ctx.hold(sp)
            if now - last_good >= C.GATE_DOCK_FOLLOW_LOSS_S or (now >= end and not active):
                ctx.fail("跟随结束，未持续获得可信双目观测：" + (why or "观测中断"))
            if now >= end:
                break
            if now - ctx.t_log > 1.0:
                ctx.t_log = now
                log_progress(f"    [跟随] 剩余 {end-now:.1f}s  " +
                             (f"水平距离 {ctx.dock['distance']:.2f}m  相对误差 {ctx.dock['err_cm']:.1f}cm"
                              if active else why))
            dt = ctx.tick()
    finally:
        ctx.dock.update(following=False, done=True)
        ctx.gate_in.send_select({"mode": "none"}, why="结束停靠跟随")
    ctx.outcome = "dock"
    ctx.again("跟随结束，T 重新选点，J 正常降落 / L 紧急降落")
    return lock


class Hold(Step):
    name = "hold"
    vel_lim = "pre"

    def run(self, ctx, lock):
        if C.GATE_DOCK_FOLLOW and ctx.gate_in.tracked:
            return _follow(ctx, lock)
        ctx.begin_fixed_dock()
        S = getattr(lock, "standoff", None) or ctx.pos()
        d_in = getattr(lock, "d_in", None)
        T = C.GATE_DOCK_HOLD_S
        ctx.set_seg("hold", f"停靠: 悬停 {T:.0f}s, 记录检测 (gate.csv)")
        t0 = rospy.Time.now().to_sec() + 0.5          # 转头后先稳 0.5s 再算误差
        t_end = t0 + T
        ctx.hold_deadline = t_end
        paused = getattr(ctx, "laser_pause_s", 0.)
        errs = []
        if ctx.dock is not None:
            ctx.dock["t_end"] = round(t_end, 2)
        while True:
            now = rospy.Time.now().to_sec()
            if getattr(ctx, "laser_pause_s", 0.) != paused:
                delay = ctx.laser_pause_s - paused
                paused = ctx.laser_pause_s
                t_end += delay
                ctx.hold_deadline = t_end
                if ctx.dock is not None:
                    ctx.dock["t_end"] = round(t_end, 2)
                # 只评估重新稳定后的视觉样本，保留中断前已记录的有效位置误差。
                t0 = now
            if now >= t_end:
                break
            ctx.hold(S)
            if now >= t0:
                delta = geom.vsub(ctx.pos(), S)
                if getattr(ctx, "laser_ref", None):
                    status = ctx.laser_status()
                    if status["stage"] != "dock" or status["reason"] != "正常":
                        ctx.tick()
                        continue
                    delta = (*delta[:2], status["error_m"])
                errs.append(geom.vnorm(delta))
            if now - ctx.t_log > 1.0 and errs:
                ctx.t_log = now
                e_med, sd = self._stats(ctx, t0, errs, d_in)
                if ctx.dock is not None:
                    ctx.dock.update(err_cm=round(e_med * 100, 1), aim_sd_cm=sd)
                log_progress(f"    [停靠] 还剩 {t_end - now:.0f}s  离停靠点 {e_med * 100:.0f}cm"
                             + (f"  aim 抖动 h {sd[0]:.1f} / v {sd[1]:.1f} cm (n={sd[2]})" if sd else ""))
            ctx.tick()
        e_med, sd = self._stats(ctx, t0, errs, d_in)
        e_max = max(errs) if errs else float("nan")
        ok_e = e_med * 100 < DOCK_ERR_OK_CM
        ok_a = bool(sd) and max(sd[0], sd[1]) < DOCK_AIM_SD_OK_CM
        rospy.logwarn(f"[gate] ★ 停靠结果: 离停靠点 中位 {e_med * 100:.1f} / 最大 {e_max * 100:.1f} cm "
                      f"({'✓' if ok_e else '✗'} 要 < {DOCK_ERR_OK_CM:.0f})  "
                      + (f"aim 横向抖动 h {sd[0]:.1f} / v {sd[1]:.1f} cm, {sd[2]} 帧 "
                         f"({'✓' if ok_a else '✗'} 要 < {DOCK_AIM_SD_OK_CM:.0f})" if sd else "aim: 悬停期间没有有效帧 ✗"))
        if ctx.dock is not None:
            ctx.dock.update(err_cm=round(e_med * 100, 1), err_max_cm=round(e_max * 100, 1),
                            aim_sd_cm=sd, done=True, ok=bool(ok_e and ok_a))
        ctx.outcome = "dock"
        ctx.again("停靠做完了 (结果见日志 / 网页) —— 换个位置 T 再来, 或 J 正常降落 / L 紧急降落")
        return lock

    @staticmethod
    def _stats(ctx, t0, errs, d_in):
        """→ (位置误差中位数 m, [aim 抖动 h cm, v cm, 帧数] 或 None)。aim 没有就用环心。"""
        e_med = gp.median(errs) if errs else float("nan")
        smp = ctx.gate_in.valid_since(t0)
        pts = [s.get("aim") or s["c"] for s in smp]
        if len(pts) < 3:
            return e_med, None
        n = geom.vmul(d_in, -1.0) if d_in is not None else geom.hunit(geom.vsub(ctx.pos(), pts[-1]))
        if n is None:
            return e_med, None
        right, up = geom.gate_axes(n)
        h = [geom.vdot(q, right) for q in pts]
        v = [geom.vdot(q, up) for q in pts]
        return e_med, [round(_sd(h) * 100, 2), round(_sd(v) * 100, 2), len(pts)]
