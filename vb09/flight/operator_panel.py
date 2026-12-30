# -*- coding: utf-8 -*-
"""SSH 底部状态区。仅读取任务快照，不读取键盘、不发指令。"""
import math

from vb09.flight import config as C
from vb09.flight.ctx import F


def _number(value, unit):
    return f"{value:.2f}{unit}" if isinstance(value, (float, int)) and math.isfinite(value) else "--"


def _remaining(end, now):
    return f"  剩 {max(0, math.ceil(end - now))}s" if end is not None else ""


def _lock_current(hint, now):
    # 仅表示本轮任务锁定仍有同轨观测支持。放行还需要 CommitTrack 的完整复核。
    st, sample = F.gate_in.current_observation()
    if not sample or not st or st.get("ver_bad") or st.get("published") is not True:
        return False
    sel = sample.get("sel") or {}
    age = st.get("age_ms")
    return (st.get("pose") == "ok" and st.get("stage") not in ("search", "lost", "blind", "coast")
            and sel.get("state") == "bound" and type(hint.get("seq")) is int
            and sel.get("seq") == hint["seq"] and type(hint.get("tid")) is int
            and sel.get("trk_id") == st.get("trk_id") == hint["tid"]
            and -0.05 <= now - sample["recv"] <= C.GATE_STATUS_MAX_AGE
            and -0.05 <= now - sample["t"] <= C.GATE_CAP_MAX_AGE
            and type(age) in (float, int) and 0 <= age <= 1000 * C.GATE_STATUS_MAX_AGE
            and -0.05 <= now - sample["t"] + age / 1000 <= C.GATE_STATUS_MAX_AGE)


def _task(t, hint):
    """返回颜色、主提示、可用操作行。短提示尽量在 40 列内。"""
    now, seg = t["t"], t["sub_mode"]
    g, patrol, mission = (t.get(k) or {} for k in ("gate", "patrol", "mission"))
    mode = {"dock": "停靠", "dash": "冲刺", "shadow": "影子"}.get(t["mode"], t["mode"])
    tracked = getattr(F.gate_in, "tracked", False)
    if (seg != hint.get("seg") or g.get("seg") != seg or not -0.05 <= now - hint["t"] <= 0.6):
        return "warn", "任务状态更新中", []
    back = []
    if hint["back"]:
        back = ["M 暂停回手动" if seg == "patrol_review" else "M 或 WASD/RF/QE/空格 回手动"]
    if seg == "window":
        window = g.get("window") or {}
        stage = window.get("stage", "WAIT")
        title = "窗户 " + stage + "  垂距 " + _number(window.get("plane_m"), "m")
        if stage == "READY":
            return "warn", title, ["确认目标后 K 回车授权"] + back
        return "info", title, (["在检测窗口点目标窗格"] if stage == "SELECT" else []) + back
    if seg == "manual":
        title = "手动待命"
        keys = []
        if hint["patrol"]:
            if mission.get("state") == "paused":
                title = "巡逻暂停"
                keys.append(f"T 续飞 {mission.get('paused_waypoint') or ''}   C 取消进度")
            else:
                keys.append("T 在 A 开始巡逻   V 重设 A 和航向")
                anchor = mission.get("patrol_anchor")
                if anchor:
                    x, y = anchor["position"][:2]
                    keys.append(f"A 局部 ({x:.1f},{y:.1f}) 航向 {anchor['yaw_deg']:.0f}°")
            keys.append("N 跳过巡逻进入" + mode)
        else:
            keys.append("T 开始找窗" if F.window else "T 开始" + mode + ("   V 重设 A 回巡逻" if hint["route"] else ""))
            if tracked:
                keys.append("1-5 按排名选点   C 清除选点")
        keys.extend(["W/S 前后  A/D 左右  R/F 升降", "Q/E 左右转  空格 悬停  J 正常降落"])
        if g.get("patrol_anchor_error"):
            title = "重设失败 " + g["patrol_anchor_error"]
        return ("bad" if g.get("patrol_anchor_error") else "info",
                title + _remaining(hint.get("manual_end"), now), keys)
    if seg.startswith("patrol_"):
        if patrol.get("state") != seg:
            return "info", "巡逻切换中", back
        wp = patrol.get("waypoint_id", "")
        if seg == "patrol_review":
            if patrol.get("recovering") or not patrol.get("remaining_s"):
                return "bad", "确认失效 · 等待新观测", ["n 回车 跳过本批"] + back
            tid = patrol["default_track_id"]
            keys = [f"y 回车 确认 #{tid} 进入{mode}", "n 回车 跳过本批继续巡逻"]
            ids = patrol.get("candidate_ids") or []
            if len(ids) > 1:
                keys.append("y 编号 回车 可选 " + " ".join(map(str, ids)))
            return "warn", f"{wp} 待确认 #{tid}  剩 {patrol['remaining_s']}s", keys + back
        if seg == "patrol_scan":
            return "info", f"{wp} 扫视 {patrol['sector_index']}/{patrol['sector_count']}", back
        return "info", "巡逻飞往 " + wp, back
    track, dock = g.get("track") or {}, g.get("dock") or {}
    if seg == "wait":
        return "info", "等待识别", (["1-5 按排名选点"] if tracked else []) + back
    if seg == "align":
        step = track.get("step")
        label = {"refine": "等待锁定", "approach": "自动抵近"}.get(step, "调整位置和朝向")
        return "warn" if step == "refine" else "info", label, ([track["why"]] if track.get("why") else []) + back
    if seg == "hold" and mission.get("state") in ("completed", "aborted", "cancelled"):
        return "info", "任务收尾 · 悬停待降落", []
    if seg == "hold" and dock.get("follow"):
        follow = dock.get("following")
        return ("info" if follow else "warn",
                ("跟随中" if follow else "跟随暂停") + _remaining(dock.get("t_end"), now),
                ([track["why"]] if track.get("why") else []) + back)
    if seg in ("hold", "commit"):
        locked = (g.get("gate_used") or {}).get("locked")
        current = not tracked or (locked and _lock_current(hint, now))
        badge = ("已锁定 #%s" % hint["tid"] if current else "锁定待复核") if tracked else mode
        if seg == "hold":
            return ("ok" if current else "bad", badge + " · 定点停靠" +
                    _remaining(hint.get("hold_end") or dock.get("t_end"), now), back)
        key, end = hint.get("commit") or ("", None)
        speed = _number((g.get("plan") or {}).get("v"), "m/s")
        if key == "settle":
            return "warn", "停稳复核中 · 无需再按键", back
        if not current or (end and end <= now):
            return "bad", "确认待复核 · 暂勿放行", back
        if key not in ("G", "Y"):
            return "warn", "未放行 · 等待重新确认", back
        action = "Y 接受计划并确认（G 无效）" if key == "Y" else "G 确认冲刺"
        return "ok" if tracked else "warn", badge + " · " + speed + _remaining(end, now), [
            action + " 短按", "确认后仍需复核"] + back
    return "info", "任务收尾" if seg == "abort" else mode, back


def panel_rows(t):
    phase, seg = t["phase"], t["sub_mode"]
    if phase not in ("takeoff", "gate", "descend", "auto_land", "handover"):
        return []
    latest = (t.get("height_protection") or {}).get("latest") or {}
    decision = latest.get("decision") or {}
    stop = "X 强制停桨"
    footer = "L 紧急降落   " + stop
    tone, title, keys = "info", "", []
    if t["abort"]:
        tone, title, footer = "bad", "紧急停桨请求", ""
    elif phase == "handover" or t["takeover"]:
        tone, title, footer = "bad", "飞手已接管 · 任务退出", stop
        if phase == "handover":
            keys = ["Ctrl+C 退出脚本，电机保持原状态"]
    elif phase == "auto_land":
        footer = stop
        confirmed = t["landing_handoff"] == "confirmed"
        tone, title = ("info", "PX4 已接管 · 等待上锁") if confirmed else ("warn", "PX4 降落接管未确认")
    elif phase == "gate" and seg in ("dash", "brake"):
        tone, title = "warn", "冲刺中" if seg == "dash" else "制动中"
        footer = ("降落已延后" if t["land"] else "L 制动后降落") + "   " + stop
    elif t["land"]:
        tone, title, footer = "warn", "已请求降落 · 等待交接", stop
    elif phase == "gate" and decision.get("blocks_mission"):
        tone, title = "bad", "离地保护 · 任务暂停"
    elif phase == "gate":
        tone, title, keys = _task(t, F.operator_hint)
        laser = latest.get("laser_hold") or {}
        if laser.get("fault"):
            tone, title = "bad", "激光失效 · " + laser["fault"]
            if seg == "manual":
                keys = ["局部 Z 手动 · 自动任务已停", "WASD 移动  R/F 升降  J 正常降落"]
        elif laser.get("paused"):
            action = "激光恢复原高度" if laser.get("restoring") else "局部位置保持"
            tone, title = "warn", action + " · 剩 " + _number(laser.get("remaining_s"), "s")
            detail = ("目标净空 " + _number(laser.get("target_m"), "m")
                      if laser.get("restoring") else laser["reason"])
            keys = [detail + " · 暂停期间确认无效"]
        elif laser.get("stage"):
            if laser.get("reason") == "正常":
                title += " · 激光定高 " + _number(laser.get("target_m"), "m")
            else:
                tone, title = "warn", laser.get("reason", "激光检查") + " · " + title
    else:
        title = "起飞爬升" if phase == "takeoff" else "正常下降"
        if decision.get("state") in ("laser_takeoff", "laser_landing"):
            title += " · 激光辅助"
    if not F.keyboard_active:
        keys, footer = [], "终端按键未启用"
    z, z0 = t["z_filt"], t["origin"][2]
    dz = z - z0 if z is not None and z0 is not None else None
    obs = t.get("ground_clearance") or {}
    agl = obs.get("clearance_m") if obs.get("valid") else None
    volts = getattr(F.tele.battery, "voltage", None)
    mode = getattr(F.tele.state, "mode", "--")
    values = f"{mode}  {_number(volts, 'V')}  Z {_number(dz, 'm')}  激光 {_number(agl, 'm')}"
    return [(tone, title), ("", values)] + [("info", k) for k in keys] + [("bad", footer)]
