# -*- coding: utf-8 -*-
"""
vb09/profile/gate.py —— 现场档案的穿环部分: 穿环旋钮 / 旋钮→参数 / 校验 / 派生量 / 打印
===============================================================================
2026-10-30 第 5 步从 flight_profile.py 原样搬来; 通用部分 (表结构、_fmt、SCENE_TABLE …) 用 _c. 引 core。
★ core 在文件**末尾**才 import: core 导入时要用这里的 GATE_KNOBS, 两边谁先被 import 都能成立。
"""
import json
import math
import os
import re
import sys

from vb09.flight import mode_spec as _ms     # 纯数据, 不拉 ROS

# 2026-11-06: 每个穿环旋钮带 section (vb09/flight/mode_spec.py SECTIONS); 没有 section = 所有模式都用。
#   模式用到哪些区由它的步骤决定 (mode_spec.sections), 网页只显示这些区, 校验只查这些区;
#   别的区的旋钮照样保存在档案里, 越界只提示、不拒绝, 也不写进参数 (见 core.setup)。
GATE_KNOBS = [
    # ---------------- 穿环 (stage12) ----------------
    dict(key="dash_v", tasks=["gate"], section="dash", type="float", unit="m/s", label="冲刺速度", group="穿环",
         min=0.8, max=4.0, warn_hi=(3.0, "超过 3 m/s: 先在 T3 虚拟环逐级验证过再用"),
         help="冲刺巡航速度上限; 场地放不下时起飞后自动降速 (每次 0.3, 最低 1.2)"),
    dict(key="d_back", tasks=["gate"], section="dash_site", type="float", unit="m", label="环后空间", group="穿环场地",
         min=1.0, max=50.0,
         help="纸面 → 环后最近障碍 (墙) 的距离, 卷尺量。冲刺要过纸后再冲一段才刹车, 需要 ≈ "
              "1.3 + 0.2v + v²/5 m (2.5 m/s 约 3.05, 2.0 约 2.5, 1.3 约 1.9); 不够会自动降速"),
    dict(key="back_margin", tasks=["gate"], section="dash_site", type="float", unit="m", label="环后墙余量", group="穿环场地",
         min=0.1, max=2.0,
         warn_lo=(0.2, "低于 20cm: 纸面深度估计误差 (锁定时最大约 10cm) 和刹车超调都要从这里出"),
         help="冲刺刹停后机头离环后墙至少多远 (默认 0.3)。只管环后这一面; 两侧 / 起飞点后方的余量不变"),
    dict(key="d_rear", tasks=["gate"], section="dash_site", type="float", unit="m", label="起飞点后方空地", group="穿环场地",
         min=0.3, max=50.0,
         help="起飞点往后 (背离环) 还有多少空地。起跑点可能在起飞点后面"),
    dict(key="d_side", tasks=["gate"], section="dash_site", type="float", unit="m", label="两侧空间", group="穿环场地",
         min=0.6, max=50.0,
         help="环心 → 左右两侧最近障碍的距离 (取小的那边)"),
    dict(key="l_f", tasks=["gate"], section="body", type="float", unit="m", label="机头长", group="机体",
         min=0.05, max=1.0, help="机体中心 → 机头最前端 (含护桨, 不含针), 实测"),
    dict(key="l_r", tasks=["gate"], section="body", type="float", unit="m", label="机尾长", group="机体",
         min=0.05, max=1.0, help="机体中心 → 机尾最后端 (含护桨), 实测"),
    dict(key="w_half", tasks=["gate"], section="body", type="float", unit="m", label="半宽", group="机体",
         min=0.05, max=0.55, help="机体中心 → 最外侧 (含护桨), 实测。决定瞄点能偏离环心多远"),
    dict(key="mode", tasks=["gate"], type="choice", unit="", label="任务模式", group="穿环",
         choices=[v["label"] for v in _ms.MODE_SPECS.values()],
         help="冲刺 = 锁定后摆位冲刺穿环; 影子 = 识别 / 锁定 / 规划照做, 不摆位不冲刺, 计划发网页; "
              "停靠 = 识别后飞到目标前方 (停靠距离) 停住对正, 悬停 (停靠悬停) 记录检测, 不冲刺 —— 测检测稳定性用 "
              "(不填 = 冲刺; 旧写法 set.GATE_SHADOW = True 等同于 影子)"),
    dict(key="target", tasks=["gate"], type="choice", unit="", label="目标类型", group="穿环",
         choices=["环", "红点", "窗户"],
         help="飞行脚本按哪种目标判定识别结果 (→ TARGET_KIND, vb09/perception/registry.py)。"
              "桥 (run_vision.py --target) 要用同一种, 不一致会被强制 SIM。不填 = 环"),
    dict(key="dock_dist", tasks=["gate"], section="dock", type="float", unit="m", label="停靠距离", group="穿环",
         min=0.8, max=20.0,
         warn_hi=(8.0, "超过建议停靠距离 8 m，远处双目深度 σ 增大，可能较难收敛"),
         help="停靠点离目标多远 (水平, 沿目标法向; 没有法向沿视线)。红点最小 0.8 m，环最小 1.8 m；不填 = 3.0 (GATE_DOCK_D_AUTO)"),
    dict(key="dock_hold", tasks=["gate"], section="dock", type="float", unit="s", label="停靠悬停", group="穿环",
         min=1.0, max=600.0,
         warn_lo=(3.0, "短于建议停靠悬停 3 s，统计帧数偏少"),
         warn_hi=(300.0, "超过建议停靠悬停 300 s，请核对电池续航"),
         help="在停靠点悬停多久 (默认 20), 期间 gate.csv 照常记录; 结束打印停靠误差和 aim 抖动"),
    dict(key="dock_follow", tasks=["gate"], section="dock", type="choice", unit="", label="停靠后动作", group="穿环",
         choices=["定点悬停", "跟随红点"],
         help="默认定点悬停。跟随红点为实验功能，先静止锁定，再沿原方向保持停靠距离和同高。丢失先悬停，超时退出。"),
    dict(key="repo_v", tasks=["gate"], adv=True, type="float", unit="m/s", label="抵近与摆位速度", group="穿环",
         min=0.2, max=2.5,
         warn_hi=(1.2, "超过建议抵近与摆位速度 1.2 m/s，请核对对正收敛与刹车距离"),
         help="目标抵近和摆位阶段的移动速度（留空默认 0.6 m/s）"),
    dict(key="vscan", tasks=["gate"], section="scan", type="float", unit="m", label="上下扫描", group="穿环",
         min=0.0, max=0.6,
         help="到位后先降、再升这么多、回停靠点 (只改高度, 不横移), 给识别换视角定法向 "
              "(红点必须: 单个视角法向有两个解)。3 m 处 0.3 ≈ 视角跨度 11°, 至少要 10°。不填 / 0 = 不扫"),
    dict(key="refine_dy", tasks=["gate"], section="track", type="float", unit="m", label="换视角幅度", group="穿环",
         min=0.15, max=0.6,
         help="红点到停靠点 / 起跑点后还不够准 (横向 σ、深度 σ、法向) 时, 左右 (或上下) 移动的半幅 (默认 0.3)。"
              "3 m 处 0.3 ≈ 视角跨度 11°, 法向至少要 10°"),
    dict(key="appr_k", tasks=["gate"], section="track", adv=True, type="float", unit="σ", label="抵近留余",
         group="穿环", min=0.0, max=4.0,
         help="红点抵近时停在 停靠距离 + 这么多倍深度 σ 处 (默认 2): 远处深度不准时停在估计的近端, 越近越往前挪"),
    dict(key="relock_cm", tasks=["gate"], section="track", adv=True, type="float", unit="cm", label="重锁阈值",
         group="穿环", min=1.0, max=20.0,
         help="红点冲刺: 按 G 时最新估计和锁定值横向差超过它 → 按最新值重锁、重规划, 再按一次 G (默认 5)"),
    dict(key="allow_slow", tasks=["gate"], section="dash", type="choice", unit="", label="场地不够时降速", group="穿环",
         choices=["否", "确认", "是"],
         help="场地放不下设定的冲刺速度时: 否 = 规划失败回手动段 (说明卡在哪、最高能冲多快); "
              "确认 (默认) = 降到能飞的速度, 冲刺前必须按 Y 确认; 是 = 自动降速 (会标出来)"),
    dict(key="brake_over", tasks=["gate"], section="dash", adv=True, type="float", unit="s", label="刹车超调系数",
         group="穿环", min=0.0, max=1.0,
         help="刹停实际比规划多冲 ≈ 系数 × 冲刺速度 (默认 0.3: 10-21 实测 2.0 m/s 多冲 0.59 m)。"
              "离墙和水平范围按含超调的停止点查; 轨迹本身不变"),
    dict(key="pass_run", tasks=["gate"], section="dash", type="float", unit="m", label="过纸冲刺距离", group="穿环",
         min=0.2, max=3.0,
         help="冲刺: 机头碰到纸后保持冲刺速度再往前冲多远才开始刹车 (默认 1.0), 让机身整个穿过纸、不被纸缠住。"
              "控制滞后已自动补偿; 越大需要的环后空间越大"),
    dict(key="run_max", tasks=["gate"], section="dash", type="float", unit="m", label="最远起跑距离", group="穿环",
         min=0.0, max=8.0, warn_hi=(5.0, "超过 5 m: 远处锁定的横向 σ 和盲冲中的 VIO 漂移都会变大"),
         help="开始规划时飞机离环在 [最小助跑, 它] 之间就地起跑; 更远就前进到它, 更近就后退到最小助跑。"
              "0 = 总是先飞到最小助跑处 (约 3 m) 再起跑 —— 要从按 T 的位置直接起跑, 设成 ≥ 那里离环的距离"),
    dict(key="dash_acc", tasks=["gate"], section="dash", adv=True, type="float", unit="m/s²", label="冲刺加速度",
         group="穿环", min=0.5, max=4.0, help="加速段加速度 (2.0 ≈ 前倾 11.5°)"),
    dict(key="brake_acc", tasks=["gate"], section="dash", adv=True, type="float", unit="m/s²", label="制动减速度",
         group="穿环", min=0.5, max=4.0, help="刹车段减速度 (2.5 ≈ 后仰 14.3°)"),
    dict(key="t_lag", tasks=["gate"], section="dash", adv=True, type="float", unit="s", label="控制滞后",
         group="穿环", min=0.0, max=1.0, help="只用于估计撞纸速度; T2 实测后替换"),
    dict(key="e_along", tasks=["gate"], section="dash", adv=True, type="float", unit="m", label="沿法向误差预算",
         group="穿环", min=0.05, max=1.0, help="纸面位置估计最多差多少; 刹停窗口半宽必须 ≥ 它"),
    dict(key="v_tear_min", tasks=["gate"], section="dash", adv=True, type="float", unit="m/s", label="撕纸最低速度",
         group="穿环", min=0.3, max=4.0, help="撕纸测试测到的最低速度 × 2; 最坏撞纸速度低于它 → 降不了速就放弃"),
    dict(key="entry_ang_max", tasks=["gate"], section="dash", adv=True, type="float", unit="°", label="进入偏角上限",
         group="穿环", min=0.0, max=40.0, help="进入方向和环法向的最大夹角"),
    dict(key="d_straight", tasks=["gate"], section="dash", adv=True, type="float", unit="m", label="稳定直线段",
         group="穿环", min=0.0, max=5.0, help="加速完到纸面之间至少留多少匀速直线"),

]

# 任务模式旋钮 → C.MISSION_MODE。2026-11-06 起来自 vb09/flight/mode_spec.py (不再手写)
MODE_NAMES = dict(_ms.LABEL_TO_MODE)
# 目标类型旋钮 → C.TARGET_KIND (registry 的键)。2026-11-05: 以前档案里设不了 (set. 只认数值 / 开关)
TARGET_NAMES = {"环": "ring", "红点": "reddot", "窗户": "window"}

# 穿环旋钮 → 参数 (一对一)
GATE_KNOB_PARAM = {
    "dash_v": "DASH_V", "d_back": "D_BACK", "d_rear": "D_REAR", "d_side": "D_SIDE",
    "l_f": "L_F", "l_r": "L_R", "w_half": "W_HALF", "dash_acc": "DASH_ACC",
    "brake_acc": "BRAKE_ACC", "t_lag": "T_LAG", "e_along": "E_ALONG",
    "v_tear_min": "V_TEAR_MIN", "entry_ang_max": "ENTRY_ANG_MAX", "d_straight": "D_STRAIGHT",
    "run_max": "D_RUN_MAX",
    "pass_run": "PASS_RUN", "back_margin": "M_BACK", "brake_over": "BRAKE_OVER_T",
    "dock_dist": "GATE_DOCK_D_STOP", "dock_hold": "GATE_DOCK_HOLD_S", "repo_v": "GATE_REPO_V",
    "vscan": "GATE_VSCAN_DZ",
    "refine_dy": "GATE_REFINE_DY", "appr_k": "GATE_APPR_K", "relock_cm": "GATE_RELOCK_CM",
}

def knob_section(k):
    return (_c.KNOB_INDEX.get(k) or {}).get("section")


def knob_activity(knobs, sets, g):
    """(模式键, 当前模式不用的旋钮键集合)。模式按 mode 旋钮 + set.GATE_SHADOW (旧写法, 优先) 定,
    和 config.derive() 的规则一致。"""
    shadow = sets.get("GATE_SHADOW", g.get("GATE_SHADOW", False))
    mode = _ms.mode_of(knobs.get("mode"), bool(shadow), g.get("MISSION_MODE", _ms.DEFAULT_MODE))
    act = _ms.sections(mode)
    inactive = {k for k in knobs if knob_section(k) and knob_section(k) not in act}
    return mode, inactive


def drop_inactive_bad(knobs, inactive):
    """不用的旋钮里越界 / 选项不对的: 不写进参数 (保持代码默认值), 只提示。返回 (留下的 knobs, 提示)。
    在范围内的照常写进参数 (site_config 里看得到), 当前模式的步骤不读它们 (mode_isolation_check 保证)。"""
    if not inactive:
        return knobs, []
    out, bad = dict(knobs), []
    for k in sorted(inactive):
        e, _ = _c.validate_knobs({k: knobs[k]})
        if e:
            out.pop(k)
            bad.append(e[0])
    W = []
    labels = "、".join(_c.KNOB_INDEX[k]["label"] for k in sorted(inactive))
    W.append("另有 %d 项当前模式不用的设置 (已保留在档案里, 这一趟不生效): %s" % (len(inactive), labels))
    if bad:
        W.append("其中越界的没有写进参数 (按代码默认值): " + "; ".join(bad))
    return out, W


# 穿环 (stage12) 才有的安全项, 只在 _check_gate 里查
GATE_SAFETY_RULES = [
    ("GATE_DASH_TILT_DEG", "range", (30.0, 50.0), "FATAL",
     "冲刺段 (按 G 后到刹停悬停) 的停桨倾角。急刹 + 撞纸有短时大倾角; 低于 30° 比平时还紧, "
     "高于 50° 已接近翻机才停"),
    ("GATE_DASH_TILT_CONFIRM_S", "range", (0.15, 0.50), "FATAL", "冲刺段停桨去抖时间"),
]


# =============================================================================
# 旋钮 → 参数覆盖
# =============================================================================
def _build_gate_overrides(knobs, view):
    """穿环的旋钮 → 参数。"""
    ov, rep, warns = {}, [], []

    def cur(k):
        if k in ov:
            return ov[k]
        if k in view:
            return view[k]
        return _c._STANDALONE_DEFAULTS.get(k)

    tk = knobs.get("takeoff_h")
    if tk is not None:
        ov["TAKEOFF_HEIGHT"] = tk
        if _c.HeightConfig.from_knobs(knobs).active:
            rep.append("起飞高度 %.2f m" % tk)
        else:
            ov["TAKEOFF_TIMEOUT"] = max(10.0, math.ceil(tk / 0.5) + 5.0)
            rep.append("起飞高度 %.2f m (超时 %.0f s)" % (tk, ov["TAKEOFF_TIMEOUT"]))

    zlo, zhi = knobs.get("z_low"), knobs.get("z_high")
    if zlo is not None and zhi is not None:
        ov["GATE_Z_MIN_DZ"], ov["GATE_Z_MAX_DZ"] = zlo, zhi
        top = max(zhi, cur("TAKEOFF_HEIGHT"))
        ov["MAX_HEIGHT"] = top + 1.0
        rep.append("瞄点高度带 [%.2f, %.2f] m / 安全硬顶 %.2f m" % (zlo, zhi, top + 1.0))
    elif tk is not None and tk + 1.0 > cur("MAX_HEIGHT"):
        ov["MAX_HEIGHT"] = tk + 1.0
        rep.append("起飞高度高于原硬顶 → 抬高 MAX_HEIGHT")
    height_cfg = _c.HeightConfig.from_knobs(knobs)
    if "MAX_HEIGHT" in ov or height_cfg.laser_landing:
        max_h = cur("MAX_HEIGHT")
        dsp = cur("DESCEND_SPEED")
        need_t = max(45.0, math.ceil(max_h / dsp * 2) + 5.0)
        if height_cfg.laser_landing and height_cfg.agl_vz_max > 0:
            need_t = max(need_t, math.ceil(max_h / height_cfg.agl_vz_max) + 10.0)
        if "MAX_HEIGHT" in ov or need_t > (cur("DESCEND_TIMEOUT") or 45.0):
            ov["DESCEND_TIMEOUT"] = need_t

    r = knobs.get("xy_radius")
    if r is not None:
        ov["GATE_XY_MAX"] = r
        margin = min(2.0, max(0.5, 0.15 * r))
        ov["ENVELOPE_MARGIN"] = margin
        rep.append("水平范围 %.2f m (起跑点/制动终点都要在内) / 硬围栏 %.2f m" % (r, r + margin))

    given = [(k, GATE_KNOB_PARAM[k]) for k in GATE_KNOB_PARAM if knobs.get(k) is not None]
    for k, pname in given:
        ov[pname] = knobs[k]
    if given:
        rep.append("穿环: " + "  ".join("%s=%s" % (pn, _c._fmt(knobs[k])) for k, pn in given))
    if knobs.get("dock_follow") is not None:
        ov["GATE_DOCK_FOLLOW"] = knobs["dock_follow"] == "跟随红点"
    if knobs.get("allow_slow") is not None:
        ov["GATE_SLOW_POLICY"] = {"否": 0, "确认": 1, "是": 2}[knobs["allow_slow"]]
        rep.append("场地不够时降速: %s" % knobs["allow_slow"])
    tg = knobs.get("target")
    if tg is not None:
        ov["TARGET_KIND"] = TARGET_NAMES[tg]
        rep.append("窗户使用 gcs_gate.py --target window --mode 2 和 SSH 的 --window-live 专用入口" if tg == "窗户" else "目标类型: %s (TARGET_KIND = %s; 桥要 run_vision.py --target %s)"
                   % (tg, TARGET_NAMES[tg], TARGET_NAMES[tg]))
    # ★2026-10-30 任务模式。影子同时置 GATE_SHADOW (识别接受 sim 帧 / 摘要 / 网页开关都按它)
    md = knobs.get("mode")
    if md is not None:
        ov["MISSION_MODE"] = MODE_NAMES[md]
        if md == "影子":
            ov["GATE_SHADOW"] = True
        rep.append("任务模式: %s" % md)
        if md == "冲刺" and view.get("GATE_SHADOW"):
            warns.append("mode = 冲刺, 但 set.GATE_SHADOW = True —— 两个说法矛盾, 按 影子 飞 (不冲刺)。"
                         "要冲刺就删掉 GATE_SHADOW 那一行")
        if md == "停靠" and view.get("GATE_SHADOW"):
            warns.append("mode = 停靠, 但 set.GATE_SHADOW = True —— 两个说法矛盾, 按 影子 飞 (不停靠)。"
                         "要停靠就删掉 GATE_SHADOW 那一行")
    elif view.get("GATE_SHADOW"):
        warns.append("GATE_SHADOW = True 是旧写法, 现在等同于 mode = 影子 (档案里建议改写成 mode = 影子)")
    if "DASH_V" in ov and ov["DASH_V"] < cur("DASH_V_MIN"):
        ov["DASH_V_MIN"] = ov["DASH_V"]          # 冲刺速度本身比降速下限还低: 不降速
    act = _ms.sections(_ms.mode_of(knobs.get("mode"), bool(view.get("GATE_SHADOW")),
                                   view.get("MISSION_MODE", _ms.DEFAULT_MODE)))
    miss = [k for k in ("d_back", "d_rear", "d_side", "l_f", "l_r", "w_half")
            if knobs.get(k) is None and knob_section(k) in act]      # 只催当前模式要用的现场量
    if miss:
        warns.append("档案没给 %s —— 用的是代码默认值 (%s)。这些是**现场/实测量**, 请在档案里填写"
                     % ("、".join(_c.KNOB_INDEX[k]["label"] for k in miss),
                        ", ".join("%s=%s" % (GATE_KNOB_PARAM[k], _c._fmt(cur(GATE_KNOB_PARAM[k])))
                                  for k in miss)))

    sc = knobs.get("scene")
    if sc in _c.SCENE_TABLE:
        for k, v in _c.SCENE_TABLE[sc].items():
            ov[k] = v
        rep.append("场景 %s (%s)" % (sc, ", ".join(
            "%s=%g" % kv for kv in sorted(_c.SCENE_TABLE[sc].items()))))
    if knobs.get("static_tilt_max") is not None:
        ov["STATIC_TILT_MAX_DEG"] = knobs["static_tilt_max"]
        rep.append("起飞前静置倾角容忍 %.1f°" % knobs["static_tilt_max"])
    if knobs.get("static_xy_std") is not None:
        ov["STATIC_XY_STD_MAX"] = knobs["static_xy_std"] / 100.0
        rep.append("起飞前水平波动容忍 %.1f cm" % knobs["static_xy_std"])
    if knobs.get("static_z_std") is not None:
        ov["STATIC_Z_STD_MAX"] = knobs["static_z_std"] / 100.0
        rep.append("起飞前高度波动容忍 %.1f cm" % knobs["static_z_std"])
    return ov, rep, warns


def _gate_preview(g):
    """穿环的静态派生量 (gate_plan.static_preview)。gate_plan.py 不在 → 抛 ImportError。"""
    import gate_plan
    return gate_plan.static_preview(gate_plan.params_from_globals(g)), gate_plan


def _check_dash(g, E, W):
    """区 dash / dash_site / body: 冲刺规划放不放得下、速度包络、倾角 (原 _check_gate 的冲刺部分, 原样搬来)。"""
    get = g.get
    # ---------------- 冲刺 ----------------
    v, vmin = g["DASH_V"], g["DASH_V_MIN"]
    if vmin > v + 1e-9:
        E.append("DASH_V_MIN=%.2f > DASH_V=%.2f" % (vmin, v))
    if g["V_TEAR_MIN"] > vmin + 1e-9:
        W.append("撕纸最低速度 %.2f > 降速下限 %.2f: 场地逼得降速时会先因为撞纸速度不够而放弃"
                 % (g["V_TEAR_MIN"], vmin))
    if g.get("M_BACK", 0.3) < 0.1:
        E.append("环后墙余量 M_BACK=%.2f m < 0.1 m" % g["M_BACK"])
    tilt_plan = math.degrees(math.atan(max(g["DASH_ACC"], g["BRAKE_ACC"]) / 9.81))
    if tilt_plan > g["MAX_TILT_DEG"] - 10.0:
        E.append("规划倾角 %.1f° (加/减速度 %.1f m/s²) 离停桨线 %.0f° 不到 10°"
                 % (tilt_plan, max(g["DASH_ACC"], g["BRAKE_ACC"]), g["MAX_TILT_DEG"]))
    if get("D_RUN_MAX", 0) > get("GATE_D_MAX", 99) - 1.0:
        W.append("最远起跑距离 %.1f m 离识别上限 %.1f m 不到 1 m: 起跑点上锁定会很难收敛"
                 % (g["D_RUN_MAX"], g["GATE_D_MAX"]))
    if g["D_ALIGN_MIN"] < 2.4:
        W.append("D_ALIGN_MIN=%.2f < 2.4: 起跑点离环太近时识别相机看不到整个环, 锁定会用残缺的环"
                 % g["D_ALIGN_MIN"])
    try:
        pv, gp = _gate_preview(g)
    except ImportError:
        E.append("找不到 gate_plan.py —— 放到飞行脚本同目录")
        pv, gp = None, None
    if pv is not None:
        if gp.r_safe(gp.params_from_globals(g)) <= 0.0:
            E.append("半宽 %.2f m: 机体放不进内环 (内半径 %.2f, 留 %.2f 余量)"
                     % (g["W_HALF"], g["R_IN"], g["AIM_MARGIN"]))
        # ★2026-10-21 刹车点 = 机头过纸 PASS_RUN 之后 (+滞后补偿)。环后空间决定能冲多快
        gpp = gp.params_from_globals(g)
        vmin_need = gp.dash_stop(g["DASH_V_MIN"], gpp)["d_back_need"]
        pol = int(get("GATE_SLOW_POLICY", 1))
        slow_ok = pol >= 1
        if pv.get("v_room") is None:
            E.append("环后空间 D_BACK=%.2f m 不够: 过纸冲刺 %.2f m + 刹车超调, 降到 %.2f m/s 也要 ≥ %.2f m "
                     "—— 加大环后空间, 或减小 pass_run (过纸冲刺) / back_margin (环后墙余量)"
                     % (g["D_BACK"], g["PASS_RUN"], g["DASH_V_MIN"], vmin_need))
        elif pv["v_room"] < g["DASH_V"] - 1e-9:
            msg = ("环后空间 D_BACK=%.2f m 只够冲 %.2f m/s, 设定 %.2f。按设定速度冲需要 D_BACK ≥ %.2f m"
                   % (g["D_BACK"], pv["v_room"], g["DASH_V"], pv["d_back_need"]))
            if pol == 2:
                W.append(msg + " (allow_slow = 是: 起飞后会自动降到 %.2f)" % pv["v_room"])
            elif pol == 1:
                W.append(msg + " (allow_slow = 确认: 起飞后降到 %.2f, 冲刺前要按 Y 确认)" % pv["v_room"])
            else:
                E.append(msg + " —— 不允许降速 (allow_slow = 否): 把 dash_v 改成 %.2f, "
                               "或加大环后空间, 或 allow_slow = 确认" % pv["v_room"])
        ps = gp.pass_short(gpp)
        if ps:
            W.append(ps)
        vo = get("GATE_VIRTUAL_OFFSET") or 0
        if vo > 0:
            vv = gp.dash_v_room(gpp, d_back=vo)
            if vv is None:
                E.append("虚拟环偏移 %.2f m (真纸面当墙) 放不下冲刺: 降到 %.2f m/s 也要偏移 ≥ %.2f m"
                         % (vo, g["DASH_V_MIN"], vmin_need))
            else:
                if vv >= g["DASH_V"] - 1e-9:
                    W.append("虚拟环偏移 %.2f m 够按 %.2f m/s 冲" % (vo, g["DASH_V"]))
                elif slow_ok:
                    W.append("虚拟环偏移 %.2f m 只够冲 %.2f m/s (会降速%s)"
                             % (vo, vv, ", 冲刺前按 Y 确认" if pol == 1 else ""))
                else:
                    E.append("虚拟环偏移 %.2f m 只够冲 %.2f m/s, 设定 %.2f 且不允许自动降速 —— "
                             "加大偏移, 或 dash_v 改成 %.2f" % (vo, vv, g["DASH_V"], vv))
        if pv.get("error"):
            E.append("%s轨迹放不下: %s" % ("冲刺", pv["error"]))
        elif pv["v_hit_worst"] < g["V_TEAR_MIN"] - 1e-3:     # 滞后模型渐近到 v, 留数值余量
            W.append("正对进入时最坏撞纸速度 %.2f < 撕纸下限 %.2f m/s —— 起飞后的规划会拒绝"
                     % (pv["v_hit_worst"], g["V_TEAR_MIN"]))
    pe = get("PHASE_ENVELOPE")
    if not _ms.fast_v_params(get("MISSION_MODE", _ms.DEFAULT_MODE)):
        pass                        # 这个模式不冲 (影子): 速度包络按摆位速度定 (config.derive), 不查冲刺速度
    elif isinstance(pe, dict) and "gate" in pe:
        if pe["gate"][1] < 1.7 * v:
            E.append("gate 速度包络 %.2f m/s < 1.7×%s速度 %.2f m/s：一%s就会触发缓降"
                     % (pe["gate"][1], "冲刺", 1.7 * v, "冲刺"))
    elif isinstance(pe, dict):
        E.append("PHASE_ENVELOPE 里没有 gate —— 冲刺会落到默认包络 (1 m/s) 一冲就缓降")



REDDOT_DOCK_D_MIN = 0.8        # 红点最小停靠距离 (m); 环仍按 -REPO_X_MAX + 0.3 (= 1.8 m)


def _check_dock(g, E, W):
    """区 dock: 停靠距离 (原 _check_gate 的停靠部分)。"""
    get = g.get
    dd = get("GATE_DOCK_D_STOP") or 0.0
    if get("GATE_DOCK_FOLLOW"):
        if not _tracked(g):
            E.append("跟随红点需要将目标类型设为红点，或将停靠后动作改为定点悬停")
        if get("GATE_REQUIRE_NORMAL"):
            E.append("跟随红点沿锁定方向平移，不提供逐帧法向，不能与 GATE_REQUIRE_NORMAL 同用")
        if not 0 < get("GATE_DOCK_FOLLOW_V", 0) <= 0.3 or not 0 < get("GATE_DOCK_FOLLOW_LOSS_S", 0) <= 5:
            E.append("停靠跟随速度需在 (0, 0.3] m/s，丢失超时需在 (0, 5] s")
        W.append("实验性跟随红点，锁定后允许三轴移动，需使用支持跟随的机载视觉桥")
    if dd < 0:
        E.append("停靠距离 GATE_DOCK_D_STOP=%.2f < 0 (0 = 自动)" % dd)
    if get("TARGET_KIND", "ring") == "reddot":
        if 0 < dd < REDDOT_DOCK_D_MIN:
            E.append("红点停靠距离 %.2f m 太近: 至少给 %.1f m" % (dd, REDDOT_DOCK_D_MIN))
    elif 0 < dd < -get("REPO_X_MAX", -1.5) + 0.3:
        E.append("停靠距离 %.2f m 太近: 摆位时要在目标前 ≥ %.1f m (REPO_X_MAX), 至少给 %.1f m"
                 % (dd, -get("REPO_X_MAX", -1.5), -get("REPO_X_MAX", -1.5) + 0.3))


def _check_scan(g, E, W):
    """区 scan: 上下扫描的高度范围和视角跨度 (按停靠距离算; 以后冲刺前扫描时按起跑距离)。"""
    get = g.get
    vs = get("GATE_VSCAN_DZ") or 0.0
    if vs < 0 or vs > 0.6:
        E.append("上下扫描 GATE_VSCAN_DZ=%.2f m 不在 [0, 0.6]" % vs)
    elif vs > 0:
        th = get("TAKEOFF_HEIGHT") or 0.0
        lo, hi = get("TELEOP_DZ_MIN") or 0.0, (get("MAX_HEIGHT") or 0.0) - 0.5
        d_eff = get("GATE_DOCK_D") or 3.0
        z_lo, z_hi = max(th - vs, lo), min(th + vs, hi)
        span = math.degrees(2.0 * math.atan2(max(z_hi - z_lo, 0.0) / 2.0, d_eff))
        W.append("停靠后上下扫描: 高度约 %.2f → %.2f m (起飞高度 %.2f ± %.2f%s), 离目标 %.2f m → 视角跨度约 %.1f° "
                 "(扫完拿到法向就按法向, 拿不到按视线)"
                 % (z_lo, z_hi, th, vs, ", 被高度带截了" if (z_lo, z_hi) != (th - vs, th + vs) else "",
                    d_eff, span))
        if span < (get("GATE_VSCAN_SPAN_DEG") or 10.0):
            W.append("上下扫描视角跨度约 %.1f° < %.0f°: 法向多半定不下来 —— 加大 vscan 或缩短停靠距离"
                     % (span, get("GATE_VSCAN_SPAN_DEG") or 10.0))


def _tracked(g):
    """档案的目标类型是不是跟踪类 (判定插件 TRACKED = True → 飞行用 MODES_TRACKED)。"""
    try:
        from vb09.perception import registry
        return bool(getattr(registry.load(registry.JUDGES, g.get("TARGET_KIND", "ring")), "TRACKED", False))
    except Exception:
        return False


def _check_track(g, E, W):
    """区 track (红点的抵近 / 持续估计): 换视角幅度在停靠 / 起跑距离处的视角跨度。只对跟踪类目标 (判定插件 TRACKED) 查。"""
    get = g.get
    if not _tracked(g):
        return
    dy = get("GATE_REFINE_DY") or 0.0
    if not (0.15 <= dy <= 0.6):
        E.append("换视角幅度 GATE_REFINE_DY=%.2f m 不在 [0.15, 0.6]" % dy)
        return
    if (get("GATE_APPR_K") or 0.0) < 0:
        E.append("抵近留余 GATE_APPR_K=%.2f < 0" % get("GATE_APPR_K"))
    mode = g.get("MISSION_MODE", _ms.DEFAULT_MODE)
    d = get("GATE_DOCK_D") or 3.0
    if _ms.uses(mode, "dash") and not _ms.uses(mode, "dock"):
        d = max((get("DASH_V") or 2.5) ** 2 / (2.0 * (get("DASH_ACC") or 2.0)) + (get("D_STRAIGHT") or 1.5),
                get("D_ALIGN_MIN") or 2.8)
    span = math.degrees(2.0 * math.atan2(dy, d))
    if span < 10.0:
        W.append("换视角幅度 ±%.2f m 在 %.1f m 处视角跨度约 %.1f° < 10°: 红点法向多半定不下来 —— 加大 refine_dy"
                 % (dy, d, span))


def _check_target(g, E, W, mode):
    """目标类型有没有判定插件; 判定插件声明的 MODES 支持表 (ok / experimental / 没写 = 不支持)。"""
    tk = g.get("TARGET_KIND", "ring")
    try:
        from vb09.perception import registry
    except ImportError:
        return
    if tk not in registry.JUDGES:
        E.append("目标类型 TARGET_KIND=%r 没有判定插件 (vb09/perception/registry.py JUDGES 里只有: %s)"
                 % (tk, ", ".join(registry.kinds(registry.JUDGES))))
        return
    sup = target_support(tk)
    if sup is None:
        return                       # 插件还没声明支持表: 不查 (旧插件)
    st, why = sup.get(mode, ("no", ""))
    lab = _ms.MODE_SPECS.get(mode, {}).get("label", mode)
    tl = {v: k for k, v in TARGET_NAMES.items()}.get(tk, tk)
    if st == "no":
        E.append("目标 %s 不支持模式 %s%s" % (tl, lab, ("：" + why) if why else ""))
    elif st == "experimental":
        W.append("目标 %s + 模式 %s 是实验性的%s" % (tl, lab, ("：" + why) if why else ""))


def target_support(kind):
    """判定插件的 MODES 表 → {模式: (状态, 说明)}; 插件没写 → None。"""
    try:
        from vb09.perception import registry
        J = registry.load(registry.JUDGES, kind)
    except Exception:
        return None
    m = getattr(J, "MODES", None)
    if not m:
        return None
    return {k: (v if isinstance(v, tuple) else (v, "")) for k, v in m.items()}


def _check_gate(g, *, protected_takeoff=False, patrol_mode=False):
    """穿环 (stage12)。场地/机体在起飞后按环的实际位置再算一次 (stage12 的 PLAN 段),
    这里只查"正对进入"时就放不下的情况, 和与飞控/安全线的配合。"""
    E, W = [], []
    get = g.get
    _c._check_safety(g, E)
    _c._check_safety(g, E, GATE_SAFETY_RULES)
    if get("GATE_DASH_TILT_DEG", 0) < get("MAX_TILT_DEG", 0):
        E.append("冲刺段停桨倾角 %.0f° 比平时 %.0f° 还小" % (g["GATE_DASH_TILT_DEG"], g["MAX_TILT_DEG"]))

    # ---------------- 高度 ----------------
    tk, top = g["TAKEOFF_HEIGHT"], g["MAX_HEIGHT"]
    zlo, zhi = g["GATE_Z_MIN_DZ"], g["GATE_Z_MAX_DZ"]
    if tk < 0.5:
        E.append("起飞高度 %.2f < 0.5：离地判定不可靠" % tk)
    if tk > top - 0.5 + 1e-9:
        E.append("起飞高度 %.2f 离安全硬顶 %.2f 太近(<0.5m)" % (tk, top))
    if not protected_takeoff and g["TAKEOFF_TIMEOUT"] < tk / 0.5 + 3.0:
        W.append("起飞超时 %.0fs 偏短(升 %.1fm 按 0.5m/s 估要 %.0fs)"
                 % (g["TAKEOFF_TIMEOUT"], tk, tk / 0.5))
    if zlo < 0.5 - 1e-9:
        E.append("瞄点高度下限 %.2f < 0.50：地效 + 桨风, 冲刺高度太低" % zlo)
    if not zlo < zhi:
        E.append("瞄点高度带 [%.2f, %.2f] 为空" % (zlo, zhi))
    if zhi > top - 0.5 + 1e-9:
        E.append("瞄点高度上限 %.2f 离安全硬顶 %.2f 太近(<0.5m)" % (zhi, top))

    # ---------------- 水平 ----------------
    hard = g["GATE_XY_MAX"] + g["ENVELOPE_MARGIN"]
    base = g["BASE_DRIFT_LIM"]
    if base < 0.30:
        E.append("BASE_DRIFT_LIM=%.2f < 0.30：正常悬停漂移就会触发缓降" % base)
    if base + 0.40 > hard + 1e-9:
        E.append("起降阶段水平限制(最大 %.2f m)比水平硬围栏 %.2f m 还大" % (base + 0.40, hard))

    # ---------------- 按区 (2026-11-06) ----------------
    # 模式用到哪些区由它的步骤决定 (vb09/flight/mode_spec.py); 只查这些区。别的区的参数不读 (mode_isolation_check)
    mode = get("MISSION_MODE", _ms.DEFAULT_MODE)
    act = _ms.sections(mode)
    for sec, fn in SECTION_CHECKS:
        if sec in act:
            fn(g, E, W)

    # ---------------- 目标类型 / 目标 × 模式 ----------------
    _check_target(g, E, W, mode)

    # ---------------- 开关 ----------------
    if get("GATE_ALLOW_SIM_DRIVE"):
        W.append("GATE_ALLOW_SIM_DRIVE=True —— 标了 sim 的识别结果也能驱动冲刺！只在台架测试时用")
    if get("GATE_SHADOW"):
        W.append("GATE_SHADOW=True: 影子模式 —— 识别、锁定、规划照做, 不摆位、不冲刺; 做完回手动段 (可换位置再 T), J 正常降落 / L 紧急降落")
    elif mode == "dock":
        dd = get("GATE_DOCK_D_STOP") or 0.0
        prefix = "巡逻确认后进入停靠模式" if patrol_mode else "停靠模式 (mode = 停靠)"
        action = "跟随红点" if get("GATE_DOCK_FOLLOW") else "悬停"
        W.append("%s: 识别 → 飞到目标前 %.2f m%s 停住对正 → %s %.0f s 记录检测 → 回手动段; 不冲刺"
                 % (prefix, get("GATE_DOCK_D") or 0.0, "" if dd > 0 else " (自动)", action, get("GATE_DOCK_HOLD_S") or 0.0))
    vs = get("GATE_VSCAN_DZ") or 0.0
    if vs > 0 and "scan" not in act:
        W.append("上下扫描 vscan=%.2f m: 当前模式 (%s) 没有扫描这一步, 这一趟用不到" % (vs, _ms.MODE_SPECS.get(mode, {}).get("label", mode)))
    if "dash" in act:
        if (get("GATE_VIRTUAL_OFFSET") or 0) > 0:
            W.append("虚拟环 GATE_VIRTUAL_OFFSET=%.2f m: 真冲刺, 停在纸前 (T3 测试)"
                     % g["GATE_VIRTUAL_OFFSET"])
        if not get("GATE_CONFIRM_DASH", True):
            W.append("GATE_CONFIRM_DASH=False: 锁定后不等按 G, 直接冲刺")

    # ---------------- 时间 / 频率 ----------------
    need_d = (top - g["DESCEND_Z_TARGET_DZ"]) / g["DESCEND_SPEED"] * 1.2 + 3
    if g["DESCEND_TIMEOUT"] < need_d:
        W.append("降落超时 %.0fs < 从硬顶降下来约需 %.0fs：超时会直接切 AUTO.LAND"
                 % (g["DESCEND_TIMEOUT"], need_d))
    if g["SP_PUB_HZ"] <= 2:
        E.append("SP_PUB_HZ=%s ≤ 2：PX4 会退出 OFFBOARD" % g["SP_PUB_HZ"])
    return E, W


def _derived_gate(g):
    """穿环的 derived (INTERFACE_gate.md §4)。停靠跟踪专用的字段一律不给 (null)。"""
    pe = g.get("PHASE_ENVELOPE") or {}
    try:
        pv, gp = _gate_preview(g)
    except ImportError:
        pv = {}
    gate = {"r_in": g["R_IN"], "r_out": g.get("R_OUT", 0.8), "dot_d": g.get("DOT_D", 0.11)}
    gate.update(pv)
    env_v = (pe.get("gate") or [None, None])[1]
    chain = [["DASH_V", g["DASH_V"]]]
    if env_v:
        chain.append(["gate 速度硬限 ÷1.7", env_v / 1.7])
    lo, hi = g["GATE_Z_MIN_DZ"], g["GATE_Z_MAX_DZ"]
    return {
        "task": "gate",
        "z_band": [lo, hi],
        "z_clamp": [lo, hi],
        "teleop_dz": None,
        "max_height": g["MAX_HEIGHT"],
        "takeoff_height": g["TAKEOFF_HEIGHT"],
        "xy_soft": g["GATE_XY_MAX"],
        "xy_hard": g["GATE_XY_MAX"] + g["ENVELOPE_MARGIN"],
        "base_drift": g["BASE_DRIFT_LIM"],
        "standoff_shell": None, "detect_range": None, "entry_dist": None,
        "approach_band": None, "leash": None,
        "phase_envelope": {k: list(v) for k, v in pe.items()},
        "timeouts": {k: g[k] for k in ("TAKEOFF_TIMEOUT", "DESCEND_TIMEOUT")
                     if k in g},
        "speeds": {k: g[k] for k in ("DASH_V", "DASH_ACC", "BRAKE_ACC", "GATE_REPO_V",
                                     "DESCEND_SPEED") if k in g},
        "safety": {p: g.get(p) for p, _, _, _, _ in _c.SAFETY_RULES + GATE_SAFETY_RULES},
        "switches": {k: g.get(k) for k in ("GATE_SHADOW", "GATE_ALLOW_SIM_DRIVE",
                                           "GATE_CONFIRM_DASH", "GATE_VIRTUAL_OFFSET",
                                           "GATE_REQUIRE_NORMAL", "GATE_MANUAL_START",
                                           "GATE_ABORT_TO_MANUAL",
                                           "GATE_SLOW_POLICY")},
        "site": {k: g.get(k) for k in ("D_BACK", "D_REAR", "D_SIDE", "L_F", "L_R", "W_HALF",
                                       "D_RUN_MAX", "PASS_RUN", "M_BACK")},
        "gate": gate,
        "speed_chain": chain,
        # 2026-11-06 模式 (网页按它选预览 / 开关标签; dry-run 按它选核对表)
        "mode": _mode_info(g),
        "dock": _dock_info(g) if "dock" in _ms.sections(g.get("MISSION_MODE", _ms.DEFAULT_MODE)) else None,
    }


def _mode_info(g):
    m = g.get("MISSION_MODE", _ms.DEFAULT_MODE)
    spec = _ms.MODE_SPECS.get(m, {})
    tk = g.get("TARGET_KIND", "ring")
    sup = (target_support(tk) or {}).get(m)
    return {"key": m, "label": spec.get("label", m), "drives": bool(spec.get("drives")),
            "preview": spec.get("preview", "dash"), "sections": sorted(_ms.sections(m)),
            "target": tk, "support": list(sup) if sup else None}


def _dock_info(g):
    """停靠模式的派生量 (网页停靠核对表 / dry-run)。"""
    d = g.get("GATE_DOCK_D") or 0.0
    vs = g.get("GATE_VSCAN_DZ") or 0.0
    th = g.get("TAKEOFF_HEIGHT") or 0.0
    lo, hi = g.get("TELEOP_DZ_MIN") or 0.0, (g.get("MAX_HEIGHT") or 0.0) - 0.5
    out = {"d": d, "d_auto": not (g.get("GATE_DOCK_D_STOP") or 0) > 0, "hold": g.get("GATE_DOCK_HOLD_S"),
           "xy_soft": g.get("GATE_XY_MAX"), "vscan": vs}
    if g.get("GATE_DOCK_FOLLOW"):
        out.update(follow=True, follow_v=min(g["GATE_DOCK_FOLLOW_V"], g["GATE_REPO_V"]),
                   follow_loss_s=g["GATE_DOCK_FOLLOW_LOSS_S"])
    if vs > 0 and "scan" in _ms.sections(g.get("MISSION_MODE", _ms.DEFAULT_MODE)):
        z_lo, z_hi = max(th - vs, lo), min(th + vs, hi)
        out.update(z_scan=[z_lo, z_hi],
                   span_deg=math.degrees(2.0 * math.atan2(max(z_hi - z_lo, 0.0) / 2.0, d or 1.0)),
                   span_min=g.get("GATE_VSCAN_SPAN_DEG") or 10.0)
    return out


def _start_line(gt):
    """起跑点说明。run_max ≤ 最小助跑 (比如 0) 时不是"动态", 而是总会飞到离环最小助跑处。"""
    lo, hi = gt["d_align"], gt.get("d_run_max", gt["d_align"])
    if hi <= lo + 1e-6:
        return ("起跑点        固定: 按 T 后总会飞到离环 %.2f m 处起跑 (run_max ≤ 最小助跑; "
                "想就地起跑把 run_max 设成 ≥ 起飞点离环的距离)" % lo)
    return "起跑点        动态: 离环 [%.2f, %.2f] m 就地起跑, 近了后退 / 远了前进" % (lo, hi)


def _gate_lines(g, d, localization=None):
    """穿环包络核对表 (dry-run 文本 / site_config.txt 共用)。"""
    gt = d.get("gate") or {}
    pe = d.get("phase_envelope") or {}
    L = []
    mi = d.get("mode") or {}
    act = set(mi.get("sections") or _ms.SECTIONS)
    route = d.get("patrol")
    if route:
        next_key = route.get("next_mode") or mi.get("key") or "dock"
        next_label = (_ms.MODE_SPECS.get(next_key) or {}).get("label", next_key)
        L.append(f"模式          红点搜索巡逻，确认后直接进入{next_label}模式")
        L.append(f"扫描          转速 {route['turn_rate_deg_s']:g} °/s  默认停留 {route['dwell_s']:g} s  "
                 f"确认时限 {route['review_timeout_s']:g} s")
    elif mi:
        L.append("模式          %s —— %s" % (mi.get("label"), _ms.MODE_SPECS.get(mi.get("key"), {}).get("desc", "")))
    else:
        L.append("任务          穿环 (模式见下面 开关 / 档案 mode)")
    L.append("高度          瞄点带 [%.2f, %.2f] m   起飞 %.2f m   安全硬顶 %.2f m"
             % (d["z_band"][0], d["z_band"][1], d["takeoff_height"], d["max_height"]))
    L.append("水平          范围 %.2f m / 硬围栏 %.2f m / 起降漂移 %.2f m"
             % (d["xy_soft"], d["xy_hard"], d["base_drift"]))
    st = d.get("site") or {}
    if "dash_site" in act:
        L.append("场地          环后 %.2f m  起飞点后方 %.2f m  两侧 %.2f m"
                 % (st.get("D_BACK"), st.get("D_REAR"), st.get("D_SIDE")))
    if "body" in act:
        L.append("机体          机头 %.2f m  机尾 %.2f m  半宽 %.2f m  → 瞄点离环心 ≤ %.2f m"
                 % (st.get("L_F"), st.get("L_R"), st.get("W_HALF"), gt.get("r_safe", float("nan"))))
    dk = d.get("dock")
    if dk and dk.get("follow"):
        L.append("停靠跟随      目标前 %.2f m  跟随 %.0f s  指令 ≤ %.2f m/s  丢失 %.1f s 退出"
                 % (dk["d"], dk["hold"], dk["follow_v"], dk["follow_loss_s"]))
    elif dk and not route:
        L.append("停靠          目标前 %.2f m%s  悬停 %.0f s" % (dk["d"], " (自动)" if dk.get("d_auto") else "",
                                                        dk.get("hold") or 0.0))
        if dk.get("z_scan"):
            L.append("上下扫描      高度 %.2f → %.2f m  视角跨度约 %.1f° (要求 ≥ %.0f°)"
                     % (dk["z_scan"][0], dk["z_scan"][1], dk["span_deg"], dk["span_min"]))
    if "s_brake" in gt and "dash" in act:
        vp = gt.get("v_plan", gt["dash_v"])
        L.append("冲刺(正对)    %.2f m/s%s  加 %.1f / 减 %.1f m/s²  助跑 %.2f m  用时 %.2f s"
                 % (vp, ("" if abs(vp - gt["dash_v"]) < 1e-9 else
                         " (环后空间限速, 设定 %.2f)" % gt["dash_v"]),
                    gt["dash_acc"], gt["brake_acc"], gt["d_align"], gt["t_dash"]))
        L.append("过纸冲刺      机头碰纸后再冲 %.2f m 才刹车 (滞后补偿 %.2f m)  刹车起点 s=%+.2f  停止 s=%+.2f"
                 % (gt["pass_run"], gt["pass_lag"], gt["s_brake"], gt["overshoot"]))
        L.append("环后墙        含刹车超调 %.2f m 后机头离墙 %.2f m (要求 ≥ %.2f, 再富余 %.2f)   按 %.2f m/s 冲要 D_BACK ≥ %.2f m"
                 % (gt.get("brake_over", 0.0), gt["back_margin"] + gt["tol"], gt["back_margin"], gt["tol"],
                    gt["dash_v"], gt["d_back_need"]))
        L.append("降速          %s" % {0: "否: 场地放不下设定速度时规划失败、回手动段",
                                       1: "确认: 场地放不下时降到能飞的速度, 冲刺前要按 Y",
                                       2: "是: 场地放不下时自动降速 (会告警)"}.get(gt.get("slow_policy", 1), "?")
                 + "   (起飞前 preflight 会用地面看到的环先算一遍)")
        L.append(_start_line(gt))
    if "gate" in pe:
        L.append("阶段包络      gate %.2f m / %.2f m/s" % tuple(pe["gate"]))
    s = d["safety"]
    visual = ("融合定位保护，只有 MAV_ODOM_LP=1 时另查视觉断供 %.2fs"
              if localization == "micovio" else "视觉断供 %.2fs 后缓降")
    L.append("安全          倾角停桨 %.0f°  去抖 %.2fs  (冲刺段 %s° / %ss)  %s"
             % (s["MAX_TILT_DEG"], s["FATAL_CONFIRM_S"], _c._fmt(s.get("GATE_DASH_TILT_DEG")),
                _c._fmt(s.get("GATE_DASH_TILT_CONFIRM_S")), visual % s["VISION_LOST_LAND_S"]))
    sw = d["switches"]
    if "dash" in act:
        L.append("开关          影子 %s  假数据驱动 %s  冲刺前按 G %s  虚拟环 %s m  必须有法向 %s"
                 % (sw.get("GATE_SHADOW"), sw.get("GATE_ALLOW_SIM_DRIVE"), sw.get("GATE_CONFIRM_DASH"),
                    sw.get("GATE_VIRTUAL_OFFSET"), sw.get("GATE_REQUIRE_NORMAL")))
    else:                       # 不冲刺的模式: 冲刺开关 (按 G / 虚拟环) 用不到, 不列
        L.append("开关          假数据驱动 %s  必须有法向 %s"
                 % (sw.get("GATE_ALLOW_SIM_DRIVE"), sw.get("GATE_REQUIRE_NORMAL")))
    L.append("              手动段起步 %s  放弃后回手动段 %s"
             % (sw.get("GATE_MANUAL_START"), sw.get("GATE_ABORT_TO_MANUAL")))
    hc = d.get("height_protection")
    if hc:
        lo_s = "%.2f m" % hc["agl_min_m"] if hc.get("agl_min_enable") == "启用" else "关"
        hi_s = "%.2f m" % hc["agl_max_m"] if hc.get("agl_max_enable") == "启用" else "关"
        L.append("离地保护      模式 %s  下限 %s  上限 %s  起飞 %s  降落 %s"
                 % (hc.get("agl_mode"), lo_s, hi_s, hc.get("agl_takeoff"), hc.get("agl_landing")))
    vz_max = d["speeds"].get("TAKEOFF_VZ_MAX")
    if vz_max is not None:
        L.append("起飞爬升限速  %.2f m/s" % vz_max)
    timeouts = d["timeouts"]
    if "TAKEOFF_TOTAL_TIMEOUT" in timeouts:
        L.append("起飞总时限    %.1f s（从开始执行起飞到达到目标高度）" % timeouts["TAKEOFF_TOTAL_TIMEOUT"])
        if vz_max is not None:
            t_base = timeouts["TAKEOFF_TIMEOUT"]
            t_total = timeouts["TAKEOFF_TOTAL_TIMEOUT"]
            base_wait = max(t_base, 0.5 * t_total) if (t_base >= 10.0 and t_total > t_base) else t_base
            wait_limit = min(base_wait, t_total)
            L.append("等待离地上限  %.1f s" % wait_limit)
    elif "TAKEOFF_CLIMB_TIMEOUT" in timeouts:
        L.append("起飞超时      等待离地 %.1f s  爬升 %.1f s"
                 % (timeouts["TAKEOFF_TIMEOUT"], timeouts["TAKEOFF_CLIMB_TIMEOUT"]))
    return L


def _print_envelope_gate(report, g, d):
    print("=" * 78)
    print("现场档案: %s" % report["src"])
    for l in report["lines"]:
        print("  · " + l)
    if report["applied"]:
        print("  · 实际覆盖参数 %d 个:" % len(report["applied"]))
        for k, v in report["applied"]:
            print("      %-22s = %s" % (k, _c._fmt(v)))
    print("-" * 78)
    print("生效包络核对表:")
    for l in _gate_lines(g, d, report.get("localization")):
        print("    " + l)
    if report["warnings"]:
        print("-" * 78)
        for w in report["warnings"]:
            print("  ⚠️ " + w)
    print("=" * 78)
    print("校验通过。")


def _site_config_text_gate(report, g, d, extra=None):
    L = ["# 本次飞行生效的现场配置（自动生成，复盘用）",
         "# 档案来源: %s" % report["src"], ""]
    if report["knobs"]:
        L.append("[旋钮]")
        for k in sorted(report["knobs"]):
            L.append("  %-14s = %s" % (k, report["knobs"][k]))
        L.append("")
    if report.get("sets"):
        L.append("[原始参数覆盖 (档案 set. + 命令行 --set, 后者优先)]")
        for s in report["sets"]:
            L.append("  " + s)
        L.append("")
    L.append("[推导出的参数覆盖]")
    for k, v in report["applied"]:
        L.append("  %-22s = %s" % (k, _c._fmt(v)))
    L.append("")
    L.append("[生效包络]")
    L += ["  " + x for x in _gate_lines(g, d, report.get("localization"))]
    L.append("")
    L.append("[全部生效参数]")
    for k, v in _c._params_dict(g).items():
        L.append("  %-26s = %s" % (k, _c._fmt(v)))
    if report["warnings"]:
        L.append("")
        L.append("[警告]")
        for w in report["warnings"]:
            L.append("  ⚠️ " + w)
    if extra:
        L.append("")
        L += extra
    return "\n".join(L) + "\n"


# 区 → 校验函数 (按 mode_spec.SECTIONS 顺序执行)。dash_site / body 的检查在 _check_dash 里 (它们只给冲刺规划用)
SECTION_CHECKS = [("dash", _check_dash), ("dock", _check_dock), ("scan", _check_scan), ("track", _check_track)]

from vb09.profile import core as _c  # noqa: E402  (见文件头)
