"""手持窗户面板。点击只对左图有效，右图标出当帧校正坐标对应点。"""
import math

import cv2
import numpy as np

from tools.window_seed import fpv_ui as ui

SIDE = 408
COLORS = (ui._GOLD, (220, 182, 99), (185, 127, 248), ui._GREEN)
HINTS = {
    "PATROL": ("搜索候选窗格", "Searching"),
    "BRAKE": ("请稳住机身", "Hold steady"),
    "SELECT": ("单击左图窗格内部", "Click a pane on the left"),
    "OBSERVE": ("保持同一窗格可见", "Keep pane visible"),
    "READY": ("已就绪，下一帧自动试算", "Ready for simulation"),
    "PENDING": ("等待新帧复核", "Verifying"),
    "APPROACH": ("抵近试算 · 仅手持", "Approach simulation"),
    "DOCKED": ("到位试算 · 仅手持", "Dock simulation"),
    "HOLD": ("暂停 · C 重新选窗", "Hold / C to reset"),
}


def point(x, y):
    if 0 <= x < 960 and ui._TOP <= y < ui._TOP + 540:
        return x, y - ui._TOP
    return None


def matches(state):
    """只画此次几何复核返回的视差。不能用平均深度补齐失配角点。"""
    quad, ds = state.get("quad"), state.get("disp")
    if quad is None or ds is None or len(quad) != 4 or len(ds) != 4:
        return []
    pairs = []
    for i, ((x, y), d) in enumerate(zip(quad, ds)):
        if d is not None and math.isfinite(d) and 0 < d <= x < 960 and 0 <= y < 540:
            pairs.append((i, x, y, d))
    return pairs


def _mark(image, x, y, i):
    pt = (round(x), round(y))
    cv2.circle(image, pt, 6, ui._INK, -1, cv2.LINE_AA)
    cv2.circle(image, pt, 4, COLORS[i], -1, cv2.LINE_AA)
    cv2.putText(image, str(i+1), (pt[0]+7, pt[1]-4), cv2.FONT_HERSHEY_SIMPLEX, .48, COLORS[i], 2, cv2.LINE_AA)


def render(left, right, state):
    if "long" in state:
        return _long_view(left, right, state)
    # 重用左目轮廓和测距栏。隐藏任务键、授权和离线模拟时钟的提示。
    shown = dict(state, age_ms=None)
    if state["evidence"]["source_geometry"] in ("missing", "rejected"):
        shown["plane_m"] = None
    if state["stage"] == "READY" and not state["simulate"]:
        shown["reason"] = "await_stereo_range"
    main = ui.render(left, shown)
    main[:ui._TOP] = ui._INK
    ui._label(main[:ui._TOP], (16, 24), "手持测试  /  不发控制指令", "HANDHELD  /  NO CONTROL", ui._GREEN, 17)
    stage = state["stage"]
    reviewing = stage in ("OBSERVE", "READY") and state["far"]
    title = ui._STAGES[stage], stage
    if reviewing:
        title = "远距观测", "Far review"
    elif stage == "APPROACH" and state["far"]:
        title = "远距抵近", "Far approach"
    ui._label(main[:ui._TOP], (280, 24), *title, ui._GOLD, 19)
    hint = HINTS.get(stage, ("请重新选窗", "Reset selection"))
    if reviewing and not state["simulate"]:
        hits = "%d / %d" % (state["far_hits"], state["far_required"])
        hint = ("连续同窗测距   " + hits, "Stable range   " + hits)
        if state["plane_m"] > state["far_max"]:
            hint = ("超出试算区间，仅跟踪", "Out of range / track only")
    elif stage == "READY" and not state["simulate"]:
        hint = ("等待稳定同窗测距", "Waiting for stable range")
    if stage in ("OBSERVE", "APPROACH", "PENDING") and state["evidence"]["source_geometry"] == "rejected":
        hint = ("本帧未采信，见下方原因", "Frame rejected / see below")
    if state["gap"]:
        hint = ("帧间隔超限，已清除跟踪", "Frame gap / track cleared")
    ui._label(main[:ui._TOP], (424, 24), *hint, size=17)
    ui._label(main[:ui._TOP], (727, 24), "C 重选    Esc 退出", "C reset    Esc exit", ui._MUTED, 16)
    side = np.full((len(main), SIDE, 3), (46, 35, 28), np.uint8)
    ui._label(side, (14, 24), "右目  /  校正图", "RIGHT  /  RECTIFIED", size=17)
    ui._label(side, (258, 24), "帧 %06d" % state["seq"], "#%06d" % state["seq"], ui._MUTED, 16)
    view = main[ui._TOP:ui._TOP+540]
    right_view = cv2.resize(right, (SIDE, 230), interpolation=cv2.INTER_AREA)
    pairs = matches(state)
    for i, x, y, d in pairs:
        _mark(view, x, y, i)
        _mark(right_view, (x-d)*SIDE/960, y*230/540, i)
    side[48:278] = right_view
    ui._label(side, (14, 304), "角点视差  /  %d 个匹配值" % len(pairs),
              "DISPARITY  /  %d of 4" % len(pairs), size=17)
    values = {i: d for i, _, _, d in pairs}
    for i in range(4):
        label = "%d   %s px" % (i+1, "%.2f" % values[i] if i in values else "--")
        ui._label(side, (16 + 194*(i%2), 339 + (i//2)*30), label, label, COLORS[i], 17)
    side[395:396] = ui._MUTED
    locked = state["lock_valid"]
    source = state["evidence"]["source_geometry"]
    quality = {"coarse_only": "仅粗测距", "precise": "精定位", "fit": "窗面拟合", "range": "单帧测距",
               "identity_only": "仅核对同窗", "rejected": "未采信", "missing": "暂无观测"}.get(source, source)
    ui._label(side, (14, 425), "当前观测     " + quality, "Geometry     " + source, size=17)
    ui._label(side, (14, 462), "跟踪精锁     " + ("有效" if locked else "未锁定"),
              "Lock           " + ("VALID" if locked else "OFF"), ui._GREEN if locked else ui._MUTED, 17)
    ui._label(side, (14, 499), "关联来源     " + state["via"], "Track          " + state["via"], size=17)
    plane = state["plane_m"]
    delta = "--" if plane is None or source in ("rejected", "missing") else "%+.2f m" % (plane-state["target_m"])
    ui._label(side, (14, 536), "距目标差值   " + delta, "Range - goal    " + delta, ui._GOLD, 18)
    side[565:566] = ui._MUTED
    band = "%g–%g m" % (state["near_max"], state["far_max"])
    ui._label(side, (14, 597), "7–10 m 常规试算  /  " + band + " 远距",
              "7-10 m normal  /  " + band + " far", size=16)
    if source == "rejected":
        reason = state["fit_reason"]
        label = {"slant_conflict": "窗框方向冲突", "disparity_conflict": "视差不一致",
                 "current_view_conflict": "本帧与历史不符", "few_matches": "匹配点不足",
                 "no_quad": "缺少四角", "stereo_bias": "双目测距冲突"}.get(reason, reason)
        ui._label(side, (14, 634), "复核未通过   " + label, "Rejected   " + reason, ui._RED, 16)
    else:
        ui._label(side, (14, 634), "只记录结果，机体由人移动", "Move by hand only", ui._MUTED, 16)
    return np.hstack((main, side))


_LONG_HINTS = {
    "select": ("点左图单个高分框", "Click a single box"),
    "lock": ("远距锁定 · 保持目标可见", "Locked / keep in view"),
    "weak": ("弱匹配或多框 · 等待复核", "Weak / ambiguous"),
    "coast": ("短时预测 · 不交接", "Prediction only"),
    "lost": ("跟踪丢失 · C 重选", "Lost / C to reset"),
    "steady": ("请停稳，等待同窗复核", "Hold steady for stereo"),
    "pane": ("停稳后点框内目标单格", "Click pane in box"),
    "handoff": ("已选中原格 · 等待双目测距", "Checking stereo"),
}


def _long_view(left, right, state):
    info = state["long"]
    status, box = info["status"], info["box"]
    canvas = np.full((662, 960 + SIDE, 3), ui._INK, np.uint8)
    scene = canvas[ui._TOP:ui._TOP+540, :960]
    scene[:] = left
    color = (ui._RED if status == "lost" else ui._GOLD if status in ("coast", "weak", "pane")
             else ui._GREEN)
    for b in info["high"]:
        ui._box(scene, np.rint(b).astype(int), ui._GOLD)
    if box is not None:
        ui._box(scene, np.rint(box).astype(int), color, status == "coast")
        center = tuple(np.rint(np.reshape(box, (2, 2)).mean(axis=0)).astype(int))
        cv2.drawMarker(scene, center, color, cv2.MARKER_CROSS, 14, 2)
    top = canvas[:ui._TOP, :960]
    ui._label(top, (16, 24), "手持测试  /  不发控制指令", "HANDHELD  /  NO CONTROL", ui._GREEN, 17)
    ui._label(top, (280, 24), "远距选窗" if status == "select" else "远距跟踪", "AdvTracker", ui._GOLD, 18)
    hint = _LONG_HINTS[status]
    if status == "select" and not info["high"]:
        hint = ("暂无高分框 · 请靠近再选", "No strong box yet")
    ui._label(top, (424, 24), *hint, color, 17)
    ui._label(top, (727, 24), "C 重选    Esc 退出", "C reset    Esc exit", ui._MUTED, 16)
    side = canvas[:, 960:]
    side[:] = (46, 35, 28)
    side[48:278] = cv2.resize(right, (SIDE, 230), interpolation=cv2.INTER_AREA)
    ui._label(side, (14, 24), "右目  /  等待双目交接", "RIGHT  /  Waiting for stereo", size=17)
    ui._label(side, (14, 316), "巡检组远距跟踪   AdvTracker", "Long range   AdvTracker", size=18)
    source = info["source"].upper()
    ui._label(side, (14, 361), "当前关联     " + source, "Match   " + source, color, 17)
    px = "--" if box is None else "%.1f px" % (box[2]-box[0])
    ui._label(side, (14, 405), "框宽            " + px, "Box width   " + px, size=17)
    width = "%g m" % info["width_m"]
    ui._label(side, (14, 449), "标称窗宽     " + width, "Window width   " + width, size=17)
    depth = "--" if info["approx_m"] is None else "%.1f m" % info["approx_m"]
    ui._label(side, (14, 493), "单目粗估     " + depth, "Mono estimate   " + depth, ui._GOLD, 19)
    ui._label(side, (14, 540), "窗宽和斜视角会影响估距", "Width and angle affect range", ui._MUTED, 16)
    ui._label(side, (14, 600), "双目测距与精锁尚未开始", "No stereo range or lock yet", size=16)
    foot = canvas[-74:, :960]
    ui._label(foot, (16, 20), "约 15 m 内停稳后自动复核，也可停稳按 T 尝试交接",
              "Stop within ~15 m for review or press T while still", size=17)
    ui._label(foot, (16, 52), "只交接当前唯一匹配的窗格。未得到双目复核前不试算抵近。",
              "Unique pane and fresh stereo required for approach simulation", ui._MUTED, 16)
    return canvas
