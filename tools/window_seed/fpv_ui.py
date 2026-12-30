"""本机第一人称检测窗。点击只选窗，运动确认只收终端 K。"""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from vb09.perception.window.guidance_boxes import tentative_allowed
from vb09.perception.window.pose import checked_pose
from .fpv import InspectionWorker, WindowSettings, WindowTrial
from .run_session import _manifest


_WIN = "Window inspection - SIM"
_WIDTH, _TOP, _BOTTOM = 960, 48, 74
_INK, _WHITE, _MUTED = (33, 24, 19), (247, 247, 246), (196, 181, 161)
_GOLD, _BLUE, _GREEN, _RED = (47, 205, 255), (254, 177, 61), (162, 229, 75), (100, 104, 255)
_TAKEOVER = "m wasdrfqejlx"
_STAGES = dict(PATROL="巡逻搜索", BRAKE="制动中", SELECT="等待选窗", OBSERVE="连续观测",
               READY="等待确认", PENDING="等待新帧", APPROACH="视觉抵近", DOCKED="到位保持",
               MANUAL="已接管", HOLD="暂停保持")
_HINTS = dict(PATROL="发现稳定候选后暂停", BRAKE="停稳后开放选窗",
              SELECT="点击格内 · 缺角双目找边 · V 换帧 · N 跳过", OBSERVE="请观察同窗测量结果",
              READY="回控制终端按 K + 回车确认", PENDING="复核确认后采集的同窗新帧",
              APPROACH="M 或空格接管", DOCKED="视觉悬停  ·  M 接管  ·  C 重选",
              MANUAL="模拟引导已撤销  ·  T 恢复巡逻", HOLD="C 重选  ·  N 跳过")
_REASONS = dict(target_timeout="目标超时", invalid_pose="位姿失效", ambiguous_target="同窗身份冲突",
                ambiguous_wait="同窗存疑，停住复核", recheck_once="同窗已复核 1 次，保持停止",
                recheck_timeout="同窗复核超时，需重选", await_pane="暂选，等待单格四角",
                confirmation_expired="确认过期", await_stereo_range="等待可靠双目测距",
                outside_handoff="未进入交接区间", unstable_range="测距波动大", observe_only="仅观测",
                observation_error="检测异常，详见日志", await_verification="等待再次复核",
                await_relock="停住，等待原窗精定位", relock_timeout="原窗复核超时，需重选",
                hover_correct="超出死区，低速修正",
                landmark_hold="短时保持，仅修正左右和高度",
                press_k_in_terminal="已满足交接条件", safety_distance="触及保护距离",
                short_range="距离过近", braking_margin="制动余量不足", verified="到位已复核",
                search="搜索稳定候选", stable_candidate="已发现稳定候选", click_in_camera="核对目标后点击单格窗户内部",
                await_confirmation_frame="等待确认后的新图", bad_stereo_size="双目缺帧或格式错误",
                current_fit="使用当前窗面", recent_fit="参考近期窗面", coarse_range="粗测距引导",
                signed_side="侧移减小斜视角", collect_views="积累多角度观测", recheck_fit="复核窗面",
                far_baseline="远距短侧移补充视角",
                center_selected_window="调整目标到画面中心", estimate_heading="估计窗面朝向",
                await_fresh_frame="等待新图，暂停推进", operator_takeover="已撤销模拟引导",
                lock_conflict="窗面复核冲突", plugin_unavailable="检测插件不可用")
_FIT = dict(fit="窗面拟合", collect="积累视图", no_quad="暂无四角", few_matches="匹配点不足",
            current_view_conflict="本帧不一致", slant_conflict="窗框方向冲突",
            disparity_conflict="视差不一致", stereo_line_conflict="双目边线冲突", inactive="暂停观测")


@lru_cache(maxsize=2)
def _font(size):
    try:
        from PIL import ImageFont
        for path in ("C:/Windows/Fonts/msyh.ttc", "/mnt/c/Windows/Fonts/msyh.ttc",
                     "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                     "/System/Library/Fonts/PingFang.ttc"):
            if Path(path).is_file():
                return ImageFont.truetype(path, size)
    except (ImportError, OSError):
        pass
    return None


def _label(strip, xy, cn, en, color=_WHITE, size=18):
    font = _font(size)
    if font is None:
        cv2.putText(strip, en, (xy[0], xy[1]+size//3), cv2.FONT_HERSHEY_SIMPLEX,
                    size/32., color, 1, cv2.LINE_AA)
    else:
        from PIL import Image, ImageDraw
        image = Image.fromarray(strip)
        ImageDraw.Draw(image).text(xy, cn, font=font, fill=color, anchor="lm")
        strip[:] = np.asarray(image)


def _box(img, box, color, dashed=False):
    x1, y1, x2, y2 = box
    if not dashed:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        return
    for x in range(x1, x2, 12):
        for y in (y1, y2):
            cv2.line(img, (x, y), (min(x+7, x2), y), color, 1, cv2.LINE_AA)
    for y in range(y1, y2, 12):
        for x in (x1, x2):
            cv2.line(img, (x, y), (x, min(y+7, y2)), color, 1, cv2.LINE_AA)


def _fmt(value, suffix=""):
    return "--" if value is None else "%.2f%s" % (value, suffix)


def _candidates(scene, state, scale):
    """单格实测轮廓优先，弱化框内局部和跨窗大框，序号不绑定跟踪号。"""
    panes = state.get("panes", [])
    outlines = panes + state.get("blocked_grids", [])
    for index, box in enumerate(state["boxes"]):
        if tentative_allowed(index, state["boxes"], outlines):
            _box(scene, np.rint(np.asarray(box)*scale).astype(int), _MUTED, True)
    for i, pane in enumerate(panes, 1):
        polygon = np.rint(np.asarray(pane["raw_quad"])*scale).astype(np.int32)
        cv2.polylines(scene, [polygon], True, _GOLD, 2, cv2.LINE_AA)
        x, y = polygon[0]
        x, y = min(_WIDTH-35, x+2), max(18, y-2)
        cv2.rectangle(scene, (x, y-17), (x+30, y), _INK, -1)
        cv2.putText(scene, "%02d" % i, (x+5, y-4), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, _GOLD, 1, cv2.LINE_AA)


def render(left, state):
    """始终保留整张左图，状态文字放在画面之外。检测框绝不画回原始像素。"""
    scale = _WIDTH / left.shape[1]
    h = round(left.shape[0]*scale)
    canvas = np.full((h+_TOP+_BOTTOM, _WIDTH, 3), _INK, np.uint8)
    scene = canvas[_TOP:_TOP+h]
    scene[:] = cv2.resize(left, (_WIDTH, h))
    top, foot = canvas[:_TOP], canvas[-_BOTTOM:]
    stage, reason, obs = state["stage"], state["reason"], state.get("obs") or {}
    # 当前画面的测量可能仍在传输。抵近和保持只按控制器已接收的精解显示锁定状态。
    tracking = stage in ("APPROACH", "DOCKED")
    precise = state.get("lock_valid") if tracking else obs.get("precise")
    expired = stage == "DOCKED" and not precise
    measured = state.get("raw_quad") is not None
    color = (_RED if expired or stage == "HOLD" or reason in ("ambiguous_wait", "recheck_once", "await_relock")
             or state["via"] in ("lost", "ambiguous") else
             _GREEN if precise else _BLUE if state["chosen"] or measured else _GOLD)
    if stage in ("SELECT", "BRAKE", "PATROL"):
        _candidates(scene, state, scale)
    elif state["box"] is not None:
        rect = np.rint(np.asarray(state["box"])*scale).astype(int)
        quad = state.get("quad") or state["raw_quad"]
        if quad is None:
            _box(scene, rect, color, True)
        else:
            polygon = np.rint(np.asarray(quad)*scale).astype(np.int32)
            cv2.polylines(scene, [polygon], True, color, 2, cv2.LINE_AA)
            for point in polygon:
                cv2.circle(scene, tuple(point), 4, color, -1, cv2.LINE_AA)
        cv2.drawMarker(scene, tuple((rect[:2]+rect[2:])//2), color, cv2.MARKER_CROSS, 17, 2)
    target = "#%02d" % state["chosen"] if state["chosen"] else ("CV" if measured else "--")
    live = state.get("live")
    _label(top, (16, 23), "窗户巡检   /   实时" if live else "窗户巡检   /   离线模拟",
           "WINDOW    /    LIVE" if live else "WINDOW    /    SIM", _MUTED)
    title = "精定位失效" if expired else _STAGES[stage]
    _label(top, (246, 23), title + "   " + target, ("RELOCK" if expired else stage) + "  " + target, color, 20)
    hint = ("C 重选  ·  M 或空格接管" if expired or reason in ("ambiguous_wait", "recheck_once", "await_relock")
            else _HINTS[stage])
    if live:
        hint = ("SSH 按 T 开始选窗" if not state["active"] else
                {"SELECT": "单击目标窗格内部", "READY": "回 SSH 按 K 并回车确认",
                 "HOLD": "回 SSH 按 M 重新开始"}.get(stage, "SSH 按 M 或空格接管"))
        hint_en = ("SSH T to start" if not state["active"] else
                   dict(SELECT="Click pane", READY="SSH K + Enter").get(stage, "SSH M to cancel"))
    else:
        hint_en = dict(SELECT="V next frame / N skip", READY="K + Enter in terminal",
                       HOLD="C retry  /  N skip", MANUAL="T resume").get(stage, "M / Space takeover")
    _label(top, (477, 23), hint, hint_en, _WHITE, 16)
    _label(top, (831, 23), "帧  %06d" % state["seq"], "F %06d" % state["seq"], _MUTED, 16)
    d, z = _fmt(state["plane_m"], " m"), _fmt(obs.get("z"), " m")
    angle = _fmt(obs.get("angle"))
    if state.get("normal_cam") is not None:
        n = state["normal_cam"]
        angle = _fmt(math.degrees(math.atan2(-n[0], -n[2])))
    label = "法向偏角" if state.get("normal_cam") is not None else "粗斜视角"
    values = [("垂距", "Plane", d), ("光轴深度", "Z", z), (label, "Angle", angle),
              ("视差角", "Parallax", _fmt(obs.get("parallax"))),
              ("目标", "Goal", "%.2f m" % state["target_m"])]
    for i, (cn, en, val) in enumerate(values):
        deg = i in (2, 3) and val != "--"
        _label(foot, (16+i*190, 20), cn + "  " + val + ("°" if deg else ""),
               en + "  " + val + (" deg" if deg else ""), size=16)
    age = "--" if state["age_ms"] is None else "%.0f ms" % state["age_ms"]
    evidence = state.get("evidence", {})
    notification = _REASONS.get(reason, reason)
    if evidence.get("brake_waiting"):
        notification, reason = "刹停等待原窗复核", "Braked / rechecking"
    elif evidence.get("resume_limited"):
        notification, reason = "复核通过，限速恢复", "Resuming slowly"
    _label(foot, (16, 51), notification, reason, color, 16)
    status = " | ".join((state["via"], state["fit_reason"], age))
    source = "实测四角" if state.get("raw_quad") is not None else "单框"
    if evidence.get("preview_partial"):
        source = "局部框复测"
    elif obs.get("coarse_only"):
        source = "仅粗测距"
    elif obs.get("identity_only"):
        source = "仅核对原窗"
    elif state.get("corner_source") == "tracked_edges":
        source = "四边重测"
    elif state.get("corner_source") == "stereo_lines":
        source = "双目找边"
    info = ("四角候选 %d   原框 %d   巡逻命中 %d 帧" % (len(state.get("panes", [])), len(state["boxes"]), state["hits"])
            if state["via"] == "search" else
            "%s    %s" % (dict(yolo=source, stereo="独立双目跟边", tentative="暂选等四角", flow="光流参考", lost="丢框", ambiguous="同窗存疑",
                               off="已停止").get(state["via"], state["via"]),
                          _FIT.get(state["fit_reason"], state["fit_reason"])))
    _label(foot, (353, 51), info + "    观测帧龄 " + age, status, _MUTED, 16)
    _label(foot, (843, 51), "Esc 退出", "Esc exit", _MUTED, 16)
    return canvas


class WindowPanel:
    """不注册全局键盘钩子。控制终端独占批准键，检测窗也可直接中止模拟。"""

    def __enter__(self):
        if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
            raise RuntimeError("选窗需要桌面显示，请在有图形界面的地面电脑上启动")
        cv2.namedWindow(_WIN, cv2.WINDOW_AUTOSIZE | getattr(cv2, "WINDOW_GUI_NORMAL", 0))
        cv2.setMouseCallback(_WIN, self._mouse)
        self.term = self.last = self.view = self.clicked = None
        self.confirm = False
        self.buffered = ""
        self.tty = sys.stdin is not None and sys.stdin.isatty()
        if self.tty and os.name != "nt":
            import termios
            import tty
            self.term = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin)
        print("[窗户模拟] 鼠标选窗，终端 K 加回车确认。N 跳过，C 重选，M/空格接管，T 恢复巡逻，Esc 退出。", flush=True)
        return self

    def __exit__(self, *args):
        if self.term is not None:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.term)
        cv2.destroyWindow(_WIN)

    def present(self, left, state):
        self.view = (state["stage"], state["seq"], left.shape[1], left.shape[0])
        image = render(left, state)
        if state["stage"] == "READY" and self.last != "READY":
            # 推理期间积压的 K/回车没有看过就绪提示，不能批准当前交接。
            # 取消和接管仍交给本次轮询，避免清空整个终端输入队列。
            self.buffered += "".join(k for k in self._terminal() if k not in "k\r\n")
        cv2.imshow(_WIN, image)
        if state["stage"] != self.last:
            self.confirm = False
            self.last = state["stage"]
            print("[模拟 #%d] %s  %s  %s" % (state["seq"], _STAGES[self.last],
                  _REASONS.get(state["reason"], state["reason"]), _HINTS[self.last]), flush=True)

    def _mouse(self, event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN or not self.view or self.view[0] != "SELECT":
            return
        _, seq, w, h = self.view
        shown = round(h*_WIDTH/w)
        if 0 <= x < _WIDTH and _TOP <= y < _TOP+shown:
            self.clicked = (x*w/_WIDTH, (y-_TOP)*h/shown, seq)

    def _terminal(self):
        keys = ""
        if not self.tty:
            return keys
        if os.name == "nt":
            import msvcrt
            while msvcrt.kbhit():
                keys += msvcrt.getwch()
        else:
            import select
            while select.select([sys.stdin], [], [], 0)[0]:
                data = os.read(sys.stdin.fileno(), 128)
                if not data:
                    return "m"
                keys += data.decode("ascii", errors="ignore")
        return keys.lower()

    def _interrupt(self):
        """插件运行时继续处理窗口与终端，接管无须等到推理结束或超时。"""
        key = cv2.waitKey(1) & 255
        keys = self._terminal()
        if key == 27 or "\x1b" in keys or cv2.getWindowProperty(_WIN, cv2.WND_PROP_VISIBLE) < 1:
            self.buffered = "\x1b"
            return True
        if chr(key).lower() in _TAKEOVER or set(keys).intersection(_TAKEOVER):
            self.clicked, self.confirm, self.buffered = None, False, ""
            return True
        # 仅保留检测窗口中的非授权按键。终端 K 只能来自已显示的 READY 阶段。
        if chr(key).lower() in "nct":
            self.buffered += chr(key).lower()
        self.buffered += "".join(k for k in keys if k in "nct" or self.last == "READY")
        return False

    def poll(self, trial, ms=1):
        if isinstance(trial.detector, InspectionWorker):
            trial.detector.interrupt = self._interrupt
        key = cv2.waitKey(ms) & 255
        if key == 27 or cv2.getWindowProperty(_WIN, cv2.WND_PROP_VISIBLE) < 1:
            return "q"
        keys, self.buffered = self.buffered + self._terminal(), ""
        if "\x1b" in keys:
            return "q"
        if chr(key).lower() in _TAKEOVER or set(keys).intersection(_TAKEOVER):
            self.clicked, self.confirm = None, False
            return "m"
        cancel = "".join(k for k in keys + chr(key).lower() if k in "nct")
        if cancel:
            self.clicked, self.confirm = None, False
            return cancel
        if self.view and self.view[0] == "SELECT" and "v" in keys + chr(key).lower():
            # 离线清单在选窗时暂停，允许看下一张图，不清除整批候选或批准运动。
            self.clicked, self.confirm = None, False
            return "v"
        if self.clicked:
            accepted = trial.click(*self.clicked)
            self.clicked = None
            measured = accepted and trial.association is not None and trial.association.quad is not None
            notice = "已选中，等就绪后在控制终端确认" if measured else "已暂选，等待同格四角"
            print("[选窗] " + (notice if accepted else "未选中，请在单格窗内重试"), flush=True)
        # 窗口里误按的 K 和在就绪前到达的 K 一律丢弃。
        if self.view and self.view[0] == "READY":
            for k in keys:
                if self.confirm and k in "\n\r":
                    self.confirm = False
                    return "k"
                self.confirm = k == "k"
        return ""


def samples(rig, frames):
    """清单 T_WC 所在世界 Z 向上。将校正左目变换为与 Unity 控制器相同的右、上、前。"""
    setup = [[*rig.size, rig.f, rig.cx, rig.cy, rig.B], rig.R1.tolist()]
    if hasattr(rig, "poses"):
        setup.append(rig.poses.T_BC.tolist())
    expected = hashlib.sha256(json.dumps(setup, allow_nan=False).encode()).hexdigest()[:16]
    origin = last_t = None
    for index, row in enumerate(frames):
        t = row["t_cap"]
        delay_s = 0.
        if row.get("calib_id", expected) != expected:
            raise ValueError("calibration_changed")
        if hasattr(rig, "poses"):
            pose, info = rig.poses.at(t, t_right=row["t_right"], t_process=row.get("t_process"))
            if info["height_valid"] is False:
                raise ValueError("height_invalid")
            delay_s = (info["queue_ms"] or 0.) * .001
        else:
            pose = checked_pose(row["T_WC"])
        rot = pose[:3, :3] @ rig.R1.T
        if origin is None:
            origin = pose[:3, 3]
            forward = rot[:, 2].copy()
            forward[2] = 0.
            if np.linalg.norm(forward) < .1:
                raise ValueError("camera_not_forward")
            forward /= np.linalg.norm(forward)
            up = np.array([0., 0., 1.])
            basis = np.stack((np.cross(forward, up), up, forward))
        p = basis @ (pose[:3, 3]-origin)
        R = basis @ rot
        dt = .2 if last_t is None else t - last_t
        if not 0. < dt <= .5:
            raise ValueError("帧时钟中断或倒序")
        v = np.zeros(3) if last_t is None else (p - previous) / dt
        yaw = math.degrees(math.atan2(R[0, 2], R[2, 2]))
        sensor = dict(t=t, dt=dt, pose_ok=True, p=p.tolist(), v=v.tolist(), R=R.tolist(), yaw=yaw)
        yield row.get("seq", index), row, sensor, delay_s
        last_t, previous = t, p


def run(args):
    """清单仅验证给定轨迹上的响应。真实闭环由本机 Unity 台架消费模拟速度。"""
    if not args.dry_run or args.mode != 1:
        raise ValueError("offline_only")
    path = Path(args.manifest)
    settings = WindowSettings.load(args.params) if args.params else WindowSettings()
    rig, frames = _manifest(path, settings.geometry())
    camera = (*rig.size, rig.f, rig.cx, rig.cy, rig.B)
    print("[窗户模拟] 预热本地插件。清单轨迹固定，模拟速度只写日志。", flush=True)
    with InspectionWorker(args.window_stage, settings) as detector, WindowPanel() as panel, \
            WindowTrial(camera, detector, settings, args.output, dry_run=True) as trial:
        detector.interrupt = panel._interrupt
        keys = ""
        for seq, row, sensor, delay_s in samples(rig, frames):
            left, right = [cv2.imread(str(path.parent / row[k])) for k in ("left", "right")]
            state = trial.step(left, right, sensor, seq, delay_s=delay_s, keys=keys)
            image = left if left is not None else np.zeros((rig.size[1], rig.size[0], 3), np.uint8)
            panel.present(image, state)
            end = time.monotonic() + min(.25, sensor["dt"])
            # 固定清单允许暂停采集，点击和终端授权不重复计算同一帧。
            while True:
                keys = panel.poll(trial, 15)
                if keys or (trial.mission.stage not in ("SELECT", "READY", "HOLD", "MANUAL")
                            and time.monotonic() >= end):
                    break
            if keys == "q":
                break
    print("[窗户模拟] 本次日志包 %s" % trial.log.archive, flush=True)
