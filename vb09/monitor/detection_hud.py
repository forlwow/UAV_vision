"""gcs_gate 的红点飞行视图。只在发送检测结果后使用，不参与选点和控制。"""
import math
import time

import cv2
import numpy as np


_YELLOW = (55, 214, 255)
_BLUE = (255, 209, 97)
_RED = (94, 109, 255)
_WHITE = (232, 237, 242)
# 显示阈值，不用于机载判定。均以秒为单位。
_FRAME_TIMEOUT = 0.8
_FEEDBACK_TIMEOUT = 0.5


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def feedback(fst, capture, count):
    """机载融合与上行图像共用机载时钟。本帧像素候选没有可靠的轨迹编号。"""
    pending = ("CANDIDATE", "发现候选", _YELLOW) if count else ("SEARCH", "搜索中", _WHITE)
    if not fst:
        return pending
    if fst.get("ver_bad"):
        return "VERSION MISMATCH", "版本不符", _RED
    if fst.get("sim"):
        return "SIM FEEDBACK", "机载回传为模拟", _YELLOW
    stamp, hit = fst.get("t"), fst.get("age_ms")
    if not _finite(stamp) or not _finite(capture):
        return "NO TIMESTAMP", "回传时间未知", _RED
    lag = capture - stamp
    if not -0.05 <= lag <= _FEEDBACK_TIMEOUT:
        return "STALE FEEDBACK", "回传过期", _RED
    if fst.get("pose") != "ok":
        return "NO POSE", "位姿无效", _RED
    if fst.get("published") is not True or fst.get("stage") in ("search", "lost"):
        return pending
    if (not _finite(hit) or not 0 <= hit <= _FEEDBACK_TIMEOUT * 1000
            or lag + hit / 1000 > _FEEDBACK_TIMEOUT or fst.get("stage") in ("coast", "blind")):
        return "NO FRESH HIT", "等待新命中", _RED
    tid, dist = fst.get("trk_id"), fst.get("dist")
    if type(tid) is not int:
        return pending
    distance = f"  {dist:.1f}m" if _finite(dist) and dist > 0 else ""
    return (f"TRACK #{tid}{distance}  lag {lag*1000:.0f}ms",
            f"机载跟踪 #{tid}{distance}  融合与图像差 {lag*1000:.0f}ms", _BLUE)


def _text(img, text, xy, color, height=22):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = height / 24.
    width = cv2.getTextSize(text, font, scale, 2)[0][0]
    scale *= min(1., (img.shape[1] - xy[0] - 12) / max(1, width))
    cv2.putText(img, text, xy, font, scale, color, 2, cv2.LINE_AA)


class DetectionHUD:
    def __init__(self, win, simulated, replay):
        self.win = win
        self.mode = "REPLAY" if replay else "SIM" if simulated else "LIVE"
        self.last_frame = time.monotonic()
        self.image = None
        self.next_warn = 0.
        self.next_print = 0.
        self.last_state = None

    def update(self, left, cands, fst, capture, fps, recorded=None):
        now = time.monotonic()
        self.last_frame = now
        self.next_warn = 0.
        label, description, color = feedback(fst, capture, len(cands))
        state = label.split("  ")[0]
        if now >= self.next_print or (state != self.last_state and now >= self.next_print - 1.5):
            saved = f"  已存 {recorded} 帧" if recorded is not None else ""
            print(f"[{self.mode}] {fps:.1f} fps  候选 {len(cands)}  {description}{saved}", flush=True)
            self.next_print = now + 2.
            self.last_state = state
        if self.win is None:
            return
        # 保留整张左目，在外侧加文字。黄框只表示当前帧候选，不给像素框套用旧轨迹 ID。
        h, w = left.shape[:2]
        bar = max(36, int(w * .05))
        self.image = cv2.copyMakeBorder(left, bar, bar, 0, 0, cv2.BORDER_CONSTANT, value=(31, 25, 21))
        for cand in cands:
            r = max(6, int(round(cand.dmaj * .58)))
            x, y = round(cand.u), round(cand.v)
            cv2.rectangle(self.image[bar:bar+h], (x-r, y-r), (x+r, y+r), _YELLOW, 2)
        _text(self.image, f"{self.mode}   {fps:.1f} fps   DOTS {len(cands)}",
              (12, int(bar * .71)), _YELLOW if cands else _WHITE, bar * .46)
        _text(self.image, label, (12, h + int(1.71 * bar)), color, bar * .46)
        cv2.imshow(self.win, self.image)

    def poll(self):
        """无包或坏包时仍刷新窗口和处理 q。只使用本机两次显示之间的间隔。"""
        now = time.monotonic()
        elapsed = now - self.last_frame
        if elapsed >= _FRAME_TIMEOUT and now >= self.next_warn:
            if not self.next_warn:
                print("[图传] 没有新图像，等待恢复", flush=True)
                self.next_print = 0.
            self.next_warn = now + .2
            if self.win is not None:
                if self.image is None:
                    screen = np.zeros((636, 960, 3), dtype=np.uint8)
                else:
                    screen = cv2.convertScaleAbs(self.image, alpha=.22)
                    bar = max(36, int(screen.shape[1] * .05))
                    screen[:bar] = screen[-bar:] = 0
                _text(screen, f"NO NEW FRAME   {elapsed:.1f}s", (18, screen.shape[0] // 2), _RED, 32)
                cv2.imshow(self.win, screen)
        return self.win is not None and cv2.waitKey(1) & 0xff == ord("q")
