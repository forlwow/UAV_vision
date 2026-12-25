"""地面站的窗户插件。只向外部模型传校正左图。"""
import importlib
import importlib.util
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .locate import WindowLocator
from .wire import WindowFrame


def load_segment(spec):
    """只加载操作员在本地命令行指定的 Python 文件或模块。"""
    if callable(spec):
        return spec
    if not spec:
        raise ValueError("窗户检测需要 --window-provider provider.py 或 包名.模块名:函数名")
    path = Path(spec)
    if path.suffix == ".py":
        if not path.is_file():
            raise ValueError("窗户插件文件不存在: %s" % path)
        module_spec = importlib.util.spec_from_file_location("_window_provider", path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_spec.name] = module
        module_spec.loader.exec_module(module)
        func = getattr(module, "segment", None)
    else:
        name, _, attr = spec.partition(":")
        func = getattr(importlib.import_module(name), attr or "segment", None)
    if not callable(func):
        raise ValueError("找不到可调用的窗户分割函数: %s" % spec)
    return func


def _quad(contour, min_edge):
    import cv2
    points = np.asarray(contour, np.float32)
    hull = cv2.convexHull(points)
    q = cv2.approxPolyDP(hull, .02 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    if (len(q) != 4 or not cv2.isContourConvex(q)
            or abs(cv2.contourArea(points) - cv2.contourArea(q)) > .12 * cv2.contourArea(q)
            or np.min(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)) < min_edge):
        return None
    if cv2.contourArea(q, oriented=True) < 0:
        q = q[::-1]
    return np.ascontiguousarray(np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0))


def _match(left, right, p, cfg):
    import cv2
    a, b = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in (left, right))
    opts = dict(winSize=(31, 31), maxLevel=2, minEigThreshold=1.e-5)
    q, fwd, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **opts)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **opts)
    d = p[:, 0] - q[:, 0]
    ok = ((fwd[:, 0] != 0) & (rev[:, 0] != 0)
          & (np.linalg.norm(p - back, axis=1) <= cfg.max_fb_px)
          & (np.abs(p[:, 1] - q[:, 1]) <= cfg.max_y_px)
          & (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 1] < a.shape[0])
          & (d >= cfg.min_disp_px))
    return [float(delta) if valid else None for delta, valid in zip(d, ok)]


class WindowDetector:
    kind = "window"

    def __init__(self, rig, cfg, segment=None, *, session=None):
        self.rig, self.cfg = rig, cfg
        self.session = session
        self.segment = load_segment(segment) if session is None else None
        self.reset()

    def reset(self):
        self.loc = WindowLocator(self.cfg, self.rig.f, self.rig.R1)
        self._polygons = []

    def process(self, L, R, t, T_WC=None, *, seq=None, checkpoint=("台架", 0), status=None):
        from .contract import make_reply
        if self.session is not None:
            fr = self.session.push(L, R, seq, t, T_WC=T_WC, status=status, checkpoint=checkpoint)
            self._polygons = [np.rint(c["polygon"]).astype(np.int32) for c in fr.cands]
            return fr
        start = perf_counter()
        rig = self.rig
        fr = WindowFrame(t=float(t), camera=[*rig.size, rig.f, rig.cx, rig.cy, rig.B])
        try:
            if (L.shape != R.shape or L.shape != (rig.size[1], rig.size[0], 3)
                    or L.dtype != np.uint8 or R.dtype != np.uint8):
                raise ValueError("需要与标定尺寸一致的校正 BGR 双目")
            # 模型可能在输入上直接画框，不允许污染左右匹配所用的原图。
            items = self.segment(L.copy())
            cands = make_reply({"size": rig.size}, items)["candidates"]
            if len(cands) == 1:
                q = _quad(cands[0]["polygon"], self.cfg.min_edge_px)
                if q is not None:
                    cands[0].update(quad=q.tolist(), disp=_match(L, R, q, self.cfg))
                fr.stage = "candidate" if q is not None else "no_quad"
            elif cands:
                fr.stage = "ambiguous"
            fr.cands = cands
        except Exception as exc:
            fr.stage = "provider_error"
            fr.diag["window_error"] = ("%s: %s" % (type(exc).__name__, exc))[:200]
        self._polygons = [np.rint(c["polygon"]).astype(np.int32) for c in fr.cands]
        fr.t_ms["total"] = (perf_counter() - start) * 1000
        if T_WC is not None:
            self.loc.update(fr, T_WC, fr.t)
        return fr

    def extra(self, fr, T_WC, warn=None):
        return self.loc.extra(fr, T_WC, warn)

    def found(self, fr):
        return bool(fr.cands)

    def draw(self, img, fr, T_WC=None, text=True):
        import cv2
        out = img.copy()
        for c in fr.cands:
            p = np.rint(c["polygon"]).astype(np.int32)
            cv2.polylines(out, [p], True, (0, 195, 255), 2)
            if text:
                cv2.putText(out, "W%d" % c["idx"], tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX,
                            .5, (0, 195, 255), 1, cv2.LINE_AA)
            for pt, d in zip(c.get("quad", []), c.get("disp", [])):
                cv2.circle(out, tuple(np.rint(pt).astype(int)), 3,
                           (80, 220, 80) if d is not None else (0, 0, 255), -1)
        return out

    def ground_draw(self, img, fr, fst):
        return self.draw(img, fr)

    def mask(self, L):
        import cv2
        out = np.zeros_like(L)
        for p in self._polygons:
            cv2.fillPoly(out, [p], (255, 255, 255))
        return out

    def hud_rows(self, fr, fst):
        win = (fst or {}).get("window") or {}
        stage = fr.stage if fr is not None else "off"
        count = len(fr.cands) if fr is not None else 0
        a = "Window | SIM only | %s | %d candidate(s)" % (stage, count)
        b = "Onboard: %s  hits=%d" % (win.get("stage", "--"), win.get("hits", 0))
        if win.get("center_world_m"):
            b += "  xyz=(%.2f %.2f %.2f)m" % tuple(win["center_world_m"])
            b += "  n=(%.2f %.2f %.2f)" % tuple(win["normal_world"])
        return [(a, (0, 195, 255)), (b, (230, 230, 180))]

    def console(self, fr, fst):
        return " | ".join(line for line, _ in self.hud_rows(fr, fst))
