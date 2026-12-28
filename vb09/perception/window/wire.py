"""窗户像素观测。模型权重、三维结果和飞行命令均不通过此协议。"""
import math
from dataclasses import dataclass, field

from vb09.perception.ring.frame import GateFrame
from .contract import MAX_POINTS, MAX_WINDOWS

MSG_VERSION = 2
OBSERVE_ONLY = True
LIB_FILES = tuple("vb09/perception/window/" + s + ".py"
                  for s in ("config", "contract", "edges", "edge_review", "plugin", "wire", "locate",
                            "multiview", "temporal", "stereo", "tracker", "plan", "session", "pose", "recovery"))


@dataclass
class WindowFrame(GateFrame):
    cands: list = field(default_factory=list)
    # 校正左目 [宽, 高, f, cx, cy, B]。B 的单位为米。
    camera: list = field(default_factory=list)
    # 不透明的本次选窗标记。不能用每帧重排的 idx 做世界系融合。
    track_key: str = ""


def validate_capture(fr, rig, t, now, cfg, ver_bad):
    """地面观测须匹配同包标定、飞机采集时间及双端版本。"""
    if ver_bad:
        fr.stage = "version_mismatch"
    elif (fr.t != t or len(fr.camera) != 6 or rig.get("size") != fr.camera[:2]
          or [rig.get(k) for k in ("f", "cx", "cy", "B")] != fr.camera[2:]):
        fr.stage = "invalid_packet"
    elif not 0 <= now - t <= cfg.lost_timeout:
        fr.stage = "expired"


def frame_to_msg(fr):
    return dict(v=MSG_VERSION, kind="window", t=fr.t, camera=fr.camera,
                stage=fr.stage, track_key=fr.track_key, cands=fr.cands,
                total_ms=fr.t_ms.get("total", 0))


def _number(x, low, high):
    return type(x) in (int, float) and low <= x <= high and math.isfinite(x)


def _points(points, w, h):
    return (isinstance(points, list) and 3 <= len(points) <= MAX_POINTS
            and all(isinstance(p, list) and len(p) == 2 and _number(p[0], 0, w - 1)
                    and _number(p[1], 0, h - 1) for p in points))


def frame_from_msg(m):
    # 整帧拒绝，不能因过滤掉一个坏候选而把多窗误判为单窗。
    bad = WindowFrame(stage="invalid_packet")
    if not isinstance(m, dict) or m.get("v") != MSG_VERSION or m.get("kind") != "window":
        return bad
    cal, items = m.get("camera"), m.get("cands")
    if (not isinstance(cal, list) or len(cal) != 6 or not _number(m.get("t"), 0, 1e12)
            or not isinstance(items, list) or len(items) > MAX_WINDOWS
            or not _number(m.get("total_ms"), 0, 1e6)):
        return bad
    w, h, f, cx, cy, B = cal
    if (any(type(x) is not int or not 1 <= x <= 16384 for x in (w, h))
            or not _number(f, 1, 1e5) or not _number(B, 1e-5, 1)
            or not _number(cx, -w, 2*w) or not _number(cy, -h, 2*h)):
        return bad
    key = m.get("track_key", "")
    if not isinstance(key, str) or len(key) > 96 or (key and len(items) != 1):
        return bad
    fr = WindowFrame(t=m["t"], camera=cal, track_key=key, t_ms={"total": m["total_ms"]})
    for i, item in enumerate(items):
        if not isinstance(item, dict) or item.get("idx") != i:
            return bad
        score, boundary = item.get("score"), item.get("boundary")
        if (boundary not in ("glass", "frame_outer") or not _points(item.get("polygon"), w, h)
                or (score is not None and not _number(score, 0, 1))):
            return bad
        c = dict(idx=i, boundary=boundary, score=score, polygon=item["polygon"])
        if "quad" in item or "disp" in item:
            q, ds = item.get("quad"), item.get("disp")
            if (not _points(q, w, h) or len(q) != 4 or not isinstance(ds, list)
                    or len(ds) != 4 or not all(d is None or _number(d, 0, p[0])
                                               for d, p in zip(ds, q))):
                return bad
            c.update(quad=q, disp=ds)
        fr.cands.append(c)
    fr.stage = ("candidate" if items else
                "provider_error" if m.get("stage") == "provider_error" else "search")
    return fr
