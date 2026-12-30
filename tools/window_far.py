"""手持远段。只使用巡检组的二维跟踪器，不加载控制台或飞行接口。"""
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import ModuleType

REV = "e6d2293cfea4794aacdd521f72063173c8df63a1"
FILES = {
    "yolo_finder": "2e75478cedc2b3b710fe613e9fc1903e8af67396549382d4fe54f7c2b00ccac6",
    "tracker_adv": "9800e0c1f92cdf5d4419dcb44358b77a4be75ce674854def79e7944161286b8f",
}
CACHE = Path(os.environ.get("WINDOW_FAR_SRC", Path.home()/".cache"/"uav-window"/REV))
HIGH, LOW = .20, .05


def verified(name, data):
    if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != FILES[name]:
        raise ValueError("巡检组 %s.py 与固定版本不一致" % name)
    return data


def prepare():
    """仅由用户在联网时显式调用。运行手持图传时始终离线。"""
    from urllib.request import urlopen
    if "WINDOW_FAR_SRC" in os.environ:
        raise ValueError("已指定本地源码目录，无需下载")
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        url = "https://raw.githubusercontent.com/Van1145141919810/MiniCPM-V-Van/%s/src/mcpv/%s.py" % (REV, name)
        with urlopen(url, timeout=20) as stream:
            data = verified(name, stream.read(512 * 1024))
        (CACHE / (name + ".py")).write_bytes(data)
    print("已校验巡检组远距跟踪器", CACHE)


def load_tracker():
    # 限定为两份校验过的源码，避免执行外部仓库的包初始化代码和旧控制台。
    pkg = "_window_far_" + REV
    package = sys.modules[pkg] = ModuleType(pkg)
    package.__path__ = []
    for name in FILES:
        path = CACHE / (name + ".py")
        if not path.is_file():
            raise ValueError("缺少 %s，请联网运行 python3 tools/window_far.py --prepare" % path)
        data = verified(name, path.read_bytes())
        spec = importlib.util.spec_from_file_location(pkg + "." + name, path)
        module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
        exec(compile(data, str(path), "exec"), module.__dict__)
    return sys.modules[pkg + ".tracker_adv"].AdvTracker


def overlap(a, b):
    import numpy as np
    lo, hi = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    inter = np.prod(np.maximum(hi-lo, 0.))
    area = sum((x[2]-x[0])*(x[3]-x[1]) for x in (a, b))
    return inter / (area - inter) if inter else 0.


class LongRange:
    """单击选框，持续关联。停稳且同格唯一时才交给原有双目选窗。"""
    def __init__(self, tracker, width_m, focal):
        if not math.isfinite(width_m) or width_m <= 0:
            raise ValueError("标称单窗宽度必须为正数")
        self.factory, self.width_m, self.focal = tracker, width_m, focal
        self.reset()

    def reset(self):
        self.track = self.last_hit = None
        self.stopped = self.done = False
        self.good = 0

    def select(self, trial, state, x, y, seq):
        if (self.done or not state or state["stage"] != "SELECT" or state["seq"] != seq
                or trial.snapshot is None or trial.snapshot[1]["t"] != state["t"]):
            return False
        # 已在近处点到实测单格时，保留鼠标选中的原格，避免改选大框中心的相邻格。
        # 远段遇到合并框时，也允许在当前锁定框内人工细选一次。
        if self.track and state["long"]["status"] != "pane":
            return False
        boxes = [b for b in state["long"]["high"] if b[0] <= x < b[2] and b[1] <= y < b[3]]
        if not self.track and not boxes:
            return False
        choice = trial.preview_click(x, y, seq)
        if choice is not None and choice["raw_quad"] is not None:
            a, b, c, d = choice["box"]
            if self.track:
                l, top, r, bottom = state["long"]["box"]
                eligible = l <= x < r and top <= y < bottom and l <= (a+c)/2 < r and top <= (b+d)/2 < bottom
            else:
                eligible = (c-a)*state["far_max"] >= self.focal*self.width_m
            if eligible and trial.click(x, y, seq):
                self.done = True
                return True
        if self.track:
            return False
        if len(boxes) != 1:
            return False
        self.track = self.factory(boxes[0])
        self.last_hit = state["t"]
        return True

    def _bind(self, trial, state, box):
        # 不能沿用移动前的 SELECT 快照，合并大框也不能自动选到其中一个小格。
        if trial.snapshot is None or trial.snapshot[1]["t"] != state["t"]:
            return "steady"
        inside = sum(box[0] <= (a+c)/2 < box[2] and box[1] <= (b+d)/2 < box[3]
                     for a, b, c, d in (pane["box"] for pane in state.get("panes", ())))
        if inside > 1:
            return "pane"
        x, y = (box[0]+box[2])/2, (box[1]+box[3])/2
        choice = trial.preview_click(x, y, state["seq"])
        if choice is None or choice["raw_quad"] is None or overlap(choice["box"], box) < .55:
            return "pane"
        if not trial.click(x, y, state["seq"]):
            return "pane"
        self.done = True
        return "handoff"

    def update(self, trial, state, request=False):
        import numpy as np
        if self.done or state["stage"] != "SELECT":
            return
        high, low = [], []
        for b, score in zip(state["boxes"], state["scores"]):
            if score >= LOW:
                (high if score >= HIGH else low).append(b)
        info = state["long"] = dict(status="select", high=high, box=None, approx_m=None,
                                    width_m=self.width_m, source="none")
        if not self.track:
            return
        info["high"] = []
        t = state["t"]
        if not self.stopped:
            ok, src = self.track.update(high, low)
            box = self.track.box.tolist()
            self.stopped = bool(self.track.lost or not np.isfinite(box).all()
                                or t - self.last_hit > 1. + 1e-8)
        if self.stopped:
            info["status"] = "lost"
        else:
            info.update(box=box, source=src)
            candidates = [b for b in high if overlap(b, box) >= .45]
            strong = ok and src == "high" and len(candidates) == 1
            self.good = self.good + 1 if strong else 0
            if ok:
                self.last_hit = t
                info["approx_m"] = self.focal * self.width_m / self.track.window_width_px()
            info["status"] = "coast" if not ok else "lock" if strong else "weak"
            if strong and self.good >= 2 and (request or info["approx_m"] <= state["far_max"]):
                info["status"] = self._bind(trial, state, candidates[0])
        trial.log.event(state["seq"], t, "long_range", **info)


if __name__ == "__main__":
    if sys.argv[1:] != ["--prepare"]:
        raise SystemExit("用法: python3 tools/window_far.py --prepare")
    prepare()
