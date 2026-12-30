"""离线检测窗口的巡检组插件适配器。只运行本机明确指定的可信文件。"""
from functools import partial
import os
from pathlib import Path
from time import sleep

import numpy as np

if __package__:
    from .stage import StageWorker, _identifier, _load
    from .track_hint import hint_support
else:
    from stage import StageWorker, _identifier, _load
    from track_hint import hint_support

from vb09.perception.window.contract import MAX_WINDOWS


def _raw_boxes(values, size):
    """原图 xyxy 半开框，可多于插件最多返回的 32 组四角。"""
    boxes, scores = values
    if len(boxes) != len(scores) or len(boxes) > 512:
        raise ValueError("原始框与分数不对应或候选过多")
    b = np.asarray(boxes, dtype=float)
    s = np.asarray(scores, dtype=float)
    if (s.shape != (len(boxes),) or not np.isfinite(s).all() or np.any((s < 0) | (s > 1))
            or (len(boxes) and (b.shape != (len(boxes), 4) or not np.isfinite(b).all()
                or np.any(b[:, :2] < 0) or np.any(b[:, 2:] > size)
                or np.any(b[:, :2] >= b[:, 2:])))):
        raise ValueError("插件应返回原尺寸校正左图内的 xyxy 框和 0–1 分数")
    return b.tolist(), s.tolist()


class _Inspection:
    """仅在 StageWorker 子进程内使用，退出时不会影响宿主或其他目标的环境。"""

    def __init__(self, spec, *, env, selected=False, min_box_px=0.):
        os.environ.update(env)
        self.module, self.fn, _ = _load(spec)
        self.selected = selected
        self.min_box_px = min_box_px
        self.conf = float(env["GLASS_CONF"])
        if not callable(self.fn):
            raise ValueError("需要 observe(left_bgr, meta)")

    def start(self, context):
        if hasattr(self.module, "start"):
            self.module.start(context)

    def cancel(self):
        if hasattr(self.module, "cancel"):
            self.module.cancel()

    def observe(self, left, meta):
        # 巡检组交付版仅从 observe 返回有角点的格子。旁听同一次 detect_boxes
        # 的原始结果保留缺角框，每帧只推理一次，不改动巡检组源码或权重。
        self.raw = None
        skip_refit = meta.pop("_skip_selected_refit", False)
        detect = getattr(self.module, "detect_boxes", None)
        if not callable(detect):
            return self.fn(left, meta)

        def capture(image):
            if self.raw is not None:
                raise ValueError("observe 重复调用 detect_boxes")
            result = detect(image)
            # observe 可能就地合并或过滤列表。独立支持只认后处理前的检测快照。
            self.raw = _raw_boxes(result, meta["size"])
            return result

        self.module.detect_boxes = capture
        try:
            items = self.fn(left, meta)
        finally:
            self.module.detect_boxes = detect
        if self.selected and not skip_refit and self.raw is not None and "projected_box" in meta:
            return self._suggest(left, meta, items)
        return items

    def _suggest(self, left, meta, items):
        """兼容只导出 qx.lsd_box_to_quad 的插件。已有原生提示时不再调用。"""
        fit = getattr(getattr(self.module, "qx", None), "lsd_box_to_quad", None)
        # 该版辅助函数按 960×540 裁剪线段，其他尺寸只接受插件原生输出。
        if (not callable(fit) or tuple(meta["size"]) != (960, 540)
                or not isinstance(items, list) or len(items) >= MAX_WINDOWS
                or any(not isinstance(x, dict) or x.get("source") == "hint_box" for x in items)):
            return items
        boxes, scores = self.raw
        pairs = [(b, s) for b, s in zip(boxes, scores) if s >= self.conf
                 and min(b[2] - b[0], b[3] - b[1]) >= self.min_box_px]
        box = hint_support(meta, [b for b, _ in pairs], [s for _, s in pairs], items)
        if box is None:
            return items
        import cv2
        gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY).astype(np.float32)
        quad = fit(gray, box.tolist(), *meta["size"])
        if quad is None:
            return items
        return items + [dict(source="hint_box", boundary="frame_outer", polygon=quad)]

    def add_boxes(self, reply):
        raw = self.raw
        if raw is None:
            # 只有标准 observe 的插件，从真实四角派生外接框，绝不逆向补角。
            reply.pop("hint_candidates", None)
            boxes, scores = [], []
            for c in reply["candidates"]:
                q = np.asarray(c["polygon"])
                boxes.append(np.r_[q.min(0), q.max(0)].tolist())
                scores.append(c["score"] if c["score"] is not None else 0.)
            raw = _raw_boxes((boxes, scores), reply["meta"]["size"])
        reply["boxes"], reply["scores"] = raw


class OperatorInterrupt(Exception):
    """等待图像结果期间，操作员已请求撤销本次引导。"""


class InspectionWorker(StageWorker):
    """单线程调用。进入上下文时预热，按尝试清空跟踪号，超时后关闭进程。"""

    def __init__(self, path, settings, *, timeout_s=2., startup_s=30.):
        path = Path(path).expanduser().resolve()
        if not path.is_file() or path.suffix != ".py":
            raise ValueError("请指定本机巡检组 Python 插件路径")
        env = dict(GLASS_IMGSZ=str(settings.imgsz), GLASS_CONF=str(settings.conf),
                   GLASS_BOX_IOU=str(settings.box_iou), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
        if settings.weight:
            weight = Path(settings.weight).expanduser().resolve()
            if not weight.is_file():
                raise ValueError("未找到本地模型权重 %s" % weight)
            env["GLASS_WEIGHT"] = str(weight)
        if settings.corner_refit != "plugin":
            # 禁止全图自动扩框改变点选区域。仅本次独立巡检子进程生效。
            env["GLASS_LSD_REFIT"] = "0"
        adapter = partial(_Inspection, env=env, selected=settings.corner_refit == "selected",
                          min_box_px=settings.min_box_px)
        super().__init__(path, timeout_s, startup_s, adapter=adapter)
        self._bound = False
        self.interrupt = None
        self.interrupted = False

    def __enter__(self):
        try:
            self.start("window-warmup", 0)
            self._wait(warming=True)
        except BaseException:
            self.close()
            raise
        return self

    def _wait(self, warming=False, detecting=False):
        while self._proc is not None:
            if detecting and self.interrupt is not None and self.interrupt():
                self.cancel()
                self.interrupted = True
                raise OperatorInterrupt()
            reply = self.poll()
            if reply is not None:
                if "error" in reply:
                    raise RuntimeError("%s: %s" % (reply["error"], reply["detail"]))
                return reply
            if warming and self.ready:
                return None
            sleep(.002)
        raise RuntimeError("巡检插件未启动或已取消")

    def reset(self, task_id, attempt_id):
        key = (task_id, attempt_id)
        if (not isinstance(task_id, str) or not _identifier(task_id)
                or not _identifier(attempt_id) or key in self._used):
            raise ValueError("请提供新的任务或尝试 ID")
        if self.interrupted:
            # 只有操作员重新开始巡逻后才会提交新尝试。旧子进程及其结果已撤销。
            self.start(task_id, attempt_id)
            self._wait(warming=True)
            self.interrupted = False
            self._bound = True
            return
        if not self.ready or self._pending is not None:
            raise RuntimeError("巡检插件未就绪或还有在途帧")
        self._used.add(key)
        self._context = dict(v=1, task_id=task_id, attempt_id=attempt_id)
        self._last = None
        self._enqueue(self._context, None)
        self._wait()
        self._bound = True

    def detect(self, left, meta):
        if not self._bound:
            self.reset(meta.get("task_id"), meta.get("attempt_id"))
        if meta.get("four_corners") is not True or not self.submit(meta, left):
            raise RuntimeError("巡检输入须为当前尝试的递增帧且标定一致")
        reply = self._wait(detecting=True)
        result = dict(boxes=reply["boxes"], scores=reply["scores"],
                      items=reply["candidates"], inference_ms=self.inference_ms)
        if "hint_candidates" in reply:
            result["hint_candidates"] = reply["hint_candidates"]
        return result
