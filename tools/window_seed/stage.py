"""同机选窗插件的进程边界。只接受本机操作员指定的可信 Python 代码。

在主入口 if __name__ == "__main__" 内创建 StageWorker。一个宿主线程
依次调用 start、submit、poll、cancel，随时可以取消。每个尝试独占子进程，
只允许一帧在途。宿主须持续 poll，即使停止送帧，也要检查超时。
"""
from copy import deepcopy
import importlib
import importlib.util
import math
import multiprocessing
from pathlib import Path
from queue import Empty, Full, Queue
import sys
import threading
from time import monotonic

import numpy as np

HERE = Path(__file__).resolve().parent
if not __package__ or (HERE / "vb09").is_dir():
    sys.path.insert(0, str(HERE if (HERE / "vb09").is_dir() else HERE.parents[1]))
from vb09.perception.window.contract import MAX_WINDOWS, make_reply


def _identifier(value):
    return ((type(value) is int and value >= 0)
            or (isinstance(value, str) and 0 < len(value.strip()) <= 128))


def _check_meta(meta):
    if not isinstance(meta, dict):
        raise ValueError("缺少帧信息")
    t, size = meta.get("t_cap"), meta.get("size")
    if (type(meta.get("v")) is not int or meta["v"] != 1 or meta.get("view") != "left_rect"
            or not isinstance(meta.get("task_id"), str) or not _identifier(meta["task_id"])
            or not _identifier(meta.get("attempt_id")) or not _identifier(meta.get("calib_id"))
            or type(meta.get("seq")) is not int or meta["seq"] < 0
            or type(t) not in (float, int) or not math.isfinite(t) or t < 0
            or not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(n) is not int or not 0 < n <= 16384 for n in size)):
        raise ValueError("帧信息须包含版本、任务、尝试、帧号、采集时间、校正左目、标定和尺寸")


def make_stage_reply(meta, items):
    """保留分割轮廓。只有框时，仅提供供人工选窗的半开区间 xyxy，不推测四角。"""
    _check_meta(meta)
    if not isinstance(items, list) or len(items) > MAX_WINDOWS:
        raise ValueError("插件必须按单窗返回列表，至多 %d 项" % MAX_WINDOWS)
    w, h = meta["size"]
    candidates, hints = [], []
    seen_ids = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("每个候选须为字典")
        if meta.get("four_corners") and (
                "bbox" in item or "mask" in item or np.shape(item.get("polygon")) != (4, 2)):
            raise ValueError("连续四角模式须返回单格窗的四点 polygon，缺角请略过该窗")
        # 投影引导的补角没有独立身份。即使插件给了编号，也不进入巡逻、
        # 点选、普通四角或编号续期。只有双目宿主会消费这组单独的提示。
        if item.get("source") == "hint_box":
            if meta.get("four_corners") and "projected_box" in meta:
                hint = make_reply(meta, [item])["candidates"][0]
                hints.append(dict(polygon=hint["polygon"], boundary=hint["boundary"]))
            continue
        idx = len(candidates)
        if "mask" in item or "polygon" in item:
            candidate = make_reply(meta, [item])["candidates"][0]
            candidate["idx"] = idx
        else:
            box = np.asarray(item.get("bbox"), dtype=float)
            if (box.shape != (4,) or not 0 <= box[0] < box[2] <= w
                    or not 0 <= box[1] < box[3] <= h):
                raise ValueError("bbox 须为当前校正左图内的 [x1, y1, x2, y2]")
            score = item.get("score")
            if score is not None:
                score = float(score)
                if not 0 <= score <= 1:
                    raise ValueError("score 超出 0 至 1")
            candidate = dict(idx=idx, bbox=box.tolist(), score=score)
        track_id = item.get("track_id")
        if track_id is not None:
            if isinstance(track_id, np.integer):
                track_id = int(track_id)
            if not _identifier(track_id):
                raise ValueError("track_id 须为非负整数或非空字符串")
            if meta.get("four_corners") and track_id in seen_ids:
                raise ValueError("同一帧的不同窗格不能共用 track_id")
            seen_ids.add(track_id)
            candidate["track_id"] = track_id
        candidates.append(candidate)
    reply = dict(meta=deepcopy(meta), candidates=candidates)
    if hints:
        reply["hint_candidates"] = hints
    return reply


def _load(spec):
    path = Path(spec)
    if path.suffix == ".py":
        sys.path.insert(0, str(path.resolve().parent))
        source = importlib.util.spec_from_file_location("_inspection_provider", path)
        module = importlib.util.module_from_spec(source)
        sys.modules[source.name] = module
        source.loader.exec_module(module)
    else:
        name, _, func = spec.partition(":")
        module = importlib.import_module(name)
        if func:
            return None, None, getattr(module, func)
    return module, getattr(module, "observe", None), getattr(module, "segment", None)


def _serve(pipe, spec, context, adapter=None):
    module = None
    error = "provider_error"
    try:
        # 同一个 8098 服务只接受一个客户端。上个插件完全退出后才能加载新插件。
        if not pipe.recv():
            return
        if adapter is None:
            module, observe, segment = _load(spec)
        else:
            module = adapter(spec)  # 只在子进程导入模型和设置它的环境
            observe, segment = module.observe, None
        if not callable(observe) and not callable(segment):
            raise ValueError("需要 observe(left_bgr, meta) 或 segment(left_bgr)")
        if hasattr(module, "start"):
            module.start(context)
        pipe.send(("ready", None))
        while True:
            request = pipe.recv()
            if request is None:
                break
            meta, left = request
            if adapter is not None and left is None:
                # 新的巡检尝试可以复用已预热的模型，只重置插件跟踪状态。
                module.start(deepcopy(meta))
                pipe.send(("ok", dict(meta=meta, inference_ms=0.)))
                continue
            started = monotonic()
            items = observe(left, deepcopy(meta)) if callable(observe) else segment(left)
            inference_ms = (monotonic() - started) * 1000.
            error = "invalid_reply"
            reply = make_stage_reply(meta, items)
            if adapter is not None:
                module.add_boxes(reply)
            reply["inference_ms"] = inference_ms
            error = "provider_error"
            pipe.send(("ok", reply))
    except Exception as exc:
        try:
            pipe.send((error, ("%s: %s" % (type(exc).__name__, exc))[:240]))
        except OSError:
            pass
    finally:
        pipe.close()
        if hasattr(module, "cancel"):
            module.cancel()


def _exchange(pipe, requests, replies, stopped, retiring):
    # 大图序列化和读取未完成的管道包都可能阻塞，放到后台线程。
    try:
        for thread in retiring:
            thread.join()
        pipe.send(not stopped.is_set())
        while True:
            status, result = pipe.recv()
            if not stopped.is_set():
                replies.put_nowait((status, result, monotonic()))
            if status not in ("ready", "ok"):
                break
            request = None if stopped.is_set() else requests.get()
            if request is None or stopped.is_set():
                pipe.send(None)
                break
            pipe.send(request)
    except (EOFError, OSError) as exc:
        if not stopped.is_set():
            replies.put_nowait(("worker_exit", str(exc), monotonic()))
    finally:
        pipe.close()


def _retire(proc):
    # 正常退出留给 cancel() 的清理窗口。插件卡死时宿主不等待它。
    proc.join(.25)
    if proc.is_alive():
        proc.kill()
        proc.join()
    proc.close()


class StageWorker:
    """Python 文件、模块或 模块:分割函数。启动和帧超时均按宿主单调时钟计算。"""

    def __init__(self, spec, timeout_s=2.0, startup_s=15.0, *, adapter=None):
        if any(not math.isfinite(s) or s <= 0 for s in (timeout_s, startup_s)):
            raise ValueError("超时须为有限正数")
        self.spec, self.timeout_s, self.startup_s = str(spec), timeout_s, startup_s
        self._adapter = adapter
        self.ready, self._proc, self._pending = False, None, None
        self.inference_ms = None
        self._used = set()
        self._retiring = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def start(self, task_id, attempt_id):
        if not isinstance(task_id, str) or not _identifier(task_id) or not _identifier(attempt_id):
            raise ValueError("需要任务 ID 和尝试 ID")
        key = (task_id, attempt_id)
        if key in self._used:
            raise ValueError("重试请使用新的任务或尝试 ID")
        self.cancel()
        self._used.add(key)
        self._context = dict(v=1, task_id=task_id, attempt_id=attempt_id)
        self._last = None
        self._requests, self._replies = Queue(1), Queue(2)  # 最多 ready + 一帧结果
        self._stop = threading.Event()
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_serve, args=(child, self.spec, self._context, self._adapter), daemon=True)
        self._started = monotonic()
        try:
            proc.start()
        finally:
            child.close()
        self._proc = proc
        self._retiring = [thread for thread in self._retiring if thread.is_alive()]
        threading.Thread(target=_exchange, daemon=True,
                         args=(parent, self._requests, self._replies, self._stop,
                               tuple(self._retiring))).start()

    def submit(self, meta, left_bgr):
        """忙、旧帧、标定变化或任务不符时返回 False。图像与 meta 在入队前复制。"""
        if self._proc is None or self._pending is not None:
            return False
        _check_meta(meta)
        if any(meta[k] != v for k, v in self._context.items()):
            return False
        if self._last is not None and (
                meta["calib_id"] != self._last["calib_id"] or meta["size"] != self._last["size"]
                or meta["seq"] <= self._last["seq"] or meta["t_cap"] <= self._last["t_cap"]):
            return False
        w, h = meta["size"]
        if (not isinstance(left_bgr, np.ndarray) or left_bgr.dtype != np.uint8
                or left_bgr.shape != (h, w, 3)):
            raise ValueError("须为与 meta.size 对应的 BGR uint8 单张校正左图")
        self._last = deepcopy(meta)
        self._enqueue(self._last, left_bgr.copy())
        return True

    def _enqueue(self, meta, image):
        self.inference_ms = None
        self._pending = meta
        self._submitted = monotonic()
        self._requests.put_nowait((meta, image))

    def _fail(self, error, detail=""):
        meta = self._pending or self._context
        self.cancel()
        return dict(meta=meta, candidates=[], error=error, detail=detail)

    def poll(self):
        """无完成帧时返回 None。错误回包只返回一次并撤销此次尝试。"""
        while self._proc is not None:
            now = monotonic()
            if not self.ready and now - self._started > self.startup_s:
                return self._fail("startup_timeout")
            if self.ready and self._pending and now - self._submitted > self.timeout_s:
                return self._fail("timeout")
            try:
                status, data, received = self._replies.get_nowait()
            except Empty:
                if self.ready and self._pending is None and not self._proc.is_alive():
                    return self._fail("worker_exit")
                return None
            if status == "ready":
                self.ready = True
                if self._pending is not None:
                    self._submitted = max(self._submitted, received)
            elif status == "ok":
                if data.get("meta") != self._pending:
                    return self._fail("invalid_reply", "帧信息不匹配")
                self._pending = None
                self.inference_ms = data.pop("inference_ms")
                return data
            else:
                return self._fail(status, data)
        return None

    def cancel(self):
        if self._proc is not None:
            self._stop.set()
            try:
                self._requests.put_nowait(None)
            except Full:
                pass  # 正等待启动，后台读到首帧后检查撤销标志
            cleanup = threading.Thread(target=_retire, args=(self._proc,), daemon=False)
            cleanup.start()
            self._retiring.append(cleanup)
            self.ready, self._pending, self._proc = False, None, None

    close = cancel
