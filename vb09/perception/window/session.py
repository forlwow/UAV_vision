"""同机选窗和持续观测。所有输出均为观测，宿主保有巡逻进度和控制权。"""
from collections import deque
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import threading
import time
import uuid

import numpy as np

from .contract import make_reply
from .temporal import CornerHistory, predicted_box_source
from .locate import REFINE_MIN_M, REFINE_MAX_M, WindowLocator
from .multiview import RelativePreview
from .plan import WindowPlan
from .plugin import _match, _quad
from .pose import checked_pose
from .recovery import WindowRecovery
from .tracker import LocalWindowTracker, _check_quad
from .wire import WindowFrame


def _box(candidate):
    if "bbox" in candidate:
        return np.asarray(candidate["bbox"], float)
    q = np.asarray(candidate["polygon"], float)
    return np.r_[q.min(axis=0), q.max(axis=0)]


def _iou(a, b):
    size = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    overlap = np.prod(np.maximum(size, 0.))
    return overlap / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - overlap)


def _reidentify(chosen, candidates, *, allow_missing=False):
    """同一观察点，用新推理排除同帧重排和邻窗竞争。不能仅依赖跟踪器编号。"""
    overlaps = [(_iou(_box(chosen), _box(c)), c) for c in candidates]
    nearby = [(v, c) for v, c in overlaps if v >= .25]
    if (allow_missing and not nearby
            and not any(c.get("track_id") == chosen["track_id"] for c in candidates)):
        return None  # 原窗缺测。相同编号出现在远处仍视为冲突。
    if len(nearby) != 1 or nearby[0][0] < .5:
        raise ValueError("ambiguous_or_missing")
    c = nearby[0][1]
    if (chosen.get("track_id") is not None and chosen["track_id"] != c.get("track_id")
            or chosen.get("boundary") != c.get("boundary")):
        raise ValueError("identity_changed")
    return c


def _provided_corners(item, shape, cfg):
    """只验收巡检组给的四个实体角，不从框或轮廓重新推断。"""
    q = np.ascontiguousarray(item.get("polygon", []), dtype=np.float32)
    _check_quad(q, shape, cfg.min_edge_px)
    if (q[0, 0] + q[3, 0] >= q[1, 0] + q[2, 0]
            or q[0, 1] + q[1, 1] >= q[2, 1] + q[3, 1]):
        raise ValueError("corner_order")
    return q


def _valid_geometry(g, cfg, sent_count, boundary):
    """远端应答与本轮计数、方向和距离带必须自洽。"""
    hits, band = g.get("hits"), g.get("band_hits")
    if (type(hits) is not int or not 1 <= hits <= sent_count
            or type(band) is not int or not 0 <= band <= hits
            or g.get("consistent") is not (hits >= cfg.min_hits)
            or (g["stage"] == "consistent") != g["consistent"]
            or g.get("approach_allowed") is not False or g.get("boundary") != boundary
            or g.get("matches") not in (3, 4)):
        return False
    in_band = True
    for prefix in ("", "filtered_"):
        distance, radius = (g.get(prefix + k) for k in ("plane_distance_m", "range_m"))
        if (not all(type(v) in (float, int) and math.isfinite(v) for v in (distance, radius))
                or not 0 < distance <= radius + 1e-6):
            return False
        in_band = in_band and REFINE_MIN_M <= distance <= REFINE_MAX_M
        for name in ("center_world_m", "normal_world"):
            vec = g.get(prefix + name)
            if (not isinstance(vec, list) or len(vec) != 3
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in vec)
                    or (name == "normal_world" and abs(np.linalg.norm(vec) - 1.) > .001)):
                return False
    for name, limit in (("spread_m", cfg.max_spread_m), ("center_spread_m", cfg.max_jump_m),
                        ("normal_spread_deg", cfg.max_normal_change_deg)):
        v = g.get(name)
        if type(v) not in (int, float) or not 0 <= v <= limit:
            return False
    return in_band == bool(band)


class WindowSession:
    """一个任务一个实例。bridge=True 时只采用机载按采集时刻融合的应答。

    worker 接口见 tools/window_seed/stage.py。宿主逐帧 push，无新图时周期 tick。
    checkpoint 是 (航点名, 从零开始的朝向序号)，跳过后由宿主推进至下一档。
    """

    def __init__(self, rig, cfg, worker, *, bridge=False, recording=False,
                 clock=time.monotonic, review_s=30., plan=None, continuous_corners=False,
                 localize_only=False, poses=None):
        if localize_only and (bridge or plan is not None):
            raise ValueError("纯定位模式要求同机采集位姿，不接受远端回包或交接计划")
        if poses is not None and (not localize_only or poses.cfg != cfg):
            raise ValueError("机体位姿时间序列须在纯定位中使用同一参数")
        self.poses = poses
        self.timing = {}
        self.inference_ms = self.result_wall = None
        self.preview = RelativePreview(cfg) if localize_only else None
        self.localize_only = localize_only
        if bridge and recording:
            raise ValueError("图传不能暂停采集时钟")
        self.recording = recording
        self.camera = [*rig.size, float(rig.f), float(rig.cx), float(rig.cy), float(rig.B)]
        self.locator = WindowLocator(cfg, rig.f, rig.R1, localize_only=localize_only)
        setup = [self.camera, self.locator.R1.tolist()]
        if poses is not None:
            setup.append(poses.T_BC.tolist())
        calibration = json.dumps(setup, allow_nan=False)
        self.calib_id = hashlib.sha256(calibration.encode()).hexdigest()[:16]
        self.worker, self.cfg, self.bridge = worker, cfg, bridge
        self.continuous_corners = localize_only or continuous_corners
        self.plan = plan if plan is not None else WindowPlan()
        self.required_hits = max(cfg.min_hits, self.plan.window_handoff_frames)
        self.clock, self.review_s = clock, review_s
        self.tracker = LocalWindowTracker(cfg)
        self.history = CornerHistory(cfg) if localize_only else None
        self.recovery = WindowRecovery(cfg) if localize_only else None
        self.corner_ms = None
        self.anchor_check = None
        self.lock = threading.RLock()
        self.task_id = uuid.uuid4().hex
        self.attempt_id = 0
        self.checkpoint = None
        self.last_seq = self.last_t = self.received = None
        self.search_seq = None
        self.seq, self.jpeg = 0, b""
        self.stage, self.reason = "PATROL", ""
        self.committed = self.skipped = False
        self.pending = self.selection = self.frozen = None
        self.stable_id = None
        self.key, self.candidates, self.geometry = "", [], {}
        self.sent = deque(maxlen=128)
        self.sent_count = 0
        self.last_feedback = self.track_start = None
        self._reset_progress()

    def _reset_progress(self):
        self.in_range_since = self.confirm_after = self.ready_seq = None
        self.handoff_stamp = self.handoff_distance = None
        self.ready_key = ""
        self.handoff_hits, self.stable_s = 0, 0.
        self.dock = {}

    def _reset_estimate(self):
        """废弃全部几何与帧间跟踪。找回时只有 recovery 持有旧窗关联证据。"""
        self.history.reset()
        self.preview.reset()
        loc = self.locator
        loc.position.reset()
        loc.hits = loc.band_hits = 0
        loc.last_t = loc.reference = None
        loc.recent.clear()
        self.sent.clear()
        self.sent_count = 0
        self.last_feedback = self.anchor_check = None
        self.geometry = {}

    def _clear(self):
        self.worker.cancel()
        self.search_seq = None
        self.tracker.reset()
        self.anchor_check = None
        self.corner_ms = None
        if self.localize_only:
            self._reset_estimate()
            self.recovery.reset()
        self.pending = self.selection = self.frozen = None
        self.stable_id = None
        self.key, self.candidates, self.geometry = "", [], {}
        self.sent.clear()
        self.sent_count = 0
        self.last_feedback = self.track_start = None
        self._reset_progress()

    def _patrol(self, checkpoint, skipped=False, reason=""):
        self._clear()
        self.checkpoint, self.skipped = checkpoint, skipped
        self.attempt_id += 1
        self.stage, self.reason = "PATROL", reason
        if not skipped:
            self.worker.start(self.task_id, self.attempt_id)

    def _stop(self, reason, stage="HOLD"):
        self._clear()
        self.stage, self.reason = stage, reason

    def close(self):
        with self.lock:
            self._stop("closed", "DONE")
            self.worker.close()

    def finish_recording(self):
        """末帧保留在观察台供复盘，清空待确认的动作和交接许可。"""
        with self.lock:
            if self.bridge:
                raise ValueError("图传不能当作离线录像结束")
            if self.stage not in ("DONE", "FAULT"):
                self.worker.cancel()
                self.tracker.reset()
                self.pending = self.selection = self.frozen = None
                self.sent.clear()
                self._reset_progress()
                if self.localize_only:
                    self._reset_estimate()
                    self.recovery.reset()
                self.stage, self.reason = "DONE", "回放结束，末帧仅供复盘"

    def interrupt(self, reason):
        with self.lock:
            if self.stage not in ("DONE", "FAULT"):
                self._stop(reason, "FAULT")

    def _actions(self):
        if self.stage in ("DONE", "FAULT"):
            return []
        if (self.checkpoint is None or self.received is None
                or not 0 <= self.clock() - self.received <= self.cfg.lost_timeout):
            return ["cancel"]
        if self.stage == "SELECT":
            return ["select", "skip", "pause", "cancel"]
        if self.stage == "VERIFY" and self.ready_key and self.confirm_after is None:
            return ["handoff", "pause", "cancel"]
        if self.stage in ("HOLD", "PAUSED"):
            if self.committed or self.checkpoint is None:
                return ["cancel"]
            return ["retry" if self.stage == "HOLD" else "resume", "skip", "cancel"]
        if self.skipped:
            return ["retry", "cancel"]
        return ["pause", "cancel"]

    def snapshot(self):
        with self.lock:
            self.tick()
            waypoint, sector = self.checkpoint or ("—", 0)
            state = dict(task_id=self.task_id, attempt_id=self.attempt_id, seq=self.seq,
                         search_seq=self.search_seq,
                         waypoint_id=waypoint, sector_index=sector, stage=self.stage,
                         reason=self.reason, candidates=deepcopy(self.candidates),
                         geometry=deepcopy(self.geometry), actions=self._actions(),
                         anchor_check=deepcopy(self.anchor_check),
                         plan=None if self.localize_only else asdict(self.plan), dock=deepcopy(self.dock),
                         continuous_corners=self.continuous_corners, localize_only=self.localize_only,
                         calib_id=self.calib_id, capture_seq=self.last_seq, t_cap=self.last_t,
                         handoff=dict(hits=self.handoff_hits, required_hits=self.required_hits,
                                      stable_s=self.stable_s, ready_key=self.ready_key,
                                      t_cap=self.handoff_stamp, plane_distance_m=self.handoff_distance,
                                      confirmed=self.confirm_after is not None),
                         sim=True, approach_allowed=False, track_key=self.key)
            if self.localize_only:
                state["recovery"] = self.recovery.snapshot(self.stage == "POSITIONED")
                if self.stage == "VERIFY" and self.track_start is not None and self.seq != self.last_seq:
                    # 当前采集帧尚未核验。上次画面仍可查看，但关联用的旧结果只在内部保留。
                    state.update(geometry={}, candidates=[], anchor_check=None)
                    state["recovery"].update(event=None, min_ncc=None)
                state["corner_ms"] = self.corner_ms
                state["timing"] = deepcopy(self.timing)
                age = self._age_ms()
                if age is not None:
                    state["timing"]["result_age_ms"] = age
                    if age > 1000 * self.cfg.preview_max_age_s:
                        state["geometry"].get("position", {}).pop("preview_offset_world_m", None)
                state["limits"] = dict(position_min_m=self.cfg.position_min_m,
                                       safety_min_m=self.cfg.safety_min_m,
                                       min_parallax_deg=self.cfg.min_parallax_deg)
            if self.stage == "PATROL":
                state["patrol"] = "RESUME" if self.skipped else "SCAN"
            elif self.stage in ("SELECT", "VERIFY", "LOCATING", "POSITIONED"):
                state["patrol"] = "WAIT"
            elif self.stage in ("LOCAL", "REFINE", "OBSERVE"):
                state["patrol"] = "HANDOFF"
            else:
                state["patrol"] = "STOP"
            return state

    def image(self):
        with self.lock:
            return self.jpeg

    def view(self):
        with self.lock:
            return self.snapshot(), self.jpeg

    def _show(self, seq, left, candidates):
        import cv2
        ok, data = cv2.imencode(".jpg", left, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("encode_failed")
        self.seq, self.jpeg, self.candidates = seq, data.tobytes(), candidates

    def _select(self, command):
        idx = command.get("idx")
        if type(idx) is not int or not 0 <= idx < len(self.candidates):
            raise ValueError("请选择当前图中的一扇窗")
        chosen = self.candidates[idx]
        if self.continuous_corners:
            _provided_corners(chosen, self.frozen.shape[:2], self.cfg)
            points = chosen
        elif "bbox" in chosen:
            import cv2
            item = dict(polygon=command.get("polygon"), boundary=command.get("boundary"))
            points = make_reply({"size": self.camera[:2]}, [item])["candidates"][0]
            if (len(points["polygon"]) != 4 or _iou(_box(points), _box(chosen)) < .5
                    or not cv2.isContourConvex(np.asarray(points["polygon"], np.float32))):
                raise ValueError("四角须与所选单窗相符")
        else:
            points = chosen
        if not self.continuous_corners:
            q = _quad(points["polygon"], self.cfg.min_edge_px)
            if q is None:
                raise ValueError("需要完整的单窗四角")
            self.tracker.seed(self.frozen, dict(quad=q, boundary=points["boundary"]))
        self.boundary = points["boundary"]
        self.selection = chosen
        self.stable_id = chosen.get("track_id")
        self.key = uuid.uuid4().hex
        self.stage, self.reason = "VERIFY", "等待新帧复核同窗身份"

    def action(self, command):
        """只有调用方提供当前任务、尝试、阶段和画面才能消费一次动作。"""
        with self.lock:
            self.tick()
            if not isinstance(command, dict):
                raise ValueError("动作格式无效")
            action = command.get("action")
            seq = command.get("seq")
            if (command.get("task_id") != self.task_id or type(command.get("attempt_id")) is not int
                    or command.get("attempt_id") != self.attempt_id or command.get("stage") != self.stage
                    or type(seq) is not int or not 0 <= seq <= self.seq
                    or (seq != self.seq and action not in ("pause", "cancel", "handoff"))
                    or action not in self._actions()):
                raise ValueError("选窗任务、阶段或画面已变化，请重新核对")
            if action == "select":
                self._select(command)
            elif action == "handoff":
                if command.get("ready_key") != self.ready_key or seq < self.ready_seq:
                    raise ValueError("交接条件已变化，请重新确认")
                # 回包可能滞后。必须再收到点击后采集的合格帧，不能消费缓存。
                self.confirm_after = self.last_t
                self.reason = "已确认，等待下一张新采集的双目复核"
            elif action == "skip":
                self._patrol(self.checkpoint, True, "跳过本次候选，等待下一观察档")
            elif action in ("resume", "retry"):
                self._patrol(self.checkpoint)
            elif action == "pause":
                self._stop("人工暂停，原选窗已撤销", "PAUSED")
            else:
                self._stop("已结束观测", "DONE")
            return self.snapshot()

    def _age_ms(self):
        age = self.timing.get("result_age_ms")
        if not self.recording and age is not None and self.result_wall is not None:
            age += max(0., self.clock() - self.result_wall) * 1000
        return age

    def tick(self):
        """用宿主单调时钟看守断流，不与飞机的 t_cap 直接相减。"""
        with self.lock:
            now = self.clock()
            if self.stage in ("DONE", "FAULT", "HOLD", "PAUSED") or self.received is None:
                return
            if not 0 <= now - self.received <= self.cfg.lost_timeout:
                self._stop("frame_timeout")
            elif (self.localize_only and self.geometry and not self.recording
                  and (self._age_ms() or 0.) > self.cfg.lost_timeout * 1000):
                self._stop("expired_result", "FAULT")
            elif self.stage == "SELECT" and now - self.prompted >= self.review_s:
                self._patrol(self.checkpoint, True, "选窗超时，等待下一观察档")
            elif self.localize_only and not self.recording and self.recovery.misses:
                # 实时断流不能让内部暂存无限延长。录像按采集时间处理，可暂停播放。
                age = now - self.recovery.verified_wall
                if age > self.cfg.reacquire_s + 1e-9:
                    self._stop("reacquire_timeout")
                elif not self.recovery.rebuilding and age > self.cfg.unverified_s + 1e-9:
                    if self.stable_id is None:
                        self._stop("reacquire_needs_id")
                    else:
                        self._begin_rebuild("unverified_timeout")

    def _receive(self, t):
        reply = self.worker.poll()
        if reply is not None:
            if reply.get("error"):
                raise ValueError(reply["error"])
            if self.pending is None or reply.get("meta") != self.pending[0]:
                raise ValueError("wrong_request")
            meta, image = self.pending
            self.pending = None
            if t - meta["t_cap"] > self.cfg.lost_timeout:
                raise ValueError("expired_reply")
            items = reply["candidates"]
            if self.stage == "VERIFY":
                _reidentify(self.selection, items)
                self.track_start = t
                self.frozen = None
                return
            self.search_seq = meta["seq"]
            if items:
                self._show(meta["seq"], image, items)
                self.frozen, self.prompted = image, self.clock()
                self.stage, self.reason = "SELECT", "当前选窗帧已冻结"
                return

    def poll_recording(self):
        """录像可等当前图推理完再读下一张。此方法不会补帧或增加跟踪命中。"""
        with self.lock:
            if self.bridge:
                raise ValueError("图传不能暂停采集时钟")
            if self.pending is not None:
                try:
                    self._receive(self.last_t)
                except ValueError as exc:
                    self._stop(str(exc))
            return self.pending is not None

    def _request_meta(self, seq, t):
        waypoint, sector = self.checkpoint
        meta = dict(v=1, task_id=self.task_id, attempt_id=self.attempt_id, seq=seq, t_cap=t,
                    size=self.camera[:2], view="left_rect", calib_id=self.calib_id,
                    waypoint_id=waypoint, sector_index=sector)
        if self.continuous_corners:
            meta["four_corners"] = True
            if self.selection is not None and "track_id" in self.selection:
                meta["selected_track_id"] = self.selection["track_id"]
        return meta

    def _external(self, left, seq, t):
        self._receive(t)
        if self.stage == "SELECT" or self.track_start is not None:
            return
        # 实时输入在模型冷启动期间仅更新预览。录像可暂停采集时钟等待插件。
        if self.pending is None and (self.worker.ready or self.recording):
            meta = self._request_meta(seq, t)
            if not self.worker.submit(meta, left):
                raise ValueError("worker_not_accepting")
            self.pending = (meta, left.copy())

    def _begin_rebuild(self, reason):
        if self.stable_id is None:
            raise ValueError("reacquire_needs_id")
        self.recovery.rebuilding = True
        self._reset_estimate()
        self.stage, self.reason = "REACQUIRING", reason

    def _miss(self, left, seq, t, reason):
        """仅来自本帧的图像缺测可以暂存。插件、身份、位姿或几何错误仍由外层撤销。"""
        rec = self.recovery
        if rec is None or rec.anchor is None:
            raise ValueError(reason)
        rec.miss(t)
        if (reason == "few_matches" and self.stage in ("POSITIONED", "UNVERIFIED")
                and rec.misses <= self.cfg.unverified_frames and rec.elapsed <= self.cfg.unverified_s + 1e-9):
            self.history.previous, self.history.stamp = rec.image, rec.verified_t
            self.stage, self.reason = "UNVERIFIED", reason
            self.geometry, self.anchor_check = {}, None
        else:
            self._begin_rebuild(reason)
        self._show(seq, left, [])

    def _current_corners(self, left, right, seq, t, T_WC):
        """在视觉线程等本对图的四角。等待中允许桌面取消，绝不把迟到的角点套到下一帧。"""
        meta, key = self._request_meta(seq, t), self.key
        # 录像采集时钟暂停，进程执行受独立的墙钟超时约束。实时输入仍按采集超时。
        budget = getattr(self.worker, "timeout_s", self.cfg.lost_timeout) if self.recording else self.cfg.lost_timeout
        deadline = time.monotonic() + budget
        started = time.perf_counter()
        if not self.worker.submit(meta, left):
            raise ValueError("worker_not_accepting")
        previous = self.stage
        while self.key == key and self.last_seq == seq and self.stage not in ("DONE", "FAULT"):
            reply = self.worker.poll()
            if time.monotonic() >= deadline:
                raise ValueError("corner_timeout")
            if reply is None:
                # 等待期间桌面仍可取快照、暂停或取消。不以新时间戳发布上次窗位。
                if self.localize_only and self.stage in ("POSITIONED", "LOCATING", "VERIFY"):
                    self.stage, self.reason = "VERIFY", "awaiting_corners"
                # 部分 Linux Python 的 Condition 定时等待依赖系统日期，校时回拨会卡住。
                # 这里只需短暂让出锁，按相对时间休眠，下一次 poll 仍检查原单调时钟期限。
                self.lock.release()
                try:
                    time.sleep(.003)
                finally:
                    self.lock.acquire()
                continue
            if reply.get("error"):
                raise ValueError(reply["error"])
            if reply.get("meta") != meta:
                raise ValueError("wrong_request")
            # 等待期间即使没有桌面轮询，仍须按同一墙钟裁决暂存和重建期限。
            if self.localize_only and not self.recording:
                self.tick()
                if self.key != key or self.last_seq != seq:
                    return None
            if self.localize_only and self.stage == "VERIFY":
                self.stage = previous  # 未被取消或超时，仍按等待前的轨迹状态处理此帧。
            self.corner_ms = (time.perf_counter() - started) * 1000.
            self.inference_ms = getattr(self.worker, "inference_ms", None)
            source = self.selection
            rec = self.recovery
            if self.localize_only:
                source = predicted_box_source(source, rec.anchor or self.geometry.get("position"), self.camera,
                                              self.locator.R1, T_WC)
            can_find = rec is not None and rec.anchor is not None and self.stable_id is not None
            item = _reidentify(source, reply["candidates"], allow_missing=can_find)
            if item is None:
                return self._miss(left, seq, t, "missing")
            try:
                original = _provided_corners(item, left.shape[:2], self.cfg)
                if self.localize_only:
                    q, details = self.history.measure(
                        left, original, t, locked=self.locator.position.anchor is not None,
                        identified=self.stable_id is not None and self.boundary == "frame_outer")
                    # 仅连续复核：_reidentify 刚验过稳定编号、唯一候选和实体边界。
                    # 暂存、缺测后重建及未提供稳定编号时，不可更新投影参考。
                    details["verified_track"] = can_find and not rec.misses
            except ValueError as exc:
                if can_find and str(exc) == "clipped":
                    return self._miss(left, seq, t, "clipped")
                raise
            if self.localize_only:
                from .edge_review import review_crossbar
                from .stereo import match_window
                conflicts = set()
                disparities = match_window(left, right, q, self.cfg, self.camera, conflicts=conflicts)
                if (not conflicts and self.stable_id is not None and self.boundary == "frame_outer"
                        and details["refined_edges"] >= 3):
                    # 纯定位世界系 Z 向上。将重力方向变换到校正左目。
                    down = -T_WC[2, :3] @ self.locator.R1.T
                    review = review_crossbar(left, right, original, q, disparities, down, self.camera, self.cfg)
                    if review is not None:
                        q, disparities, diagnostics = review
                        details.update(refined_edges=4, edge_review=diagnostics)
                        self.history.previous = self.history.previous[0], q.copy()
            else:
                q, details = original, dict(refined_edges=0)
                disparities = _match(left, right, q, self.cfg)
            few = sum(d is not None for d in disparities) < 3
            if rec is not None and rec.anchor is not None and (few or rec.misses):
                rec.check_measurement(self.camera, self.locator.R1, T_WC, q, disparities)
                # 漏检时插件可能仍沿用原框。暂存和重新积累都须有可验证的当帧外观。
                if not rec.check_appearance(self.history.previous):
                    return self._miss(left, seq, t, "weak_corner")
            if few:
                return self._miss(left, seq, t, "few_matches")
            self.selection = item
            return dict(idx=0, boundary=self.boundary, score=item.get("score"),
                        polygon=original.tolist(), quad=q.tolist(), disp=disparities, **details)
        return None

    def _try_handoff(self, result, stamp, distances, previous_hits):
        plan = self.plan
        if min(distances) < plan.window_handoff_min:
            raise ValueError("handoff_too_close")
        if max(distances) > plan.window_handoff_max:
            self._reset_progress()
            self.reason = "超出交接上限，等待区间内的新观测"
            return
        # 只数实际收到的合格帧。跟踪连续性重置后，旧的确认也随之失效。
        if result["hits"] != previous_hits + 1:
            self._reset_progress()
        if self.in_range_since is None:
            self.in_range_since = stamp
        self.handoff_hits += 1
        self.stable_s = stamp - self.in_range_since
        if (not result["consistent"] or self.handoff_hits < self.required_hits
                or self.stable_s + 1e-9 < plan.window_stable_s):
            self.reason = "等待区间内连续帧数及稳定时间达标"
            return
        if plan.window_handoff == "手动":
            if not self.ready_key:
                self.ready_key, self.ready_seq = uuid.uuid4().hex, self.last_seq
            if self.confirm_after is None:
                self.reason = "距离与稳定性达标，等待人工确认交接"
                return
            if stamp <= self.confirm_after:
                return
        if not self.continuous_corners:
            self.worker.cancel()
        self.committed, self.ready_key = True, ""
        self.handoff_stamp, self.handoff_distance = stamp, result["filtered_plane_distance_m"]

    def _dock_observation(self, result):
        # n 朝向相机。到目标点的误差分解为沿法向和窗面内两部分。
        d = self.plan.dock_dist
        goal = [x + d * n for x, n in zip(result["filtered_center_world_m"],
                                           result["filtered_normal_world"])]
        aligned = True
        for prefix in ("", "filtered_"):
            plane = result[prefix + "plane_distance_m"]
            lateral = math.sqrt(max(0., result[prefix + "range_m"] ** 2 - plane ** 2))
            aligned = aligned and math.hypot(plane - d, lateral) <= .10
        hits = self.dock.get("hits", 0) + 1 if aligned else 0
        self.dock = dict(point_world_m=goal, normal_error_m=plane - d, lateral_error_m=lateral,
                         hits=hits, arrived=hits >= self.cfg.min_hits)

    def _geometry(self, status, t):
        """只使用本轮实际送出的采集帧。机载回包可落后图像多帧，不能重复计数。"""
        if not isinstance(status, dict):
            return
        if status.get("ver_bad"):
            raise ValueError("version_mismatch")
        result = status.get("window") or {}
        stamp = status.get("t")
        if not isinstance(result, dict):
            raise ValueError("bad_geometry")
        if (result.get("track_key") != self.key or stamp not in self.sent
                or (self.last_feedback is not None and stamp <= self.last_feedback)):
            return
        if not 0 <= t - stamp <= self.cfg.lost_timeout:
            raise ValueError("expired_geometry")
        if self.last_feedback is not None and stamp - self.last_feedback > self.cfg.lost_timeout:
            raise ValueError("geometry_timeout")
        self.last_feedback = stamp
        if status.get("pose") != "ok" or result.get("stage") not in ("verify", "consistent"):
            raise ValueError(result.get("stage") or "no_pose")
        if not _valid_geometry(result, self.cfg, self.sent_count, self.boundary):
            raise ValueError("bad_geometry")
        if self.committed and (not result["consistent"] or result["hits"] <= self.geometry["hits"]):
            raise ValueError("lost_consistency")
        previous_hits = self.geometry.get("hits", 0)
        if result["hits"] != previous_hits + 1:
            self.dock = {}
        self.geometry = dict(result, t_cap=stamp)
        distances = (result["plane_distance_m"], result["filtered_plane_distance_m"])
        if self.localize_only:
            # 纯定位已由定位器逐项检查 position_min_m，不套用交接演练的 1 m 门限。
            position = self.geometry["position"]
            self.recovery.record(position, self.history.previous, self.received)
            self.stage = "POSITIONED" if position["ready"] else "LOCATING"
            self.reason = position["reason"]
            return
        if min(distances) < 1.:
            raise ValueError("below_one_meter")
        if not self.committed:
            self._try_handoff(result, stamp, distances, previous_hits)
            if not self.committed:
                return
        self._dock_observation(result)
        if self.dock["arrived"]:
            self.stage, self.reason = "OBSERVE", "停靠点误差连续达标，保持观测"
        elif result["band_hits"] >= self.cfg.min_hits:
            self.stage, self.reason = "OBSERVE", "3–5 m 连续复核中，尚未到达停靠点"
        elif result["band_hits"]:
            self.stage, self.reason = "REFINE", "3–5 m 内持续更新单窗平面"
        else:
            self.stage = "LOCAL"
            self.reason = ("已接管，巡检组继续提供四角" if self.continuous_corners
                           else "已接管，巡检组检测已退出")

    def push(self, left, right, seq, t_cap, *, checkpoint=("台架", 0), T_WC=None, status=None,
             exposure=None):
        """输入同一标定的校正双目。离线给采集时刻 T_WC，图传给机载 status。"""
        with self.lock:
            started = time.perf_counter()
            self.tick()
            self.corner_ms = self.inference_ms = None
            self.timing = {}
            fr = WindowFrame(t=t_cap, camera=self.camera)
            try:
                if self.stage not in ("FAULT", "DONE"):
                    self._frame(fr, left, right, seq, t_cap, checkpoint, T_WC, status, exposure)
            except (ValueError, TypeError, KeyError, RuntimeError, OSError, OverflowError) as exc:
                self._stop(str(exc)[:160])
                # 仅保留本次复核的误差用于诊断，不保留失效坐标。
                self.anchor_check = fr.dbg.get("window", {}).get("anchor_check")
                if self.localize_only and "window" in fr.dbg:
                    fr.dbg["window"] = dict(stage=self.reason, approach_allowed=False,
                                            anchor_check=self.anchor_check)
                fr.cands, fr.track_key = [], ""
            fr.stage = self.stage.lower()
            fr.t_ms["total"] = (time.perf_counter() - started) * 1000
            if self.localize_only and self.last_seq == seq and self.stage not in ("DONE", "PAUSED"):
                queue = self.timing.get("queue_ms")
                age = None if queue is None else queue + fr.t_ms["total"]
                self.result_wall = self.clock()
                self.timing.update(process_ms=fr.t_ms["total"], inference_ms=self.inference_ms,
                                   result_age_ms=age)
                if age is not None and age > 1000 * self.cfg.lost_timeout and self.geometry:
                    self._stop("expired_result", "FAULT")
                    fr.stage, fr.cands, fr.track_key, fr.dbg = "fault", [], "", {}
                position = self.geometry.get("position")
                offset = self.preview.update(position, self.timing)
                if position and offset is not None:
                    position["preview_offset_world_m"] = offset
            # 纯定位的调用方可以自由整理诊断，不得通过返回对象修改标定或下一帧历史。
            return deepcopy(fr) if self.localize_only else fr

    def _frame(self, fr, left, right, seq, t, checkpoint, T_WC, status, exposure):
        if (type(seq) is not int or seq < 0 or type(t) not in (int, float) or not math.isfinite(t)
                or t < 0 or (self.last_seq is not None and (seq <= self.last_seq or t <= self.last_t))):
            self._stop("non_monotonic_capture", "FAULT")
            return
        if (not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray)
                or left.shape != (self.camera[1], self.camera[0], 3) or left.shape != right.shape
                or left.dtype != np.uint8 or right.dtype != np.uint8):
            self._stop("calibration_size_changed", "FAULT")
            return
        old = self.last_t
        self.last_seq, self.last_t, self.received = seq, t, self.clock()
        if self.poses is not None or exposure is not None:
            try:
                if (self.poses is None or T_WC is not None or not isinstance(exposure, dict)
                        or "t_right" not in exposure):
                    raise ValueError("missing_or_mixed_exposure")
                if exposure.get("calib_id", self.calib_id) != self.calib_id:
                    raise ValueError("calibration_changed")
                T_WC, self.timing = self.poses.at(t, t_right=exposure["t_right"],
                                                  t_process=exposure.get("t_process"))
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                self._stop(str(exc)[:160], "FAULT")
                return
        if not self.committed and checkpoint != self.checkpoint:
            if self.stage != "PATROL":
                self._stop("checkpoint_changed", "FAULT")
                return
            if checkpoint is None:
                self._clear()
                self.checkpoint, self.skipped = None, False
                self.reason = "等待巡逻观察位"
                return
            self._patrol(checkpoint)
        if self.stage in ("HOLD", "PAUSED") or self.skipped or self.checkpoint is None:
            return
        if old is not None and t - old > self.cfg.lost_timeout and self.stage != "PATROL":
            raise ValueError("capture_gap")
        if self.stage == "SELECT":
            return
        if self.continuous_corners and self.stage == "VERIFY" and self.track_start is None:
            self.track_start, self.frozen = t, None
        if self.track_start is None:
            if self.stage == "PATROL":
                self._show(seq, left, [])
            self._external(left, seq, t)
            if self.track_start is None:
                return
        if self.bridge:
            self._geometry(status, t)
            last = self.last_feedback if self.last_feedback is not None else self.track_start
            if t - last > self.cfg.lost_timeout:
                raise ValueError("geometry_timeout")
        if self.continuous_corners:
            if self.localize_only:
                T_WC = checked_pose(T_WC)
                rec = self.recovery
                rec.check_time(t)
                if rec.misses and not rec.rebuilding and rec.elapsed > self.cfg.unverified_s + 1e-9:
                    self._begin_rebuild("unverified_timeout")
                if rec.anchor is not None:
                    delta = T_WC[:3, 3] - rec.anchor["center_world_m"]
                    if delta @ rec.anchor["normal_world"] < self.cfg.position_min_m - 1e-9:
                        raise ValueError("below_position_min")
            candidate = self._current_corners(left, right, seq, t, T_WC)
            if candidate is None:
                return
        else:
            candidate = self.tracker.update(left, right)
        if not self.sent and _iou(_box(self.selection), _box(candidate)) < .5:
            raise ValueError("seed_displaced")
        fr.cands, fr.track_key = [candidate], self.key
        self.sent.append(t)
        self.sent_count += 1
        self._show(seq, left, fr.cands)
        if not self.bridge:
            self.locator.update(fr, T_WC, t)
            self.anchor_check = fr.dbg["window"].get("anchor_check")
            self._geometry(dict(t=t, pose="ok" if T_WC is not None else "missing",
                                window=fr.dbg["window"]), t)
