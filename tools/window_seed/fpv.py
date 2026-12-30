"""独立窗户目标的离线入口。Unity 台架与本地双目清单共用同一检测、点选和手动交接路径。"""
from collections import deque
from copy import deepcopy
import math
from time import perf_counter
from uuid import uuid4

import numpy as np

from vb09.perception.window.association import Association
from vb09.perception.window.guidance_boxes import pane_candidates, pick_pane, spans_grid
from vb09.perception.window.guidance_image import GuidanceObserver
from vb09.perception.window.guidance import _fit_conflict
from vb09.perception.window.mission import WindowMission, _CONFLICTS, _VALID_FIT, plane_distance
from vb09.perception.window.pane_lines import stereo_pane
from vb09.perception.window.settings import WindowSettings
from .inspection_worker import InspectionWorker, OperatorInterrupt
from .track_hint import TrackHint, checked_hint
from .trial_log import TrialLog


def _selection_panes(eligible):
    """只给单格编号。多格外圈仍参与暂选框的冲突检查。"""
    singles, grids = [], []
    for pane in pane_candidates(eligible):
        group = grids if spans_grid(eligible["boxes"], pane["box"]) else singles
        group.append(pane)
    return singles, grids


class WindowTrial:
    """输入校正图和同一时钟的传感器采样。模拟命令只返回给调用方，不连接机载服务。"""

    def __init__(self, camera, detector, settings, output, *, dry_run):
        self.mission = WindowMission(settings, dry_run=dry_run)
        self.camera, self.detector, self.settings = tuple(camera), detector, settings
        w, h, f, cx, cy, baseline = self.camera
        if (type(w) is not int or type(h) is not int or not np.isfinite(camera).all()
                or f <= 0. or not 0. < baseline <= 1. or not (0 <= cx < w and 0 <= cy < h)):
            raise ValueError("bad_camera")
        self.task = uuid4().hex
        self.seq = self.t = self.snapshot = None
        self._boxes = []
        self.pending = deque()
        self._reset()
        self.log = TrialLog(output, settings, camera, self.task, getattr(detector, "spec", None),
                            dry_run=dry_run is True)
        self.log.event(None, None, "start", stage="PATROL")

    def __enter__(self):
        return self

    def __exit__(self, kind, exc, traceback):
        try:
            self.log.event(self.seq, self.t, "end", stage=self.mission.stage,
                           reason=str(exc) if exc else self.mission.reason)
        finally:
            self.log.close()

    def _reset(self):
        self.pending.clear()
        self.received = -1
        self._selection_pair = None
        self.hint = self.chosen = self.association = self.observer = self.snapshot = None
        if self.mission.stage != "MANUAL":
            self.detector.reset(self.task, self.mission.attempt)

    def _current_selection(self, x, y, seq):
        return (self.snapshot is not None and self.mission.stage == "SELECT" and seq == self.seq
                and type(seq) is int and np.isfinite([x, y]).all())

    def preview_click(self, x, y, seq):
        """只查当前显示帧，不绑定、不更新历史。局部双目找边不能覆盖明确的单格冲突。"""
        if not self._current_selection(x, y, seq):
            return None
        eligible = self.snapshot[0]
        choice = pick_pane(eligible, (x, y))
        if choice and choice["raw_quad"] is not None:
            return choice
        for pane in pane_candidates(eligible):
            x1, y1, x2, y2 = pane["box"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                return None
        local = stereo_pane(*self._selection_pair, self.camera, eligible, click_px=(x, y),
                            cfg=self.settings.geometry())
        if local and spans_grid(eligible["boxes"], local["box"]):
            return None
        return local or choice

    def click(self, x, y, seq):
        """只允许从显示帧点选。选窗永远不会直接启动引导。"""
        if not self._current_selection(x, y, seq):
            self.log.event(self.seq, self.t, "click_rejected", reason="stale_selection")
            return False
        eligible, sensors = self.snapshot
        choice = self.preview_click(x, y, seq)
        if choice is None:
            self.log.event(seq, self.t, "click_rejected", reason="ambiguous_or_missing", xy=[x, y])
            return False
        quad, box = choice["raw_quad"], choice["box"]
        self.association = Association(self.camera)
        image = None
        # 独窗的插件角也可能在内外沿跳变，保留点击图供下一拍双目复测。
        if quad is not None:
            import cv2
            image = cv2.cvtColor(self._selection_pair[0], cv2.COLOR_BGR2GRAY)
        self.association.bind(box, sensors, raw_quad=quad, click_px=(x, y), outline_image=image,
                              boundary_candidates=choice.get("boundary_candidates", ()))
        self.hint = TrackHint(self.settings.lost_timeout, choice["track"], self.t)
        self.observer = GuidanceObserver(self.camera, self.settings.geometry())
        self.mission.select(self.t)
        self.pending.clear()
        self.snapshot = self._selection_pair = None
        # HUD 编号仅标识点击瞬间的单格，不复用巡检插件可能换号的 track_id。
        singles, _ = _selection_panes(eligible)
        self.chosen = next((i for i, p in enumerate(singles, 1)
                            if np.array_equal(p["raw_quad"], quad)), None)
        self.log.event(seq, self.t, "select", xy=[x, y], candidate=self.chosen,
                       corner_source=choice.get("corner_source", "plugin" if quad is not None else None),
                       selection="tentative" if quad is None else "pane", raw_quad=quad,
                       support_index=choice["index"], track=choice["track"],
                       attempt=self.mission.attempt, box=box, stage="OBSERVE")
        return True

    def _detect(self, left, sensors, right):
        meta = dict(v=1, task_id=self.task, attempt_id=self.mission.attempt,
                    calib_id=self.log.calib, seq=self.seq, t_cap=self.t,
                    size=list(self.camera[:2]), view="left_rect", four_corners=True,
                    waypoint_id="offline" if self.mission.observation_mode is True else "live", sector_index=0)
        hint = self.hint.request(self.association, sensors) if self.hint else {}
        meta.update(hint)
        # 建立三维锚点后走原有精锁复核，已不会使用兼容补角。原投影仍交给插件。
        if ("projected_box" in hint and self.association.world_quad is not None
                and (isinstance(self.detector, InspectionWorker) or getattr(self.detector, "remote", False))):
            meta["_skip_selected_refit"] = True
        result = self.detector.detect(left, meta)
        pairs = [(b, s) for b, s in zip(result["boxes"], result["scores"])
                 if min(b[2]-b[0], b[3]-b[1]) >= self.settings.min_box_px and s >= self.settings.conf]
        frame = dict(seq=self.seq, t=self.t, boxes=[b for b, _ in pairs], scores=[s for _, s in pairs],
                     via="search", box=None, raw_quad=None, track=None, obs=None, fit_reason="unselected",
                     plugin_hint=hint)
        # 检测窗、点击快照和后续关联共用过滤结果。原输出独立保留在检测日志。
        eligible = dict(boxes=frame["boxes"], scores=frame["scores"], items=result["items"],
                        min_box_px=self.settings.min_box_px, box_iou=self.settings.box_iou,
                        size=self.camera[:2])
        if self.association is None:
            frame["panes"], frame["blocked_grids"] = _selection_panes(eligible)
        else:
            if self.settings.corner_refit != "off" and result.get("hint_candidates"):
                quad = checked_hint(hint, eligible, result["hint_candidates"])
                frame["hint_eligible"] = quad is not None
                if quad is not None:
                    eligible["hint_quad"] = quad

            def local_pane(predicted):
                cfg = self.observer.fit.cfg
                return stereo_pane(left, right, self.camera, eligible, projected_box=predicted, cfg=cfg,
                                   boundary_check=self.association.boundary_check(sensors, cfg))

            # K 后等待交接时允许在当前候选框内重测双目边，但仍不接受无框启动。
            guiding = self.mission.stage in ("APPROACH", "DOCKED")
            tracking = guiding or self.mission.stage == "PENDING"
            reacquire = not tracking and self.association.without_quad > 0
            docked_until = (self.mission.last_seen + self.settings.hover_recovery_s
                            if self.mission.stage == "DOCKED" else None)
            support = self.mission.pane_support(sensors)
            item = self.association.match(left, eligible, sensors, local_pane=local_pane,
                                          right=None if reacquire else right, cfg=self.observer.fit.cfg,
                                          allow_stereo_follow=guiding, docked_until=docked_until, **support)
            guide = self.mission.control
            locked = guide is not None and guide.control.lock_valid(self.t)
            measured = item["via"] == "yolo" or (guiding and item["via"] == "stereo")
            checking = guide is not None and guide.rechecking
            # 两目均能看到同一整格时才积累远距观测。首次精锁后禁止退回粗引导。
            far_guide = (self.mission.stage in ("OBSERVE", "READY", "PENDING", "APPROACH")
                         and not checking and (guide is None or guide.control.identity is None)
                         and not locked and item["via"] == "yolo" and item["raw_quad"] is not None
                         and not item.get("partial_review") and not item.get("weak_ambiguity")
                         and not item.get("stereo_only"))
            identity_review = bool(checking and locked and self.mission.stage == "APPROACH"
                                   and not self.mission.brake_waiting and item["via"] == "yolo"
                                   and not item.get("partial_review") and not item.get("weak_ambiguity")
                                   and not item.get("stereo_only") and item.get("corner_source") == "stereo_lines")
            fragments = item.get("weak_ambiguity_reason") == "continuous_row"
            obs, detail = self.observer.observe(left, right, sensors,
                                                item["box"] if measured else None,
                                                item["raw_quad"] if measured else None, locked=locked,
                                                coarse_range=self.mission.stage in ("OBSERVE", "READY", "PENDING"),
                                                far_guide=far_guide,
                                                review_only=bool(fragments or item.get("partial_review")),
                                                identity_review=identity_review,
                                                docked_plugin=self.mission.stage == "DOCKED" and item["via"] == "yolo",
                                                corner_source=item.get("corner_source"),
                                                right_quad=item.get("right_quad"),
                                                disputed_index=item.get("disputed_index"),
                                                followed_edges=tracking and item.get("followed_edges", False),
                                                remeasure=measured and not checking and item["raw_quad"] is None)
            for key in ("R", "quality", "world_id", "reset_id", "reset", "pose_t"):
                if key in sensors:
                    obs[key] = sensors[key]
            # 复核放宽只对当时已锁定的原窗生效。到达控制端时会再查一次时效和几何。
            if (identity_review and obs.get("recheck_eligible") and detail["fit_reason"] == "fit"
                    and self.mission._stereo_measurement(dict(item, **detail))):
                obs["identity_only"] = True
            # 跟边结果先交给双目几何复核。被拒的边不能刷新后续检测所用的编号和深度。
            limited = bool(fragments or item.get("partial_review") or obs.get("coarse_only")
                           or identity_review and obs.get("recheck_eligible"))
            # 同一张图可以同时有合格的独立单帧深度和受限的远距联合解。
            # 前者仍按 collect 维护二维搜索基准，后者不更新插件提示、精锁或三维锚点。
            strict_range = bool(far_guide and obs.get("far_guide") and detail.get("far_strict_range"))
            reviewed = self.association.review(self.t, detail["fit_reason"], limited=limited and not strict_range)
            if measured and (strict_range or not limited) and detail["fit_reason"] in ("fit", "collect"):
                self.association.depth(obs.get("z"))
                if not limited and not checking and not item.get("weak_ambiguity") and "corners_world_m" in detail:
                    detail["anchor_updated"] = self.association.anchor(detail["corners_world_m"], self.t)
            frame.update(item)
            frame.update(detail, obs=obs)
            if self.hint:
                self.hint.update(frame, result["items"], self.camera[:2], reviewed and not limited,
                                 guiding and self.mission._stereo_measurement(frame))
        return result, frame, eligible

    def _deliver(self, frame, delay):
        self.pending.append((self.t + delay, frame))
        # 每拍仅最新帧可参与控制，更早的同拍新鲜帧只供核对身份。
        keep, incoming = deque(), []
        dropped = 0
        for due, packet in self.pending:
            if packet["seq"] <= self.received or self.t - packet["t"] > self.settings.max_age_s + 1.e-9:
                dropped += 1
            elif due <= self.t + 1.e-9:
                incoming.append(packet)
            else:
                keep.append((due, packet))
        self.pending = keep
        if not incoming:
            return None, dropped, ()
        packet = incoming[-1]
        self.received = packet["seq"]
        return packet, dropped + len(incoming) - 1, tuple(incoming[:-1])

    def step(self, left, right, sensors, seq, delay_s=0., keys=""):
        start = perf_counter()
        t = sensors["t"]
        if (type(seq) is not int or seq < 0 or not math.isfinite(t) or t < 0
                or not math.isfinite(delay_s) or delay_s < 0
                or self.seq is not None and (seq <= self.seq or t <= self.t)):
            raise ValueError("bad_capture_order_or_delay")
        self.seq, self.t = seq, t
        mission = self.mission
        before = mission.stage
        previous_identity = mission.last_identity
        was_rechecking = bool(mission.control and mission.control.rechecking)
        if mission.operator(keys, sensors, self._boxes):
            try:
                self._reset()
            except RuntimeError as exc:
                self.log.event(seq, t, "error", detail=str(exc))
                mission.hold("plugin_unavailable")
        if keys:
            self.log.event(seq, t, "keys", keys=keys, before=before, after=mission.stage,
                           attempt=mission.attempt)
        frame = dict(seq=seq, t=t, boxes=[], scores=[], via="off", box=None, raw_quad=None,
                     track=None, obs=None, fit_reason="inactive")
        detection = dict(boxes=[], scores=[], items=[])
        packet, rejected, auxiliary = None, 0, ()
        self.snapshot = self._selection_pair = None
        if mission.stage in ("MANUAL", "HOLD"):
            cmd = mission.update(sensors, None)
        elif not mission.valid_pose(sensors):
            cmd = mission.hold("invalid_pose")
        elif any(not isinstance(img, np.ndarray) or img.shape != (self.camera[1], self.camera[0], 3)
                 or img.dtype != np.uint8 for img in (left, right)):
            cmd = mission.hold("bad_stereo_size")
        else:
            try:
                detection, frame, eligible = self._detect(left, sensors, right)
                if _fit_conflict(frame.get("obs") or {}, mission.cfg):
                    frame["fit_reason"] = "stereo_bias"
                # 只传已提交的曝光编号和时刻。不可提前查看送达时间或在途识别结果。
                requests = tuple((q["seq"], q["t"]) for _, q in self.pending)
                packet, rejected, auxiliary = self._deliver(frame, delay_s)
                conflict = frame["via"] == "ambiguous" or frame["fit_reason"] in _CONFLICTS
                if frame.get("partial_review"):
                    # 第一次局部轮廓立即刹停。等待第二票时，当前局部框不能放行迟到包。
                    # 若本拍没有送达包且两目独立测全四边，只保留限时首票，不重置计时。
                    conflict = (conflict or mission.control is None or not mission.control.rechecking
                                or (mission.control.first_match is not None and packet is not None)
                                or frame["fit_reason"] != "fit" or not mission._stereo_measurement(frame))
                if frame.get("weak_ambiguity_reason") == "continuous_row":
                    mission.prediction_after = mission.motion_after = t
                visible = (frame.get("weak_ambiguity_reason") != "continuous_row"
                           and not conflict and frame["raw_quad"] is not None
                           and frame["fit_reason"] in _VALID_FIT)
                # 当前画面只能否决，不能给控制器提前送达新证据。危险图即使随后
                # 因网络延迟被丢弃，也不能在下一个空拍恢复旧窗位的运动。
                unsafe = None
                if (mission.stage in ("PENDING", "APPROACH", "DOCKED") and frame["via"] in ("yolo", "stereo")
                        and frame["obs"] and frame["obs"].get("seen")):
                    unsafe = mission.unsafe(frame["obs"])
                if unsafe:
                    cmd = mission.hold(unsafe)
                else:
                    mission.veto_prediction(frame)
                    veto = bool(rejected) or conflict or not visible and frame["via"] != "lost"
                    cmd = mission.update(sensors, packet, visible_pane=visible,
                                         visible_conflict=conflict, auxiliary=auxiliary, requests=requests,
                                         preview_ambiguous=frame["via"] == "ambiguous" and not rejected,
                                         prediction_veto=veto)
            except OperatorInterrupt:
                mission.operator("m", sensors, self._boxes)
                self._reset()
                self.log.event(seq, t, "keys", keys="m", before=before, after=mission.stage,
                               attempt=mission.attempt, during_inference=True)
                cmd = mission.update(sensors, None)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                self.log.event(seq, t, "error", detail=str(exc))
                cmd = mission.hold("observation_error")
        self._boxes = frame["boxes"]
        if mission.stage == "SELECT" and np.linalg.norm(sensors["v"]) <= .16:
            self.snapshot = deepcopy((eligible, sensors))
            self._selection_pair = left.copy(), right.copy()
        if mission.stage == "HOLD":
            self.pending.clear()
        if before != mission.stage:
            self.log.event(seq, t, "stage", before=before, stage=mission.stage, reason=mission.reason)
        # 来自控制器本拍实际消费的证据，和新曝光但尚未送达的 frame["obs"] 分开。
        control = mission.control.control if mission.control is not None else None
        tracking = mission.stage in ("APPROACH", "DOCKED")
        state = dict(frame, attempt=mission.attempt, stage=mission.stage, reason=mission.reason,
                     landmark=mission.landmark.status(),
                     chosen=self.chosen, command=cmd, hits=mission.hits, target_m=self.settings.target_m,
                     lock_valid=bool(tracking and control and control.lock_valid(t)),
                     lock_age_s=t - control.lock[0] if tracking and control and control.lock is not None else None,
                     visible_age_s=None if mission.last_visible is None else t - mission.last_visible,
                     identity_age_s=None if mission.last_identity is None else t - mission.last_identity,
                     plane_m=plane_distance(frame["obs"]), rejected=rejected,
                     auxiliary_seqs=[other["seq"] for other in auxiliary],
                     source_seq=None if packet is None else packet["seq"],
                     source_via=None if packet is None else packet["via"],
                     age_ms=None if packet is None else round(1000.*(t-packet["t"]), 3))
        state["evidence"] = self._evidence(frame, packet, cmd, control, tracking, t,
                                           previous_identity, was_rechecking)
        self.log.frame(state, sensors, detection, 1000.*(perf_counter()-start), delay_s)
        return state

    def _evidence(self, frame, packet, cmd, control, tracking, now, previous_identity, was_rechecking):
        """观测质量、控制授权和到位票分别记录，避免把预览图当作已消费的证据。"""
        mission = self.mission
        delivered = packet or {}
        obs = delivered.get("obs") or {}
        measured = delivered.get("raw_quad") is not None
        usable = measured and delivered.get("fit_reason") in _VALID_FIT
        if not usable:
            geometry = "rejected" if packet else "missing"
        elif obs.get("coarse_only"):
            geometry = "coarse_only"
        elif obs.get("identity_only"):
            geometry = "identity_only"
        elif obs.get("precise"):
            geometry = "precise"
        else:
            geometry = "fit" if obs.get("center") is not None else "range"
        moving = bool(any(cmd["v"]) or cmd["yaw_rate"])
        first_vote = bool(tracking and mission.control.first_match_at == now)
        completed = bool(tracking and was_rechecking and not mission.control.rechecking)
        return dict(review_budget_s=mission._evidence_timeout(),
                    review_anchor_active=mission.review_wait.enabled,
                    preview_partial=bool(frame.get("partial_review")),
                    source_partial=bool(delivered.get("partial_review")),
                    source_far_baseline=bool(obs.get("far_guide") or cmd.get("far_consensus")),
                    source_consensus=bool(cmd.get("far_consensus")),
                    source_strict_range=bool(delivered.get("far_strict_range")),
                    source_edge_recovered=bool(delivered.get("edge_recovered")),
                    source_geometry=geometry, source_reason=delivered.get("fit_reason"),
                    identity_refreshed=bool(tracking and mission.last_identity is not None
                                            and mission.last_identity != previous_identity),
                    first_vote=first_vote, pair_confirmed=completed,
                    lock_updated=bool(tracking and control.identity and control.identity[0] == now),
                    rechecking=bool(tracking and mission.control.rechecking),
                    brake_waiting=mission.brake_waiting, resume_limited=mission.resume_limited,
                    motion_requested=moving, arrival_votes=control.arrival_votes if tracking else 0,
                    arrived=mission.stage == "DOCKED")
