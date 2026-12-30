"""离线单窗关联。用曝光时刻的相对位姿预测已选框，只用当帧实测轮廓给出四角。"""
import numpy as np

from . import association_rows as rows
from .association_edges import same_shape, single_support
from .association_reference import PaneReference, _pose
from .guidance_boxes import _box, _iou, _pane_quad, pane_candidates, projected_match, spans_row
from .pane_competition import inner_outline, partial_outline, projected_row, supported_divider


def _flow(previous, gray, box):
    """短时丢框仅在窗框多侧的往返光流一致时外推一个像素框。"""
    import cv2
    x1, y1, x2, y2 = np.rint(box).astype(int)
    mask = np.zeros_like(previous)
    cv2.rectangle(mask, (x1-4, y1-4), (x2+4, y2+4), 255, -1)
    dx, dy = (x2-x1)//5, (y2-y1)//5
    cv2.rectangle(mask, (x1+dx, y1+dy), (x2-dx, y2-dy), 0, -1)
    pts = cv2.goodFeaturesToTrack(previous, 100, .006, 5, mask=mask, blockSize=5)
    if pts is None or len(pts) < 8:
        return None
    after, ok, err = cv2.calcOpticalFlowPyrLK(previous, gray, pts, None)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, previous, after, None)
    keep = ((ok[:, 0] > 0) & (valid[:, 0] > 0) & (err[:, 0] < 20)
            & (np.linalg.norm((back - pts)[:, 0], axis=1) < .65))
    if keep.sum() < 8:
        return None
    offsets = (after - pts)[:, 0][keep]
    shift = np.median(offsets, axis=0)
    support = pts[:, 0][keep][np.linalg.norm(offsets - shift, axis=1) < 2.]
    if (len(support) < max(8, .60 * len(offsets)) or np.linalg.norm(shift) > 24
            or np.any(np.ptp(support, axis=0) < .40 * (box[2:] - box[:2]))):
        return None
    return box + np.tile(shift, 2)


class Association(PaneReference):
    """一次人工点选绑定一格窗。坐标系与 GuidanceObserver 一致，像素系右下前。"""

    def _identify(self, detections, predicted, p, rot):
        def trusted(b):
            return self._trusted(b, predicted, p, rot)

        # 先在预测的原窗内找当帧实测四角。即使 YOLO 同时给出整扇、半扇和
        # 多格合并框，唯一同窗轮廓也可以独立完成关联。编号只作插件提示。
        nearby, matches = False, []
        for pane in pane_candidates(detections, trusted=trusted):
            b = np.asarray(pane["box"])
            iou = _iou(b, predicted)
            nearby |= iou >= .35
            if iou >= .60 and self._same_extent(b, predicted):
                matches.append((b, pane))
        if nearby:
            if len(matches) != 1:
                return "ambiguous", None, None
            b, pane = matches[0]
            return self._verify_pane(b, pane, p, rot)

        # 缺角只能短时借用尺寸与位置都吻合的当帧框。始终相对上一次实测
        # 四角复核，禁止从多个逐次缩小的框链式更新到局部或漂向相邻窗。
        boxes = [_box(b) for b in detections["boxes"]]
        idx, via = projected_match(boxes, detections["scores"], predicted)
        if idx is None:
            return via, None, None
        b = boxes[idx]
        if spans_row(boxes, b[:2], b[2:]):
            return "ambiguous", None, None
        if (not self._same_extent(b, predicted, .85) or _iou(b, predicted) < .70
                or np.min(b[2:] - b[:2]) < detections.get("min_box_px", 12.)):
            return "lost", None, None
        if not self._guard(b, p, rot):
            return "ambiguous", None, None
        return "tentative", b, None

    def _verify_local(self, pane, detections, predicted, p, rot):
        """局部双目测量只能补原窗，不能借邻窗、合框或预测框重选。"""
        if pane.get("boundary_veto"):
            return "ambiguous", None, None
        try:
            b = _box(pane["box"])
            q = _pane_quad(pane["raw_quad"], self.size)
            right = _pane_quad(pane["right_quad"], self.size)
            depth = float(pane["stereo_depth_m"])
            index = pane["index"]
            if (pane["corner_source"] != "stereo_lines" or not np.isfinite(depth) or depth <= 0.
                    or not isinstance(index, (int, np.integer)) or not 0 <= index < len(detections["boxes"])
                    or detections["scores"][index] <= 0
                    or not np.allclose(b, np.r_[q.min(0), q.max(0)])
                    or np.min(b[2:] - b[:2]) < detections.get("min_box_px", 12.)
                    or _iou(b, predicted) < .60 or not self._same_extent(b, predicted)
                    or spans_row(detections["boxes"], b[:2], b[2:])):
                return "ambiguous", None, None
        except (ValueError, KeyError, TypeError, IndexError, OverflowError):
            return "ambiguous", None, None
        local = dict(pane, raw_quad=q.tolist(), right_quad=right.tolist(), track=None,
                     stereo_depth_m=depth)
        return self._verify_pane(b, local, p, rot)

    def _remeasure_return(self, pane, local_pane, detections, predicted, p, rot, t, cfg):
        """交接前漏一拍又检出原格时，用当前双目独立复测，拒绝跨格拼角。"""
        if (self.without_quad != 1 or self._identity_hits < 2 or self._last_supported is None
                or t is None or not 0. < t-self._last_supported <= min(.6, cfg.lost_timeout)+1.e-9
                or not self._trusted(np.asarray(pane["box"]), predicted, p, rot)):
            return None
        boxes = np.asarray(detections["boxes"], float)
        index, via = projected_match(boxes, detections["scores"], predicted)
        if via != "yolo" or index != pane["index"]:
            return None
        local = local_pane(predicted.copy())
        if local and local.get("boundary_veto"):
            return "ambiguous", None, None
        if not local or local.get("index") != index:
            return None
        via, box, measured = self._verify_local(local, detections, predicted, p, rot)
        if (via != "yolo" or not self._trusted(box, predicted, p, rot)
                or _iou(box, np.asarray(pane["box"])) < .90
                or _iou(box, boxes[index]) < max(.60, detections.get("box_iou", .30))):
            return None
        # 至少一条完整边的两端要与插件一致，并用此前的实测深度排除另一层轮廓。
        close = np.linalg.norm(np.asarray(measured["raw_quad"])-pane["raw_quad"], axis=1) <= 2.
        origin, rays = self.seed
        expected = (origin - p + self.seed_z * rays.mean(0)) @ rot[:, 2]
        if (not np.any(close & np.roll(close, 1)) or expected <= 0.
                or abs(measured["stereo_depth_m"]-expected) > max(.30, .10 * expected)):
            return None
        return via, box, measured

    def _select_boundary(self, match, projected, predicted, left, right, gray, detections, p, rot, cfg):
        """在首次有效测距前比较同格的边界假设。原始候选与替代候选都要实测。"""
        from .pane_follow import follow_pane
        from .pane_hypotheses import inner_margin, same_hypothesis
        # 只在首个有效量距前重选同格的棱。两条候选链都要实测成功，
        # 任一眼不支持或有两个竞争解时保留几何首选。原窗的身份复核仍照常执行。
        alternatives = []
        for q in self._boundary_candidates:
            guess = self._project_points(q, p, rot)
            if guess is None:
                continue
            other = follow_pane((self.outline_image, np.float32(q)), gray, left, right,
                                guess, self.camera, cfg)
            if (other is not None and same_hypothesis(left, right, match, other, self.quad, q,
                                                     guess, detections, cfg, self.camera[2])):
                alternatives.append((other, guess))
        if len(alternatives) == 1:
            original = match["raw_quad"]
            match, projected = alternatives[0]
            match["inner_margin"] = inner_margin(original, match["raw_quad"])
            predicted = np.r_[projected.min(0), projected.max(0)]
            match["boundary_reselected"] = True
        return match, projected, predicted

    def _follow(self, left, right, gray, detections, predicted, p, rot, t, via, cfg,
                allow_stereo_follow, *, allow_partial=False, trusted_corners=None):
        """已选连排格才复测同一条边。真有两个同尺度候选时禁止用跟踪强行选一个。"""
        from .pane_follow import follow_pane, recover_chroma, recover_rim
        if (self.outline_image is None or self.quad is None or t is None or self.stamp is None
                or not 0. < t - self.stamp <= min(1., cfg.lost_timeout) + 1.e-9):
            return None
        row_index = None
        review_partial = row_veto = hidden_partial = False
        if via == "ambiguous":
            boxes = np.asarray(detections["boxes"], dtype=float)
            if projected_match(boxes, detections["scores"], predicted)[1] == "ambiguous":
                return "ambiguous", None, None
            row_index = projected_row(detections, predicted)
            row_veto = row_index is not None and supported_divider(detections, self.size, row_index)
            if row_veto and not (allow_stereo_follow and allow_partial):
                return "ambiguous", None, None
            # 未获交接或没有近期同窗依据时，任何局部实测仍有否决权。
            for item in pane_candidates(detections):
                box = np.asarray(item["box"])
                center = np.asarray(item["raw_quad"]).mean(0)
                if (_iou(box, predicted) >= .35 and
                        (self._same_extent(box, predicted) or
                         np.all((predicted[:2] < center) & (center < predicted[2:])))):
                    review_partial = True
                    break
            if (not review_partial and allow_stereo_follow and allow_partial
                    and inner_outline(detections, predicted, self.size)):
                # 初选阶段被整排大框遮掉的局部轮廓仍有否决权。只有双目实测
                # 完整外框并且断口纹理来自后方时，才能消除这一类冲突。
                review_partial = hidden_partial = True
            if review_partial and (not allow_partial or not allow_stereo_follow or self._identity_hits < 2
                                   or self._last_supported is None
                                   or not 0. < t-self._last_supported <= min(.60, cfg.lost_timeout)+1.e-9
                                   or not self._trusted(predicted, predicted, p, rot)):
                return None
        projected = self._project_points(self.quad, p, rot)
        if projected is None:
            return None
        prior = self._edge_prior(t, cfg) if allow_stereo_follow and not allow_partial else None
        diagnostics = {}
        match = None
        if t - self.stamp <= .60 + 1.e-9:
            match = follow_pane((self.outline_image, np.float32(self.quad)), gray, left, right,
                                projected, self.camera, cfg, allow_stereo_follow, diagnostics, prior)
        if (self._boundary_candidates and match is not None and not allow_stereo_follow
                and self._last_supported is None and self.seed_age == 0 and via != "ambiguous"):
            match, projected, predicted = self._select_boundary(
                match, projected, predicted, left, right, gray, detections, p, rot, cfg)
        if match is None and allow_stereo_follow and via != "ambiguous" and self.without_quad <= 2:
            # 只在未测得双目四边时换第二张关键帧。各自独立投影与测量，
            # 不拼接不同初值的角点，不用另一张结果覆盖明确的同窗冲突。
            for stamp, world, image, pixels in self._keyframes:
                if not 0. < t - stamp <= min(1., cfg.lost_timeout) + 1.e-9:
                    continue
                guess = self._world_pixels(world, p, rot)
                if guess is None:
                    continue
                match = follow_pane((image, pixels), gray, left, right, guess, self.camera, cfg, True, None, prior)
                if match is None:
                    continue
                depth = (world.mean(0) - p) @ rot[:, 2]
                shift = np.linalg.norm(match["raw_quad"] - guess, axis=1).max()
                if not (shift <= min(12., .08 * np.min(np.ptp(guess, axis=0)))
                        and abs(match["stereo_depth_m"] - depth) <= max(.30, .15 * depth)
                        and self._trusted(np.asarray(match["box"]), predicted, p, rot)):
                    return "ambiguous", None, None
                match["keyframe_age_s"] = t - stamp
                break
        if (match is None and self._hint is not None and via != "ambiguous"
                and self._last_supported == self.stamp and not diagnostics.get("measured_stereo")
                and self._trusted(predicted, predicted, p, rot)
                and 0. < t - self._hint[0] <= .40 + 1.e-9):
            seed = follow_pane(self._hint[1:], gray, left, right, projected, self.camera, cfg)
            if (seed is not None and "disputed_index" not in seed and min(seed["edge_confidence"]) >= .70
                    and same_shape(seed["raw_quad"], projected, cfg)
                    and np.min(self._edge_history[0][1]*seed["edge_polarity"]) >= .70
                    and single_support(detections, predicted, np.asarray(seed["box"]), self.size) is not None):
                match = dict(seed, temporary_seed=True)
        # 色差复测只填补当前整格缺失。_identify 已有唯一同格四角时，保留原有的
        # 跟边和插件顺序，不让额外一次换边覆盖实测轮廓或躲过双目冲突。
        if (match is None and allow_stereo_follow and allow_partial and via in ("lost", "tentative")
                and diagnostics.get("measured_stereo") and self._trusted(predicted, predicted, p, rot)):
            # 需有唯一检测框和近期同窗支持。色差不能独立解决分格或补替缺失的当前帧检测。
            boxes = np.asarray(detections["boxes"], float)
            idx, _ = projected_match(boxes, detections["scores"], predicted)
            if (self._last_supported is not None and 0. < t-self._last_supported <= .60+1.e-9
                    and idx is not None and _iou(boxes[idx], predicted) >= max(.60, detections.get("box_iou", .30))):
                try:
                    match = recover_chroma(gray, left, right, diagnostics["tracked_quad"], projected, self.camera, cfg)
                except (ValueError, np.linalg.LinAlgError):
                    match = None
        if (match is None and trusted_corners is not None and prior is not None
                and "tracked_quad" in diagnostics and self._trusted(predicted, predicted, p, rot)):
            # 精锁只核对范围和深度。使用本拍左图实测四边重找右图，仍须经过下方同格竞争检查。
            world = np.asarray(trusted_corners, float)
            if world.shape == (4, 3) and np.isfinite(world).all():
                reference = self._world_pixels(world, p, rot)
                if reference is not None:
                    try:
                        match = recover_rim(gray, left, right, diagnostics["tracked_quad"], reference,
                                            (world-p) @ rot[:, 2], prior, self.camera, cfg)
                    except (ValueError, np.linalg.LinAlgError):
                        match = None
        if (match is None and allow_stereo_follow and allow_partial and self.world_quad is None
                and 0 < self.without_quad <= 2
                and via in ("lost", "tentative") and "tracked_quad" not in diagnostics
                and self._last_supported == self.stamp and self._trusted(predicted, predicted, p, rot)):
            prior = self._edge_prior(t, cfg)
            if (prior is not None and min(abs(prior)) >= .70
                    and single_support(detections, predicted, predicted, self.size) is not None):
                # 金字塔混叠时只在原分辨率重试。三角往返一致才定位搜索带，左右四线均重测。
                retry = follow_pane((self.outline_image, np.float32(self.quad)), gray, left, right,
                                    projected, self.camera, cfg, True, native=True)
                if (retry is not None and "disputed_index" not in retry
                        and same_shape(retry["raw_quad"], projected, cfg)
                        and np.min(prior*retry["edge_polarity"]) >= .70
                        and np.count_nonzero(np.asarray(retry["edge_confidence"]) >= .70) >= 3
                        and single_support(detections, predicted, np.asarray(retry["box"]), self.size) is not None):
                    match = dict(retry, native_retry=True)
        if match is None:
            return None
        b = np.asarray(match["box"])
        trusted = self._trusted(b, predicted, p, rot)
        if review_partial:
            # 只认当前两目重新测得的完整四边。裁短轮廓不能填角、修改深度或续期。
            depth = match["stereo_depth_m"]
            origin, rays = self.seed
            expected = (origin - p + self.seed_z * rays.mean(0)) @ rot[:, 2]
            tolerance = min(12., .08 * np.min(predicted[2:] - predicted[:2]))
            if (not trusted or "disputed_index" in match or not np.isfinite(depth)
                    or expected <= 0. or abs(expected - depth) > max(.30, .08 * expected)
                    or np.max(np.linalg.norm(np.asarray(match["raw_quad"]) - projected, axis=1)) > tolerance
                    or spans_row(boxes, b[:2], b[2:])):
                return None
            margin = self._inner_margin
            if margin is not None:
                history = self._edge_prior(t, cfg)
                # 身份证据来自两条竖框。两条横边仍须通过当拍跟边和断口检验。
                if (history is None or min(match["edge_confidence"][1::2]) < .70
                        or np.min((history * match["edge_polarity"])[1::2]) < .70):
                    margin = None
            partial = partial_outline(detections, predicted, gray, right, match, inner_margin=margin)
            if partial is None:
                return None
            index, background = partial
            if _iou(boxes[index], b) < max(.60, detections.get("box_iou", .30)):
                return None
            if hidden_partial:
                # 没有通过初选的局部框不能独立作为复核票。旧记录仅作否决，
                # 上右下左每一边都要两次同极性历史和本次左右实测支持。
                prior = self._edge_prior(t, cfg)
                if (not background or prior is None or min(match["edge_confidence"]) < .70
                        or np.min(prior * match["edge_polarity"]) < .70):
                    return None
            match["index"] = index
            # 只有当拍独立整框、两目实测四边和截短处更远的纹理同时成立，
            # 才使用完整测量。单独一条反射边或无纹理时仍只给受限复核票。
            if background:
                match["background_cut"] = True
            else:
                match["partial_review"] = True
        row = spans_row(detections["boxes"], b[:2], b[2:], confirmed=trusted)
        if row_veto or row and (not allow_stereo_follow or not trusted or match.get("temporary_seed")
                                or not rows.partial_row(self, detections, b, predicted)):
            if (row and via == "ambiguous" and row_index is not None and not row_veto and not review_partial
                    and allow_stereo_follow and (allow_partial or trusted_corners is not None)
                    and rows.continuous_row(self, detections, predicted, projected, p, rot, t, cfg, gray, right,
                                             match, trusted_corners)):
                match["weak_ambiguity_reason"] = "continuous_row"
                return "stereo", b, match
            if (row and allow_stereo_follow and allow_partial and trusted and not review_partial
                    and np.min(b[2:] - b[:2]) >= detections.get("min_box_px", 12.)
                    and rows.intact_row(self, detections, predicted, p, rot, t, cfg, gray, right, match)):
                return "stereo", b, match
            return "ambiguous", None, None
        if (not self._same_extent(b, predicted, .87) or _iou(b, predicted) < .78
                or not self._guard(b, p, rot)
                or np.min(b[2:] - b[:2]) < detections.get("min_box_px", 12.)):
            return None
        return self._verify_support(detections, predicted, p, rot, t, via, cfg, b, match,
                                    trusted=trusted, row=row, review_partial=review_partial,
                                    allow_stereo_follow=allow_stereo_follow)

    def _verify_support(self, detections, predicted, p, rot, t, via, cfg, b, match, *,
                        trusted, row, review_partial, allow_stereo_follow):
        """区分有检测框支持的测量与短时双目复测，后者不能更新原窗参考。"""
        support = [(float(_iou(b, _box(x))), i) for i, x in enumerate(detections["boxes"])
                   if detections["scores"][i] > 0.]
        overlap = max(support)[0] if support else 0.
        if match.get("temporary_seed") and (overlap < max(.60, detections.get("box_iou", .30))
                                             or not self._trusted(b, predicted, p, rot)):
            return None
        if row or overlap < max(.45, detections.get("box_iou", .30)):
            # 只允许交接后、近期已核验的同格在短暂漏检时用双目独立复测。
            # 两目四边均须实测，当前双目深度须符合上次检测框支持的量距。
            # 有明确歧义、相近竞争框、用户主动收紧门限时不能沿此支路绕过。
            if (not allow_stereo_follow or self._last_supported is None
                    or not 0. < t - self._last_supported <= min(1., cfg.lost_timeout) + 1.e-9
                    or not trusted or .45 <= overlap < detections.get("box_iou", .30)):
                return ("ambiguous", None, None) if row else None
            if not row and (via != "lost" or overlap >= .45
                            or any(score >= .35 and self._same_extent(_box(detections["boxes"][i]),
                                                                      predicted, .75)
                                   for score, i in support)):
                return None
            depth = match["stereo_depth_m"]
            if not np.isfinite(depth) or abs(depth - self.z) > max(.30, .15 * self.z):
                return ("ambiguous", None, None) if row else None
            return "stereo", b, match
        if via == "ambiguous":
            similar = [_box(detections["boxes"][i]) for overlap, i in support
                       if overlap > .42 and self._same_extent(_box(detections["boxes"][i]), predicted)]
            if (any(_iou(a, b2) < .5 for a in similar for b2 in similar)
                    or self.seed_z is None or not self._guard(b, p, rot, strict=True)):
                return None
        if not review_partial:
            match["index"] = max(support)[1]
        if (trusted and not row and not review_partial and via != "ambiguous"
                and "disputed_index" not in match and not match.get("temporary_seed")
                and self.stamp == self._last_supported and min(match["edge_confidence"]) >= .70):
            # 只让直接跟住已确认四边的当前检测图参与短时复搜。是否保存由三维复核决定。
            prior = self._edge_prior(t, cfg)
            if (prior is not None and np.min(prior*match["edge_polarity"]) >= .70
                    and same_shape(match["raw_quad"], self._project_points(self.quad, p, rot), cfg)
                    and single_support(detections, predicted, b, self.size) == match["index"]):
                match["search_seed"] = True
        return self._verify_pane(b, match, p, rot)

    def match(self, left, detections, sensors, *, local_pane=None, right=None, cfg=None,
              allow_stereo_follow=False, docked_until=None, stable_pane=False, trusted_corners=None,
              near_locked=False):
        import cv2
        self._pending = None
        self._stereo_only = False
        out = dict(box=None, raw_quad=None, via="lost", track=None)
        if self.box is None:
            return out
        p, rot, origin = _pose(sensors)
        t = sensors.get("t")
        long_gap = self.misses > 14
        # 到位后由控制层给定同窗复核截止时刻。超过通常的丢帧上限只保留
        # 已确认的原窗检索范围，不能用旧图跟边、无框预测或暂选框重新绑定。
        if origin != self.origin or long_gap and not (
                allow_stereo_follow and self._last_supported is not None and self.quad is not None
                and docked_until is not None and np.isfinite(docked_until)
                and t is not None and self.stamp is not None and self.stamp < t <= docked_until + 1.e-9):
            self.box = self.prev = None
            return out
        if left.shape != (self.size[1], self.size[0], 3):
            raise ValueError("bad_image")
        gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        predicted = self._project(p, rot, t)
        self.update_depth = False
        cur = pane = None
        if predicted is not None:
            out["via"], cur, pane = self._identify(detections, predicted, p, rot)
            followed = None
            if (allow_stereo_follow and docked_until is None and out["via"] in ("lost", "tentative")
                    and inner_outline(detections, predicted, self.size)):
                out["via"], cur, pane = "ambiguous", None, None
            if (right is None and local_pane is not None and not allow_stereo_follow
                    and cfg is not None and out["via"] == "yolo" and pane is not None):
                followed = self._remeasure_return(pane, local_pane, detections, predicted, p, rot, t, cfg)
            elif not long_gap and right is not None and cfg is not None:
                if (stable_pane is True and allow_stereo_follow and out["via"] == "ambiguous"
                        and docked_until is not None and np.isfinite(docked_until)
                        and t is not None and t <= docked_until + 1.e-9):
                    followed = rows.review_fragments(self, left, right, gray, detections, predicted,
                                                      p, rot, t, cfg, trusted_corners)
                elif (near_locked is True and allow_stereo_follow and out["via"] == "ambiguous"
                      and docked_until is None and t is not None):
                    index = projected_row(detections, predicted)
                    if index is not None:
                        followed = rows.review_fragments(self, left, right, gray, detections, predicted,
                                                          p, rot, t, cfg, trusted_corners, index)
                        if followed is None:
                            followed = "ambiguous", None, None
                if followed is None:
                    trusted = (stable_pane is True and docked_until is not None and np.isfinite(docked_until)
                               and t is not None and t <= docked_until + 1.e-9)
                    followed = self._follow(left, right, gray, detections, predicted, p, rot, t,
                                            out["via"], cfg, allow_stereo_follow,
                                            allow_partial=docked_until is None,
                                            trusted_corners=trusted_corners if trusted else None)
                elif followed[0] != "ambiguous":
                    out["weak_ambiguity"] = True
                    out["weak_ambiguity_reason"] = ("fragment_keyframe" if docked_until is None
                                                     else "fragment_stereo" if followed[2] is not None
                                                     else "fragment_no_measurement")
            if followed is not None:
                out["via"], cur, pane = followed
            elif local_pane is not None and out["via"] in ("lost", "tentative"):
                local = local_pane(predicted.copy())
                if local is not None:
                    out["via"], cur, pane = self._verify_local(local, detections, predicted, p, rot)
            if long_gap and pane is None:
                cur = None
            # 跟边失效后重新找线可能从内沿跳到外沿。近时的投影只用来
            # 拒绝突变，不能代替测量或把新边写回上一帧的跟踪参考。
            if (pane is not None and self.outline_image is not None and self.world_quad is not None
                    and t is not None and self.stamp is not None and 0. < t - self.stamp <= .60 + 1.e-9
                    and np.max(np.abs((cur[2:]-cur[:2]) - (predicted[2:]-predicted[:2]))) > 18.
                    and not self._same_extent(cur, predicted, .925)):
                out["via"], cur, pane = "ambiguous", None, None
                out.pop("weak_ambiguity", None)
                out.pop("weak_ambiguity_reason", None)
        previous_counts = self.misses, self.without_quad
        self.misses = self.misses + 1 if cur is None else 0
        self.without_quad = self.without_quad + 1 if pane is None else 0
        if (out["via"] == "tentative" and self.quad is not None and self.without_quad <= 2
                and (t is None or self.stamp is not None and 0. < t - self.stamp <= .60 + 1.e-9)):
            out["via"] = "yolo"
        if (out["via"] == "lost" and predicted is not None and not out.get("weak_ambiguity")
                and self.misses <= 3 and self.prev is not None):
            cur = _flow(self.prev, gray, self.flow_box)
            if cur is not None:
                out["via"] = "flow"
        self.prev = self.flow_box = None
        if cur is None:
            return out
        if (np.any(cur[:2] < 0) or np.any(cur[2:] > self.size)
                or np.min(cur[2:] - cur[:2]) < 12.):
            out["via"] = "lost"
            return out
        if pane is not None:
            self._stage_reference(out, pane, cur, gray, p, rot, t, previous_counts)
        if self.quad is not None:
            self.prev, self.flow_box = gray, cur.copy()
        out["box"] = cur.tolist()
        return out
