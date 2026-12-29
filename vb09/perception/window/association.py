"""离线单窗关联。用曝光时刻的相对位姿预测已选框，只用当帧实测轮廓给出四角。"""
import numpy as np

from .guidance_boxes import _box, _contains, _iou, _pane_quad, pane_candidates, projected_match, spans_row
from .pane_competition import (inner_outline, partial_outline, projected_row, supported_divider,
                               unpartitioned_row, weak_fragments, weak_row)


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


def _pose(sensors):
    p = np.asarray(sensors.get("p"), dtype=float)
    rot = np.asarray(sensors.get("R"), dtype=float)
    if (sensors.get("pose_ok") is not True or sensors.get("reset")
            or p.shape != (3,) or not np.isfinite(p).all() or rot.shape != (3, 3)
            or not np.allclose(rot.T @ rot, np.eye(3), atol=1.e-5) or np.linalg.det(rot) > 0):
        raise ValueError("bad_pose")
    return p.copy(), rot.copy(), (sensors.get("world_id"), sensors.get("reset_id"))


class Association:
    """一次人工点选绑定一格窗。坐标系与 GuidanceObserver 一致，像素系右下前。"""

    def __init__(self, camera):
        self.camera = tuple(camera)
        w, h, self.f, cx, cy, _ = camera
        self.pp = np.array([cx, cy])
        self.size = (w, h)
        self.box = self.quad = self.world_quad = None
        self._pending = None
        self.update_depth = False

    def bind(self, box, sensors, raw_quad=None, click_px=None, *, outline_image=None, boundary_candidates=()):
        b = _box(box)
        if np.any(b[:2] < 0) or np.any(b[2:] > self.size):
            raise ValueError("bad_box")
        self.p, self.rot, self.origin = _pose(sensors)
        self.quad = None
        if raw_quad is not None:
            q = _pane_quad(raw_quad, self.size)
            if not np.allclose(b, np.r_[q.min(0), q.max(0)]):
                raise ValueError("box_quad_mismatch")
            self.quad = q.copy()
        self.box = b.copy()
        self.click = None if click_px is None else np.asarray(click_px, float).copy()
        if self.click is not None and (self.click.shape != (2,)
                                       or not np.all((b[:2] < self.click) & (self.click < b[2:]))):
            raise ValueError("bad_aim")
        self.prev = self.flow_box = None
        self.outline_image = outline_image
        self._boundary_candidates = []
        self._inner_margin = None
        if self.quad is not None and self.click is not None:
            for q in boundary_candidates[:2]:
                candidate = _pane_quad(q, self.size)
                if _contains(candidate, self.click):
                    self._boundary_candidates.append(candidate.copy())
        self.misses = self.without_quad = 0
        self.stamp = sensors.get("t")
        self.world_quad = self.world_stamp = None
        self._last_supported = self._pending = self._hint = None
        self._keyframes = []
        self._edge_history = []
        self._identity_hits = 0
        self._stereo_only = False
        self.z = 8.  # 只给初始像素投影使用，不能充当双目距离。
        self.update_depth = True
        self.seed, self.seed_z, self.seed_age = None, None, 0
        if self.quad is not None:
            self._save_rays()

    def review(self, stamp, fit_reason, *, limited=False):
        """在写入深度和三维锚点前，复核本拍暂存的二维跟踪参考。"""
        if self._pending is None or self.stamp != stamp:
            return False
        (previous, followed, edges, margin), self._pending = self._pending, None
        self._hint = None
        if limited:
            # 弱票只允许保留本次复测的短时图，不能凭它建立或续期原窗参考。
            self.seed, self.seed_z, self.seed_age = previous[6:9]
            self.update_depth = False
        if fit_reason in ("fit", "collect"):
            # 初始化候选所关联的图像已经替换。只有经深度复核的换边可保留其内沿位置。
            self._boundary_candidates.clear()
            if self.update_depth and not self._stereo_only:
                if margin is not None:
                    self._inner_margin = margin
                self._last_supported = stamp
                self._identity_hits = min(2, self._identity_hits + 1)
                if edges is not None:
                    # 只留最近一秒内经几何核验的独立检测。短时双目票不写入此处。
                    self._edge_history = [(stamp, edges)] + [
                        (s, e) for s, e in self._edge_history if 0. < stamp-s <= 1.+1.e-9]
                else:
                    self._edge_history = []
            return True
        # 同一圈边短暂测距/投影不一致时，只保留光流搜索种子。它不含
        # 深度、位姿和三维锚。下次搜索仍由最后可信观测投影，时限也从该拍算。
        if (followed and self.update_depth and not self._stereo_only
                and fit_reason in ("disparity_conflict", "current_view_conflict")):
            self._hint = stamp, self.outline_image, np.float32(self.quad)
        # 角点冲突不能改写可信图像、曝光位姿、点选参考及其计数。
        (self.box, self.quad, self.p, self.rot, self.stamp, self.outline_image,
         self.seed, self.seed_z, self.seed_age, self.misses, self.without_quad) = previous
        # 本拍确有轮廓。既不刷新身份，也不把深度不一致误记成未检测到四角。
        self.misses += 1
        self.prev = self.flow_box = None
        self.update_depth = False
        return False

    def _edge_prior(self, t, cfg):
        """仅记录连续两次经几何复核、有检测支持的同格四边，按边分别保留极性。"""
        if len(self._edge_history) < 2:
            return None
        (recent, a), (older, b) = self._edge_history[:2]
        if (not older < recent < t or t-older > min(1., cfg.lost_timeout)+1.e-9
                or t-recent > .60+1.e-9):
            return None
        return np.where(a*b > 0., np.sign(a)*np.minimum(abs(a), abs(b)), 0.)

    def _save_rays(self, z=None):
        # 冻结参考曝光的视点、四条射线与该视点的深度，独立于上一帧预测。
        rays = np.column_stack(((self.quad - self.pp) / self.f, np.ones(4)))
        self.seed = self.p, rays @ self.rot.T
        self.seed_z, self.seed_age = z, 0

    def _seed_depth(self, z):
        if self.seed is None:
            return
        origin, rays = self.seed
        if self.seed_z is None:
            # 首次双目深度可能晚于点击。用当前相机的等深面与原中心射线
            # 求交，保留原点选方向，不能直接拿下一帧的四角替换它。
            optical = self.rot[:, 2]
            cosine = rays.mean(0) @ optical
            if cosine > 0.:
                distance = (z + (self.p - origin) @ optical) / cosine
                if distance > 0.:
                    self.seed_z = distance
        elif (self.seed_age >= 10 and np.linalg.norm(origin - self.p) > .05
              and self._guard(self.box, self.p, self.rot, strict=True)):
            # 跨多帧移动后才更新等深近似，且新轮廓和深度须同时吻合旧参考。
            # 单次离群深度可以影响逐帧预测，不能污染长期身份参考。
            expected_z = (origin + self.seed_z * rays.mean(0) - self.p) @ self.rot[:, 2]
            if abs(z - expected_z) <= .20 * expected_z:
                self._save_rays(z)

    def depth(self, z):
        # 只配对刚保存的曝光位姿。漏角时的粗深度不能写回旧四角的坐标系。
        if self.update_depth and not self._stereo_only and z is not None and np.isfinite(z) and z > 0:
            self.z = float(z)
            self._seed_depth(self.z)

    def _project_points(self, uv, p, rot):
        rays = np.column_stack(((uv - self.pp) / self.f, np.ones(len(uv))))
        xyz = (rays * self.z @ self.rot.T + self.p - p) @ rot
        if np.any(xyz[:, 2] <= 0.):
            return None
        return xyz[:, :2] / xyz[:, 2:] * self.f + self.pp

    def _world_pixels(self, corners, p, rot):
        xyz = (corners - p) @ rot
        if np.any(xyz[:, 2] <= 0.):
            return None
        return xyz[:, :2] / xyz[:, 2:] * self.f + self.pp

    def anchor(self, corners_world_m, stamp):
        """只接纳与本次同窗实测四角对得上的精解。局部补角、歧义帧不续期。"""
        if (self.box is None or self.quad is None or not self.update_depth or self._stereo_only
                or stamp is None or stamp != self.stamp or not np.isfinite(stamp)
                or self.world_stamp is not None and stamp <= self.world_stamp):
            return False
        corners = np.asarray(corners_world_m, dtype=float)
        if corners.shape != (4, 3) or not np.isfinite(corners).all():
            return False
        uv = self._world_pixels(corners, self.p, self.rot)
        if uv is None or np.linalg.norm(uv - self.quad, axis=1).max() > 12.:
            return False
        self.world_quad, self.world_stamp = corners.copy(), stamp
        # 只有检测框支持并通过本拍几何复核的精解才能替换关键帧。投影给出
        # 关键帧上的光流起点，避免将逐拍跟边的亚像素偏差一直传给下一拍。
        if (self.outline_image is not None and self._last_supported == stamp
                and self._identity_hits >= 2 and self._pending is None):
            key = stamp, self.world_quad, self.outline_image, np.float32(uv)
            self._keyframes = [key] + self._keyframes[:1]
        if self.seed_z is None:
            self._seed_depth((corners.mean(0) - self.p) @ self.rot[:, 2])
        return True

    def _project(self, p, rot, stamp=None):
        corners = self.quad
        if corners is None:  # 仅作检索范围，永远不把外接框顶点作为四角返回。
            a, b, c, d = self.box
            corners = np.array([[a, b], [c, b], [c, d], [a, d]])
        if (self.world_quad is not None and stamp is not None
                and 0. <= stamp - self.world_stamp <= .60 + 1.e-9):
            uv = self._world_pixels(self.world_quad, p, rot)
        else:
            uv = self._project_points(corners, p, rot)
        if uv is not None and np.all(np.ptp(uv, axis=0) > 0):
            return np.r_[uv.min(0), uv.max(0)]
        return None

    def project(self, sensors):
        """当前曝光时刻的预测范围。供局部找边使用，不能作为当帧测量。"""
        if self.box is None:
            return None
        p, rot, origin = _pose(sensors)
        if origin != self.origin or self.misses > 14:
            return None
        return self._project(p, rot, sensors.get("t"))

    @staticmethod
    def _same_extent(box, predicted, minimum=.80):
        ratio = (box[2:] - box[:2]) / (predicted[2:] - predicted[:2])
        return minimum <= ratio.min() and ratio.max() <= 1. / minimum

    def _guard(self, box, p, rot, strict=False):
        if self.seed is None:
            return True
        origin, rays = self.seed
        z = self.z if self.seed_z is None else self.seed_z
        uv = self._world_pixels(origin + z * rays, p, rot)
        if uv is None:
            return False
        ref = np.r_[uv.min(0), uv.max(0)]
        if strict:
            return self._same_extent(box, ref, .90) and _iou(box, ref) >= .80
        return self._same_extent(box, ref) and _iou(box, ref) >= .65

    def _verify_pane(self, b, pane, p, rot):
        if not self._guard(b, p, rot):
            return "ambiguous", None, None
        if self.quad is None and self.click is not None:
            xy = self._project_points(self.click[None], p, rot)
            if xy is None or not _contains(pane["raw_quad"], xy[0]):
                return "ambiguous", None, None
        return "yolo", b, pane

    def _trusted(self, b, predicted, p, rot):
        # 暂选框、单次点击和只靠光流维持的历史不能解除整排否决。
        # 更新射线时会清零 seed_age，已经确认的身份应保留到下一次人工选窗。
        return (self.seed is not None and self.seed_z is not None
                and (self.seed_age >= 2 or self._identity_hits >= 2)
                and self.without_quad <= 2 and self._same_extent(b, predicted, .90)
                and _iou(b, predicted) >= .80 and self._guard(b, p, rot, strict=True))

    def _partial_row(self, detections, b, predicted):
        """低分短框不能和另两条长框拼成贯穿整格的三联窗。"""
        boxes = np.asarray(detections["boxes"], dtype=float)
        scores = np.asarray(detections["scores"])
        # 竞争框的尺寸范围须与首次关联一致。拒绝投影或当帧实测任一处的歧义。
        if any(projected_match(boxes, scores, ref)[1] == "ambiguous" for ref in (predicted, b)):
            return False
        lo, hi = b[:2], b[2:]
        coverage = (np.minimum(hi, boxes[:, 2:]) - np.maximum(lo, boxes[:, :2])) / (hi-lo)
        keep = (scores >= .10) | (coverage.max(axis=1) >= .85)
        short = ((~keep) & (coverage.min(axis=1) >= .16) & (coverage.min(axis=1) <= .50)
                 & (coverage.max(axis=1) >= .65))
        # 低分短框若有当帧实测的分格线索，不可再当反光丢弃。直接验原轮廓，
        # 避免可点选候选的长宽比或整排筛选把真实窄格提前滤掉。
        for item in detections["items"]:
            if item.get("boundary") != "frame_outer":
                continue
            try:
                q = _pane_quad(item.get("polygon"), self.size)
            except (TypeError, ValueError):
                continue
            center = q.mean(0)
            if not np.all((lo < center) & (center < hi)):
                continue
            measured = np.r_[q.min(0), q.max(0)]
            if any(_iou(measured, box) >= .45 for box in boxes[short]):
                return False
            span = (np.minimum(hi, measured[2:]) - np.maximum(lo, measured[:2])) / (hi-lo)
            if .16 <= span.min() <= .50 and span.max() >= .65:
                return False
        if spans_row(boxes[keep], lo, hi):
            return False
        # 仅允许一条没有实测轮廓的弱错位框。两个同尺寸候选和强错位框仍否决。
        similar = [i for i, box in enumerate(boxes) if self._same_extent(box, b, .75)
                   and _iou(box, b) >= .35]
        if len(similar) > 1:
            return False
        return not similar or scores[similar[0]] < .10 or _iou(boxes[similar[0]], b) >= .80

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

    def _intact_row(self, detections, predicted, p, rot, t, cfg, gray, right, match):
        """低分内框只能降为短时双目票，永远不能借此建立或续期精锚。"""
        if (self._identity_hits < 2 or self.world_quad is None or self._last_supported is None
                or not 0. < t - self.world_stamp <= min(1., cfg.lost_timeout) + 1.e-9
                or not 0. < t - self._last_supported <= .60 + 1.e-9
                or "disputed_index" in match or match.get("temporary_seed")):
            return False
        return (self._row_geometry(self.world_quad, p, rot, match, cfg)
                and unpartitioned_row(detections, predicted, gray, right, match))

    def _row_geometry(self, world, p, rot, match, cfg, *, seed=False):
        """逐角复核视差和投影。早期等深射线可随里程计缓慢漂移，但不能跨过窗棂。"""
        world = np.asarray(world, float)
        if world.shape != (4, 3) or not np.isfinite(world).all():
            return False
        guess = self._world_pixels(world, p, rot)
        if guess is None:
            return False
        uv = np.asarray(match["raw_quad"])
        z = (world - p) @ rot[:, 2]
        dx = (uv - match["right_quad"])[:, 0]
        tolerance = min(12., (.125 if seed else .08) * np.min(np.ptp(guess, axis=0)))
        return (np.linalg.norm(uv-guess, axis=1).max() <= tolerance
                and abs(match["stereo_depth_m"] - z.mean()) <= max(cfg.max_anchor_shift_m, .05*z.mean())
                and np.max(np.abs(dx-self.f*self.camera[-1]/z)) <= cfg.max_disp_residual_px)

    def _continuous_row(self, detections, predicted, projected, p, rot, t, cfg, gray, right, match, world):
        """仅复测已连续跟上的整格。内框弱时保留短时观测，不让本拍替下一拍作证。"""
        if (self.seed is None or self.seed_z is None or self._last_supported != self.stamp
                or self.without_quad or self.misses or "disputed_index" in match or match.get("temporary_seed")
                or not 0. < t-self.stamp <= min(.40, cfg.lost_timeout)+1.e-9):
            return False
        # 须有足够多次独立曝光，四边在每张左右图中的同位置均为同极性。
        history = [(s, e) for s, e in self._edge_history if self.stamp-s <= cfg.lost_timeout+1.e-9]
        if (len(history) < cfg.min_hits or history[0][0] != self.stamp
                or self.stamp-history[-1][0]+1.e-9 < cfg.min_fit_span_s
                or min(match["edge_confidence"]) < .70
                or any(np.min(e * match["edge_polarity"]) < .70 for _, e in history)):
            return False
        b = np.asarray(match["box"])
        origin, rays = self.seed
        # 四边须吻合上一拍投影和长期点选射线。有精解时，还要逐个核对全部有效参照。
        if (not self._guard(b, p, rot) or not self._same_extent(b, predicted, .95)
                or np.min(b[2:]-b[:2]) < detections.get("min_box_px", 12.)
                or np.max(np.linalg.norm(match["raw_quad"]-projected, axis=1)) > cfg.max_reprojection_px
                or not self._row_geometry(origin+self.seed_z*rays, p, rot, match, cfg, seed=True)
                or self.world_quad is not None and (
                    not 0. < t-self.world_stamp <= min(1., cfg.lost_timeout)+1.e-9
                    or not self._row_geometry(self.world_quad, p, rot, match, cfg))
                or world is not None and not self._row_geometry(world, p, rot, match, cfg)):
            return False
        return unpartitioned_row(detections, predicted, gray, right, match, continuous=True)

    def _follow(self, left, right, gray, detections, predicted, p, rot, t, via, cfg,
                allow_stereo_follow, *, allow_partial=False, trusted_corners=None):
        """已选连排格才复测同一条边。真有两个同尺度候选时禁止用跟踪强行选一个。"""
        from .pane_follow import follow_pane, recover_chroma, recover_rim
        if (self.outline_image is None or self.quad is None or t is None or self.stamp is None
                or not 0. < t - self.stamp <= min(1., cfg.lost_timeout) + 1.e-9):
            return None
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
        if (match is None and allow_stereo_follow and self._hint is not None and via != "ambiguous"
                and self.seed is not None and self.seed_z is not None
                and 0. < t - self._hint[0] <= .40 + 1.e-9):
            match = follow_pane(self._hint[1:], gray, left, right, projected, self.camera, cfg)
            if match is not None:
                match["temporary_seed"] = True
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
                                or not self._partial_row(detections, b, predicted)):
            if (row and via == "ambiguous" and row_index is not None and not row_veto and not review_partial
                    and allow_stereo_follow and (allow_partial or trusted_corners is not None)
                    and self._continuous_row(detections, predicted, projected, p, rot, t, cfg, gray, right,
                                             match, trusted_corners)):
                match["weak_ambiguity_reason"] = "continuous_row"
                return "stereo", b, match
            if (row and allow_stereo_follow and allow_partial and trusted and not review_partial
                    and np.min(b[2:] - b[:2]) >= detections.get("min_box_px", 12.)
                    and self._intact_row(detections, predicted, p, rot, t, cfg, gray, right, match)):
                return "stereo", b, match
            return "ambiguous", None, None
        if (not self._same_extent(b, predicted, .87) or _iou(b, predicted) < .78
                or not self._guard(b, p, rot)
                or np.min(b[2:] - b[:2]) < detections.get("min_box_px", 12.)):
            return None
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
        return self._verify_pane(b, match, p, rot)

    def _review_fragments(self, left, right, gray, detections, predicted, p, rot, t, cfg,
                          trusted_corners, row_index=None):
        """精锁后独立复测低分残框。返回 None 时继续沿用原有强冲突处理。"""
        from .pane_follow import follow_pane
        boxes = np.asarray(detections["boxes"], float)
        if (self.outline_image is None or self.quad is None or self.stamp is None
                or self._last_supported is None or not 0. < t-self.stamp <= .60 + 1.e-9
                or not 0. < t-self._last_supported <= min(1., cfg.lost_timeout) + 1.e-9):
            return None
        if row_index is None:
            if (projected_match(boxes, detections["scores"], predicted)[1] != "ambiguous"
                    or not weak_fragments(detections, predicted, self.size)):
                return None
        elif trusted_corners is None or not weak_row(detections, predicted, self.size, row_index):
            return None
        # 近期锚点优先。曝光位姿下的长期精解、近期锚点和上一拍实测应指向同一格。
        # 任何一个来源矛盾都不能择优跳过，且不能仅凭逐帧跟踪解除冲突。
        recent = (self.world_quad is not None and 0. < t - self.world_stamp <= .60 + 1.e-9)
        reference = self._project_points(self.quad, p, rot)
        if reference is None:
            return None
        tolerance = min(12., .08 * np.min(predicted[2:] - predicted[:2]))
        guesses = []
        for world in (self.world_quad if recent else None, trusted_corners):
            if world is None:
                continue
            world = np.asarray(world, float)
            if world.shape != (4, 3) or not np.isfinite(world).all():
                return None
            guess = self._world_pixels(world, p, rot)
            if guess is None or np.linalg.norm(guess-reference, axis=1).max() > tolerance:
                return None
            guesses.append((guess, (world-p) @ rot[:, 2]))
        if not guesses or not self._trusted(predicted, predicted, p, rot):
            return None
        # 投影只给搜索起点；四条边及右目对应都重新测量。没有实测时不外推。
        diagnostics = {}
        if row_index is None:
            match = follow_pane((self.outline_image, np.float32(self.quad)), gray, left, right,
                                guesses[0][0], self.camera, cfg, True, diagnostics, self._edge_prior(t, cfg))
        else:
            # 到位前不能以缺测消歧。只允许用原精锁关键帧独立复测，首个得到的
            # 结果必须服从全部核对；不能用另一关键帧覆盖相矛盾的测量。
            for stamp, world, image, pixels in self._keyframes:
                if not 0. < t - stamp <= min(1., cfg.lost_timeout) + 1.e-9:
                    continue
                guess = self._world_pixels(world, p, rot)
                if guess is None or np.linalg.norm(guess-reference, axis=1).max() > tolerance:
                    return None
                match = follow_pane((image, pixels), gray, left, right, guess, self.camera, cfg, True, diagnostics)
                if match is not None:
                    guesses.append((guess, (world-p) @ rot[:, 2]))
                    match["keyframe_age_s"] = t - stamp
                    break
                if diagnostics.get("measured_stereo"):
                    return None
            else:
                return None
        min_iou = max(.45, detections.get("box_iou", .30))
        if match is None:
            if diagnostics.get("measured_stereo"):
                return None
            # 没有实测框可核对时，至少应符合操作者设定的投影重合度。两个
            # 不同深度的平面可能投影重合，另将上次测距变换至当前曝光作否决。
            ray = np.r_[(self.quad.mean(0) - self.pp) / self.f, 1.]
            expected = (self.p - p + self.z * (self.rot @ ray)) @ rot[:, 2]
            if (not any(score > 0. and _iou(x, predicted) >= min_iou
                        for x, score in zip(boxes, detections["scores"]))
                    or any(abs(expected - z.mean()) > max(cfg.max_anchor_shift_m, .05 * z.mean())
                           for _, z in guesses)):
                return None
            return "lost", None, None
        b = np.asarray(match["box"])
        uv = np.asarray(match["raw_quad"])
        dx = (uv - match["right_quad"])[:, 0]
        depth = match["stereo_depth_m"]
        if row_index is not None and ("disputed_index" in match or _iou(boxes[row_index], b) < min_iou
                                      or not self._partial_row(detections, b, predicted)
                                      or not weak_row(detections, b, self.size, row_index)):
            return None
        if (not self._trusted(b, predicted, p, rot)
                or np.min(b[2:] - b[:2]) < detections.get("min_box_px", 12.)
                or max(_iou(x, b) for x in boxes) < min_iou
                or spans_row(boxes, b[:2], b[2:]) or not np.isfinite(depth)
                or abs(depth - self.z) > max(.30, .15 * self.z)):
            return None
        for guess, z in guesses:
            if (np.linalg.norm(uv - guess, axis=1).max() > tolerance
                    or abs(depth - z.mean()) > max(cfg.max_anchor_shift_m, .05 * z.mean())
                    or np.max(np.abs(dx - self.f*self.camera[-1]/z)) > 1.5*cfg.max_disp_residual_px):
                return None
        return "stereo", b, match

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
                    followed = self._review_fragments(left, right, gray, detections, predicted,
                                                      p, rot, t, cfg, trusted_corners)
                elif (near_locked is True and allow_stereo_follow and out["via"] == "ambiguous"
                      and docked_until is None and t is not None):
                    index = projected_row(detections, predicted)
                    if index is not None:
                        followed = self._review_fragments(left, right, gray, detections, predicted,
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
            previous = (self.box, self.quad, self.p, self.rot, self.stamp, self.outline_image,
                        self.seed, self.seed_z, self.seed_age, *previous_counts)
            edges = None
            if "edge_confidence" in pane:
                out["edge_confidence"] = pane["edge_confidence"]
                if "disputed_index" not in pane and not pane.get("temporary_seed"):
                    edges = np.multiply(pane["edge_confidence"], pane["edge_polarity"])
                if pane.get("edge_recovered"):
                    out["edge_recovered"] = True
            self._pending = previous, pane.get("followed_edges", False), edges, pane.get("inner_margin")
            self._stereo_only = out["via"] == "stereo"
            if self._stereo_only:
                out["stereo_only"] = True
            if pane.get("weak_ambiguity_reason"):
                out["weak_ambiguity"] = True
                out["weak_ambiguity_reason"] = pane["weak_ambiguity_reason"]
            if pane.get("partial_review"):
                out["partial_review"] = True
            if pane.get("background_cut"):
                out["background_cut"] = True
            if pane.get("temporary_seed"):
                out["temporary_seed"] = True
            if "disputed_index" in pane:
                out["disputed_index"] = pane["disputed_index"]
            if "keyframe_age_s" in pane:
                out["keyframe_age_s"] = pane["keyframe_age_s"]
            if self.outline_image is not None:
                self.outline_image = gray
            self.box, self.p, self.rot, self.stamp = cur.copy(), p, rot, t
            self.quad = np.asarray(pane["raw_quad"])
            if self.seed is None or pane.get("boundary_reselected"):
                if pane.get("boundary_reselected"):
                    out["boundary_reselected"] = True
                self._save_rays()
            elif not self._stereo_only and not out.get("partial_review"):
                self.seed_age += 1
            self.update_depth = not out.get("partial_review")
            out["raw_quad"], out["track"] = pane["raw_quad"], pane["track"]
            if pane.get("corner_source") == "stereo_lines":
                out["followed_edges"] = pane.get("followed_edges", False)
                for key in ("corner_source", "right_quad", "stereo_depth_m"):
                    out[key] = pane[key]
        if self.quad is not None:
            self.prev, self.flow_box = gray, cur.copy()
        out["box"] = cur.tolist()
        return out
