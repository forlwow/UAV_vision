"""单窗关联参考。点选、投影、暂存和复核共享同一份曝光位姿与角点。"""
from functools import partial

import numpy as np

from .association_edges import check_boundary
from .guidance_boxes import _box, _contains, _iou, _pane_quad


def _pose(sensors):
    p = np.asarray(sensors.get("p"), dtype=float)
    rot = np.asarray(sensors.get("R"), dtype=float)
    if (sensors.get("pose_ok") is not True or sensors.get("reset")
            or p.shape != (3,) or not np.isfinite(p).all() or rot.shape != (3, 3)
            or not np.allclose(rot.T @ rot, np.eye(3), atol=1.e-5) or np.linalg.det(rot) > 0):
        raise ValueError("bad_pose")
    return p.copy(), rot.copy(), (sensors.get("world_id"), sensors.get("reset_id"))


class PaneReference:
    """只用已确认的观测更新长期参考。预测给出检索范围，不能代替测量。"""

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

    def _stage_reference(self, out, pane, cur, gray, p, rot, t, previous_counts):
        """本拍测到四角后暂存新参考，保留 review 拒绝时所需的旧值。"""
        previous = (self.box, self.quad, self.p, self.rot, self.stamp, self.outline_image,
                    self.seed, self.seed_z, self.seed_age, *previous_counts)
        edges = None
        if "edge_confidence" in pane:
            out["edge_confidence"] = pane["edge_confidence"]
            if "disputed_index" not in pane and not pane.get("temporary_seed"):
                edges = np.multiply(pane["edge_confidence"], pane["edge_polarity"])
            if pane.get("edge_recovered"):
                out["edge_recovered"] = True
        recovered = any(pane.get(k) for k in ("temporary_seed", "hint_remeasured", "boundary_restored", "native_retry"))
        self._pending = (previous, pane.get("search_seed", False), edges, pane.get("inner_margin"),
                         pane.get("temporary_seed", False), recovered)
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
        for name in ("temporary_seed", "hint_remeasured", "boundary_restored", "native_retry"):
            if pane.get(name):
                out[name] = True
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

    def review(self, stamp, fit_reason, *, limited=False):
        """在写入深度和三维锚点前，复核本拍暂存的二维跟踪参考。"""
        if self._pending is None or self.stamp != stamp:
            return False
        (previous, search_seed, edges, margin, temporary, recovered), self._pending = self._pending, None
        # 复搜本身不能制造下一次复搜的依据，原种子仅保留到原来的截止时刻。
        if not temporary or self._hint is None or stamp-self._hint[0] > .40+1.e-9:
            self._hint = None
        if limited:
            # 弱票只允许保留本次复测的短时图，不能凭它建立或续期原窗参考。
            self.seed, self.seed_z, self.seed_age = previous[6:9]
            self.update_depth = False
        # 已有同框实测、四边双目同极性的完整拟合可保留当拍图。受限时仍不能
        # 改写身份、极性、射线和深度，单纯积累或新来源补测也不能替换原图。
        keep_image = not (recovered and limited) or (temporary and fit_reason == "fit")
        if fit_reason in ("fit", "collect") and keep_image:
            self._hint = None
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
        if (search_seed and not self._stereo_only and not recovered
                and (fit_reason == "stereo_bias" or self.update_depth and fit_reason in
                     ("disparity_conflict", "current_view_conflict"))):
            self._hint = stamp, self.outline_image, np.float32(self.quad)
        elif (temporary and self._hint is not None and self.update_depth
              and fit_reason in ("disparity_conflict", "current_view_conflict")):
            # 当前独立框和同极性四边都已实测。允许换光流起点，不能重置首次复搜的时刻。
            self._hint = self._hint[0], self.outline_image, np.float32(self.quad)
        # 角点冲突不能改写可信图像、曝光位姿、点选参考及其计数。
        (self.box, self.quad, self.p, self.rot, self.stamp, self.outline_image,
         self.seed, self.seed_z, self.seed_age, self.misses, self.without_quad) = previous
        # 本拍确有轮廓。既不刷新身份，也不把深度不一致误记成未检测到四角。
        self.misses += 1
        self.prev = self.flow_box = None
        self.update_depth = False
        return False

    def boundary_check(self, sensors, cfg):
        """只给投影重搜比较同框实体边。光流、弱票和被拒的深度都不能写入极性参考。"""
        # 首次精解之后由原有世界锚与当前视角复核，不再以等深近似判断内外沿。
        if (self.quad is None or self.world_quad is not None or len(self._edge_history) < 2 or self._identity_hits < 2
                or self.seed_z is None or self.stamp is None):
            return None
        p, rot, origin = _pose(sensors)
        t = sensors.get("t")
        if origin != self.origin or t is None or not self.stamp < t:
            return None
        projected = self._project_points(self.quad, p, rot)
        if projected is None:
            return None
        (s, a), (_, b) = self._edge_history[:2]
        prior = np.where(a*b > 0., np.sign(a)*np.minimum(abs(a), abs(b)), 0.)
        recent = (self.stamp == self._last_supported == s and self._edge_prior(t, cfg) is not None
                  and self.without_quad <= 2 and self._guard(np.r_[projected.min(0), projected.max(0)],
                                                             p, rot, strict=True))
        return partial(check_boundary, projected=projected, prior=prior, cfg=cfg, recent=recent)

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
