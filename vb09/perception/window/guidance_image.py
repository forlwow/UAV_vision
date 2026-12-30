"""离线单窗引导的图像入口。只消费调用方已选中并关联到同一格窗的左框和四角。"""
from copy import copy
from math import atan2, degrees

import numpy as np

from .coarse_fit import FarGuide
from .guidance_fit import GuidanceFit, slant_gap_deg
from .guidance_boxes import _iou
from .edges import refine_corners
from .edge_alignment import measure_segments, review_segments
from .edge_review import review_crossbar
from .stereo import coarse_range_measurement, match_window, remeasure_sides, review_single_corner
from .plugin import _match
from .pane_rim import RimReview
from .temporal import CornerHistory, _link
from .tracker import _check_quad


_MAX_SLANT_GAP_DEG = 8.  # 上下边的透视方向与拟合法向不符时，舍弃本次平面。


def _slant(gray, box, f, cx, support=None):
    """由上下两条线的斜率差估计斜视方向，只作取景依据。"""
    import cv2
    x, y = (box[:2] + box[2:]) * .5
    w, h = box[2:] - box[:2]
    a, t = max(0, int(x - .7*w)), max(0, int(y - .79*h))
    roi = gray[t:int(y + .79*h), a:int(x + .7*w)]
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(roi)[0]
    if lines is None:
        return None
    choices = [[], []]
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        span = abs(x2 - x1)
        if span < .38*w or abs(a + .5*(x1 + x2) - x) > .31*w:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) > .32:
            continue
        v = y1 + t + slope * (x - a - x1)
        if .27*h < abs(v - y) < .77*h:
            score = min(float(span) / w, 1.) - .9 * abs(abs(v - y) / h - .5)
            choices[int(v > y)].append((score, float(v), float(slope)))
    if not all(choices):
        return None
    (qt, vt, st), (qb, vb, sb) = [max(group, key=lambda e: e[0]) for group in choices]
    if support is not None:
        support.update(rows=np.array([vt, vb]), quality=min(qt, qb))
    slope = (sb - st) / (vb - vt)
    # 竖直窗框在像素列 u 上的投影高度 h(u) 与平面逆深度成正比。
    # slope = h'(x)/h(x)，恢复光轴处的高度 h(cx) 时须减去偏心项。
    normal = degrees(atan2(f * slope, 1. - (x - cx) * slope))
    return normal - degrees(atan2(x - cx, f))


def _stereo_band(left, right, box, fb):
    """窗框附近稀疏点的双向 LK 视差。排除窗心，避免将玻璃反射当作精定位。"""
    import cv2
    x, y = (box[:2] + box[2:]) * .5
    w, h = box[2:] - box[:2]
    mask = np.zeros_like(left)
    for dx, dy, value in ((.67*w, .70*h, 255), (.32*w, .33*h, 0)):
        cv2.rectangle(mask, (int(x-dx), int(y-dy)), (int(x+dx), int(y+dy)), value, -1)
    pts = cv2.goodFeaturesToTrack(left, 100, .005, 6, mask=mask, blockSize=5)
    if pts is None or len(pts) < 4:
        return None, 0
    kw = dict(winSize=(15, 15), maxLevel=2)
    to, valid, _ = cv2.calcOpticalFlowPyrLK(left, right, pts, None, **kw)
    back, valid2, _ = cv2.calcOpticalFlowPyrLK(right, left, to, None, **kw)
    diff = (pts - to)[:, 0]
    ds = diff[:, 0]
    keep = ((valid[:, 0] != 0) & (valid2[:, 0] != 0) & (np.abs(diff[:, 1]) < .7)
            & (np.linalg.norm((pts-back)[:, 0], axis=1) < .75) & (ds > 1.) & (ds < 40.))
    dd = ds[keep]
    if len(dd) < 4:
        return None, len(dd)
    d = np.median(dd)
    inliers = np.abs(dd - d) < max(.65, .12*d)
    n = int(inliers.sum())
    if n < max(4, .60*len(dd)):
        return None, n
    depth = float(fb / np.median(dd[inliers]))
    return (depth if 2. < depth < 20. else None), n


def _line_disparities(left, right, quad, right_quad, ds, cfg, *, conflicts=(), allow_missing=False):
    """复核实测右目交点。局部 NCC 不足时才补测，显式分歧不许被近似值覆盖。"""
    peer = np.asarray(right_quad, dtype=float)
    try:
        _check_quad(peer, left.shape[:2], cfg.min_edge_px)
    except ValueError:
        raise ValueError("stereo_line_conflict") from None
    dx, dy = (np.asarray(quad) - peer).T
    if np.max(np.abs(dy)) > min(2., cfg.max_y_px) or np.min(dx) < cfg.min_disp_px:
        raise ValueError("stereo_line_conflict")
    # NCC 明确反对的点不得补测。最多舍弃一个离群角，另外三角
    # 必须由本帧双目独立支持，且右目轮廓的四边均已测到。
    valid = [d if d is not None and abs(d-x) <= 1.6 else None for d, x in zip(ds, dx)]
    if sum(d is not None for d in valid) >= 3:
        return valid
    lk = _match(left, right, np.float32(quad), cfg)
    for i, (d, a, x) in enumerate(zip(ds, lk, dx)):
        if i not in conflicts and d is None and a is not None and abs(a-x) <= 1.6:
            valid[i] = (a+x)*.5
    if sum(d is not None for d in valid) < 3:
        # 仅缺测时转交分段复测。若右目交点否决了已有测量，不得换算法重试。
        if (allow_missing and not conflicts and
                all(v is not None or (d is None and a is None) for v, d, a in zip(valid, ds, lk))):
            return None
        raise ValueError("stereo_line_conflict")
    return valid


class GuidanceObserver:
    """同一选窗任务、标定和里程计原点独占，输入已校正 BGR 图像及曝光时刻的位姿。"""

    def __init__(self, camera, cfg=None):
        self.fit = GuidanceFit(camera, cfg)
        self.far = FarGuide(self.fit.camera, self.fit.cfg)
        self.history = CornerHistory(self.fit.cfg)
        self.rim = RimReview(self.fit.camera, self.fit.cfg)
        self.camera = self.fit.camera
        self._seed = None

    def _remeasure(self, left, gray, box, p, rot, stamp):
        """只在近期同格实测附近找四条真边。搜索初值、光流或缺失边都不能充当交点。"""
        if self._seed is None or self.history.previous is None:
            return None
        seen, corners = self._seed
        if seen != self.history.stamp or not 0. < stamp - seen <= min(.60, self.fit.cfg.lost_timeout) + 1.e-9:
            return None
        _, _, f, cx, cy, _ = self.camera
        xyz = (corners - p) @ rot
        if np.any(xyz[:, 2] <= 0.):
            return None
        seed = np.float32(xyz[:, :2] / xyz[:, 2:] * f + [cx, cy])
        _check_quad(seed, gray.shape, self.fit.cfg.min_edge_px)
        link = _link(self.history.previous, gray, seed)
        if link is None:
            return None
        tracked, _ = link
        _check_quad(tracked, gray.shape, self.fit.cfg.min_edge_px)
        uv, count = refine_corners(left, tracked)
        if (count != 4 or np.linalg.norm(uv - tracked, axis=1).max() > 2.
                or _iou(box, np.r_[uv.min(0), uv.max(0)]) < .70):
            return None
        _check_quad(uv, gray.shape, self.fit.cfg.min_edge_px)
        return uv

    def observe(self, left, right, sensors, box, quad=None, *, locked=False, remeasure=False,
                corner_source=None, right_quad=None, followed_edges=False, disputed_index=None,
                docked_plugin=False, coarse_range=False, review_only=False, identity_review=False,
                far_guide=False):
        """输入同格框和可选的实测四角。仅宿主明确确认本帧框身份后才允许局部重测。"""
        trial = self
        if review_only or identity_review:
            # 历史图、旧 View 及种子仅供读取。拟合在新列表上进行，不复制整幅图。
            trial = copy(self)
            trial.history = copy(self.history)
            trial.fit = copy(self.fit)
            trial.rim = copy(self.rim)
            trial.rim.fit = copy(self.rim.fit)
        far_guide = far_guide and trial is self and not locked and not docked_plugin
        obs, detail = trial._observe(left, right, sensors, box, quad, locked, remeasure, corner_source,
                                     right_quad, followed_edges, disputed_index, docked_plugin, coarse_range,
                                     far_guide)
        if trial is not self:
            if review_only or obs.get("recheck_eligible"):
                # 局部框和仅供复核身份的弱解不写回精解，即使本拍拟合出的四角完整。
                detail.pop("corners_world_m", None)
            else:
                self.history, self.fit, self.rim, self._seed = trial.history, trial.fit, trial.rim, trial._seed
        return obs, detail

    def _far_plane(self, obs, detail, p, rot, uv, peer, ds, z, *, weak):
        """只填补主拟合仍在积累的时段。当拍独立深度与拟合射线始终分开。"""
        far = self.far.add(dict(obs, z=z), p, rot, uv, peer, ds,
                           weak=weak, emit="center" not in obs)
        if far is None:
            # 主解已存在。单帧几何只供送达后在弱视差否决推进时复核侧移方向。
            if not weak and "center" in obs and not obs.get("precise") and not obs.get("coarse_only"):
                support = self.far.direction_support(obs["t"])
                if support is not None:
                    detail["far_support"] = support
            return False
        delta = far["center"] - p
        cam = delta @ rot
        normal = np.asarray(far["normal"]) @ rot
        obs.update(far, z=z, ray=(delta / np.linalg.norm(delta)).tolist())
        detail.update(fit_reason="fit", far_guide=True, coarse_only=True, center_cam=cam.tolist(),
                      normal_cam=normal.tolist(), slant_gap_deg=slant_gap_deg(cam, normal, obs["angle"]),
                      far_weak_frames=sum(flag for _, flag in self.far.samples))
        if not weak:
            # 主链本拍已经通过严格单帧，但尚在积累。仅保留原独立深度供二维关联。
            detail["far_strict_range"] = True
        return True

    def _observe(self, left, right, sensors, box, quad, locked, remeasure, corner_source, right_quad,
                 followed_edges, disputed_index, docked_plugin, coarse_range, far_guide):
        import cv2
        w, h, f, cx, cy, baseline = self.camera
        obs = {k: sensors.get(k) for k in ("t", "dt", "pose_ok", "p", "v", "yaw")}
        obs.update(seen=False, precise=False, hits=0)
        detail = dict(quad=None, center_cam=None, normal_cam=None, fit_reason="no_quad")
        if box is None or not obs["pose_ok"]:
            return obs, detail
        if left.shape != (h, w, 3) or right.shape != left.shape:
            raise ValueError("bad_image")
        box = np.asarray(box, dtype=float)
        if (box.shape != (4,) or not np.isfinite(box).all() or np.any(box[:2] < 0)
                or np.any(box[2:] > [w, h]) or np.min(box[2:] - box[:2]) < self.fit.cfg.min_edge_px):
            raise ValueError("bad_box")
        p = np.asarray(obs["p"], dtype=float)
        rot = np.asarray(sensors["R"], dtype=float)
        if (rot.shape != (3, 3) or p.shape != (3,) or not np.isfinite(p).all()
                or not np.allclose(rot.T @ rot, np.eye(3), atol=1.e-5)
                or np.linalg.det(rot) > 0):
            raise ValueError("bad_pose")
        gray, other = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (left, right)]
        xy = .5 * (box[:2] + box[2:]) - [cx, cy]
        ray = rot @ np.r_[xy / f, 1.]
        z, count = _stereo_band(gray, other, box, f*baseline)
        band_z = z
        support = {}
        obs.update(seen=True, angle=_slant(gray, box, f, cx, support), n=count,
                   box_ray=(ray / np.linalg.norm(ray)).tolist(), optical=rot[:, 2].tolist())
        if quad is not None or remeasure:
            previous_history = self.history.previous, self.history.stamp
            coarse_candidates = None
            try:
                if quad is None:
                    uv = self._remeasure(left, gray, box, p, rot, obs["t"])
                    if uv is None:
                        raise ValueError("no_quad")
                    stats = dict(refined_edges=4)
                elif corner_source == "stereo_lines":
                    # 两目已分别贴线。普通四角细化可能再次吸到外沿，使左右目取自不同边。
                    uv = np.asarray(quad, np.float32)
                    _check_quad(uv, gray.shape, self.fit.cfg.min_edge_px)
                    self.history.previous, self.history.stamp = (gray, uv.copy()), obs["t"]
                    stats = dict(refined_edges=4)
                else:
                    uv, stats = self.history.measure(left, np.asarray(quad, np.float32), obs["t"],
                                                     locked=locked, identified=True)
                conflicts, wide_flow = set(), []
                corner_review = None
                ds = match_window(left, right, uv, self.fit.cfg, self.camera, conflicts=conflicts,
                                  wide_flow=wide_flow)
                independent = None
                if (quad is not None and not conflicts and disputed_index is None and stats["refined_edges"] >= 3
                        and (corner_source != "stereo_lines" or right_quad is not None)):
                    samples = measure_segments(left, right, uv, self.camera, self.fit.cfg)
                    if np.isfinite(samples).any():
                        independent = samples
                        detail["segment_disp"] = [float(d) if np.isfinite(d) else None for d in samples]
                supplement = (independent is not None and not locked and not docked_plugin
                              and sum(d is not None for d in ds) < 3)
                if corner_source == "stereo_lines":
                    if disputed_index is not None:
                        if type(disputed_index) is not int or disputed_index not in range(4):
                            raise ValueError("stereo_line_conflict")
                        conflicts.add(disputed_index)
                        ds[disputed_index] = None
                    if conflicts:
                        detail["disputed_corners"] = sorted(conflicts)
                        if len(conflicts) > 1:
                            raise ValueError("stereo_line_conflict")
                    # 先按原顺序用右目交点和双向光流补足三角。分段只能救缺测，
                    # 不能抢先替换已通过复核的量测，或给自己的结果重复计票。
                    checked = _line_disparities(left, right, uv, right_quad, ds, self.fit.cfg,
                                                conflicts=conflicts, allow_missing=supplement)
                    if checked is not None:
                        ds, supplement = checked, False
                if supplement:
                    segments = review_segments(left, right, uv, ds, independent, self.camera, self.fit.cfg,
                                               peer=right_quad if corner_source == "stereo_lines" else None)
                    if segments is not None:
                        ds, independent = segments, None
                        detail["segment_used"] = True
                    elif corner_source == "stereo_lines":
                        raise ValueError("stereo_line_conflict")
                if corner_source == "stereo_lines":
                    if followed_edges and not locked and not conflicts and support.get("quality", 1.) < .85:
                        # 横档只剩短段时右眼可能保留更长的同一条边。先按行核实，再比较支持长度；
                        # 不拿已有平面的法向反选，也不放宽最终的方向门限。
                        other_box = np.r_[np.min(right_quad, axis=0), np.max(right_quad, axis=0)]
                        peer_support = {}
                        angle = _slant(other, other_box, f, cx, peer_support)
                        if (angle is not None and peer_support["quality"] >= .90
                                and peer_support["quality"] > support["quality"] + .10
                                and np.max(abs(peer_support["rows"]-support["rows"])) <= min(1.5, self.fit.cfg.max_y_px)):
                            dx = .5 * (other_box[0] + other_box[2]) - cx
                            detail["left_slant_deg"] = obs["angle"]
                            obs["angle"] = angle + degrees(atan2(dx, f) - atan2(xy[0], f))
                    if ((coarse_range or far_guide) and not locked and not docked_plugin
                            and not conflicts and quad is not None):
                        coarse_candidates = [ds]
                    revised = remeasure_sides(gray, other, uv, right_quad, ds, self.camera, self.fit.cfg,
                                              color_pair=(left, right), slant=obs["angle"],
                                              coarse_candidates=coarse_candidates)
                    if revised is not None:
                        detail["initial_disp"] = ds
                        ds = revised
                        independent = None  # 两种窄条算法采样区重叠，不能相互解除共偏反证。
                    elif wide_flow and followed_edges and not (locked or docked_plugin or conflicts):
                        check = review_single_corner(gray, other, uv, right_quad, ds, wide_flow,
                                                     self.camera, self.fit.cfg)
                        if check is not None:
                            detail["corner_review"] = check
                            corner_review = (check["corner"], check["narrow_px"])
                else:
                    # 独立双目跟边已在上面核验，不用插件的错边修复替换它。
                    # 引导的局部世界系 Y 向上，与纯定位记录的 Z 向上不同。
                    if (quad is not None and not conflicts and disputed_index is None
                            and corner_source in (None, "plugin") and stats["refined_edges"] >= 3):
                        review = review_crossbar(left, right, quad, uv, ds, -rot[1], self.camera, self.fit.cfg)
                        if review is not None:
                            uv, ds, detail["edge_review"] = review
                            independent = None  # 换了边，原短段不再与当前四角对应。
                            stats["refined_edges"] = 4
                            self.history.previous = gray, uv.copy()
                good = [d for d in ds if d is not None and d > 0]
                if quad is None and len(good) < 3:
                    raise ValueError("few_matches")
                detail.update(quad=uv.tolist(), edges=stats["refined_edges"], disp=ds,
                              corner_source="tracked_edges" if quad is None else (corner_source or "plugin"))
                z_quad = (float(f * baseline / np.median(good))
                          if len(good) >= 3 and np.ptp(good) < 1.7 else None)
                if quad is not None and z_quad is not None:
                    z = z_quad
                previous = self.fit.views
                # 到位后，插件同格实测四边且四角均有双目视差时，也可复核小幅共同平移。
                # 只走严格重投影分支。没有独立右框，不能使用更宽的双目复核或外沿。
                review = followed_edges and quad is not None and corner_source == "stereo_lines"
                translation = (docked_plugin and quad is not None and corner_source in (None, "plugin")
                               and disputed_index is None and stats["refined_edges"] == 4 and len(good) == 4)
                try:
                    fit = self.fit.add(obs["t"], p, rot, uv, ds,
                                       require_all_disp_for_translation=translation,
                                       review_corner=corner_review,
                                       review_segments=independent,
                                       review_slant_deg=obs["angle"] if review or translation else None,
                                       review_peer=right_quad if review and disputed_index is None else None)
                except ValueError as exc:
                    if str(exc) != "disparity_conflict" or coarse_candidates is None:
                        raise
                    # 只在严格单帧测距失败时尝试。保留精解缓冲、图像参考和外沿复核历史。
                    coarse = coarse_range_measurement(uv, right_quad, coarse_candidates, self.camera,
                                                      self.fit.cfg, obs["angle"], images=(gray, other),
                                                      far_pair=(left, right) if far_guide and not coarse_range else None)
                    if coarse is None:
                        raise
                    self.history.previous, self.history.stamp = previous_history
                    guided = far_guide and self._far_plane(obs, detail, p, rot, uv, right_quad,
                                                           coarse["disp"], coarse["z"], weak=True)
                    if not guided:
                        if not coarse_range:
                            raise
                        obs.update(z=coarse["z"], ray=obs["box_ray"], coarse_only=True)
                        detail.update(fit_reason="collect", coarse_only=True)
                    detail.update(disp=coarse["disp"],
                                  coarse_source=coarse["source"],
                                  coarse_spread_m=coarse["spread_m"], coarse_limit_m=coarse["limit_m"])
                    return obs, detail
                finally:
                    if (review or translation) and self.fit.pose_review is not None:
                        detail["pose_review"] = self.fit.pose_review
                if fit.get("fit_evidence", {}).get("conflict"):
                    # 只返回诊断，不能经外沿、远距或下一帧的世界种子把冲突解复用为精锁。
                    self.history.previous, self.history.stamp = previous_history
                    fit.pop("corners_world_m", None)
                    fit.pop("recheck_eligible", None)
                    obs.update(fit)
                    obs.update(precise=False, coarse_only=True, z=z, ray=obs["box_ray"])
                    detail.update(fit_reason="stereo_bias", fit_evidence=fit["fit_evidence"])
                    return obs, detail
                if review and disputed_index is None:
                    try:
                        rim = self.rim.add(left, right, gray, other, uv, right_quad, obs, p, rot,
                                           fit, self.fit.views)
                        if rim is not None:
                            detail["pose_review"] = rim
                            fit.pop("recheck_eligible", None)
                    except (ValueError, np.linalg.LinAlgError):
                        pass
                world = fit.pop("corners_world_m", None)
                if "center" in fit:
                    cam = rot.T @ (fit["center"] - p)
                    normal = rot.T @ fit["normal"]
                    if obs["angle"] is not None:
                        gap = slant_gap_deg(cam, normal, obs["angle"])
                        detail["slant_gap_deg"] = gap
                        if gap > _MAX_SLANT_GAP_DEG:
                            self.fit.views = previous
                            raise ValueError("slant_conflict")
                    if quad is None and z_quad is not None:
                        z = z_quad
                if quad is not None:
                    # 重测结果不延长搜索时限，也不改变关联锚点。单帧时仅用中值深度引导搜索。
                    if world is not None and fit["precise"]:
                        detail["corners_world_m"] = world
                        self._seed = obs["t"], np.asarray(world)
                    elif z is not None:
                        rays = np.column_stack(((uv - [cx, cy]) / f, np.ones(4)))
                        self._seed = obs["t"], p + (rays * z) @ rot.T
                obs.update(fit)
                detail["fit_reason"] = "collect"
                if "center" in fit:
                    ray = fit["center"] - p
                    detail.update(fit_reason="fit", center_cam=cam.tolist(), normal_cam=normal.tolist())
                if (far_guide and coarse_candidates is not None and z_quad is not None
                        and self._far_plane(obs, detail, p, rot, uv, right_quad, ds, z_quad, weak=False)):
                    return obs, detail
            except (ValueError, np.linalg.LinAlgError) as exc:
                detail["fit_reason"] = str(exc)
                # 角点和多帧几何冲突时保留上次可信跟踪图，粗测距仅可使用独立条带。
                self.history.previous, self.history.stamp = previous_history
                z = band_z
                if str(exc) == "stereo_line_conflict":
                    z = None
                    obs.update(seen=False, n=0)
        obs.update(z=z, ray=(ray / np.linalg.norm(ray)).tolist())
        return obs, detail
