"""已选单窗的滚动多视图估计。仅用于离线引导，不改变正式固定窗位。"""
from dataclasses import replace
from math import atan2, degrees

import numpy as np

from .config import WindowConfig
from .locate import estimate
from .multiview import View, _solve


# 引导为右、上、前，矩形解算为右、下、前。将局部世界也改为右手系。
_DOWN = np.diag([1., -1., 1.])


def slant_gap_deg(cam, normal, angle):
    """同时消去相机偏航和目标在画面内的偏心角。"""
    a = degrees(atan2(-normal[0], -normal[2]) - atan2(cam[0], cam[2]))
    return abs((a - angle + 180.) % 360. - 180.)


def _short_upright(views, camera, cfg):
    """短竖边矩形俯仰难估。左右竖边投影须与世界重力一致才尝试竖直候选。"""
    uv = np.array([v.uv for v in views])
    size = np.ptp(uv, axis=1)
    if np.median(size[:, 1] / size[:, 0]) >= .8:
        return False
    _, _, f, cx, cy, _ = camera
    down = np.array([v.rotation[1, :] for v in views])
    sides = uv[:, [3, 2]] - uv[:, :2]
    mid = uv[:, :2] + .5 * sides - [cx, cy]
    along = f * down[:, None, :2] - mid * down[:, None, 2:]
    # 内参投影的竖直线与观测竖边的横向差，避免用像面竖直替代重力。
    length = np.linalg.norm(along, axis=2)
    if np.any(length < .2 * f) or np.min((along * sides).sum(axis=2)) <= 0.:
        return False
    off = np.abs(sides[:, :, 0] * along[:, :, 1] - sides[:, :, 1] * along[:, :, 0]) / length
    return max(float(np.percentile(off, 95)), float(off[-1].max())) <= min(2.5, cfg.max_reprojection_px)


def _check_peer(last, peer, cfg):
    if peer is None:
        return None
    peer = np.asarray(peer, float)
    if peer.shape != (4, 2) or not np.isfinite(peer).all():
        return None
    dx, dy = (last.uv - peer).T
    if (np.max(np.abs(dy)) > min(1., cfg.max_y_px) or np.min(dx) < cfg.min_disp_px
            or np.sum(np.abs(last.disp - dx) <= min(.8, cfg.max_disp_residual_px)) < 3):
        return None
    # 同一个角既要通过实测视差互检，也要支持最终右目复核。
    agree = np.abs(last.disp - dx) <= min(.8, cfg.max_disp_residual_px)
    last.peer_y = np.where(agree, peer[:, 1], np.nan)
    return np.where(agree, dx, np.nan)


def _stereo_review(views, camera, cfg, slant, dx, upright):
    """跟踪期间的附加候选。右目独立实测、四角形状、共同偏移和方向均须通过。"""
    last = views[-1]
    fit = _solve(views, camera, cfg, stereo_review=True, upright=upright)
    xyz = np.asarray(fit["corners_world_m"])
    _, _, f, cx, cy, baseline = camera
    cam = np.array([(xyz - v.origin) @ v.rotation for v in views])
    depth = cam[:, :, 2:]
    err = cam[:, :, :2] * f / depth + [cx, cy] - np.array([v.uv for v in views])
    common = err.mean(axis=1)
    shift = np.linalg.norm(common, axis=1)
    shape = np.linalg.norm(err - common[:, None], axis=2)
    limit = cfg.max_reprojection_px
    metric = float((shift * depth.mean(axis=1)[:, 0] / f).max())
    # 四角共模可来自曝光位置扰动。逐角偏差或整格跳变绝不允许被吸收。
    if (metric > .04 or shift.max() > min(9., 3. * limit)
            or max(shape[-1].max(), np.percentile(shape, 95)) > min(1.8, .60 * limit)
            or shape.max() > min(3., limit)
            or np.sum(np.abs(dx - f * baseline / depth[-1, :, 0]) <= cfg.max_disp_residual_px) < 3):
        raise ValueError("shape_conflict")
    gap = slant_gap_deg(cam[-1].mean(axis=0), last.rotation.T @ fit["normal_world"], slant)
    if not gap <= 4. or fit["plane_distance_m"] < cfg.position_min_m:
        raise ValueError("geometry_conflict")
    review = dict(mode="upright" if upright else "stereo_jitter", status="accepted",
                  frames=len(views), raw_last_px=float(np.linalg.norm(err[-1], axis=1).max()),
                  common_px=float(shift.max()), common_m=metric, shape_last_px=float(shape[-1].max()),
                  shape_p95_px=float(np.percentile(shape, 95)), slant_gap_deg=gap,
                  whitened_p95_px=fit["reprojection_p95_px"])
    return fit, review


def _review_translation(views, camera, cfg, review, slant_deg):
    """仅复核小幅同向的四角残差。只在临时副本修正每帧光心的面内分量。"""
    # 放宽仅为了量出残差，视差仍用原门限。此解永远不直接作为观测。
    limit = cfg.max_reprojection_px
    review.update(status="diagnostic_conflict", mode="translation", frames=len(views))
    raw = _solve(views, camera, replace(cfg, max_reprojection_px=2. * limit))
    xyz = np.asarray(raw["corners_world_m"])
    _, _, f, cx, cy, _ = camera
    cam = np.array([(xyz - v.origin) @ v.rotation for v in views])
    depth = cam[:, :, 2:]
    err = cam[:, :, :2] * f / depth + [cx, cy] - np.array([v.uv for v in views])
    mean = err.mean(axis=1)
    common = np.linalg.norm(mean, axis=1)
    shape = np.linalg.norm(err - mean[:, None], axis=2)
    scale = depth.mean(axis=1)[:, 0] / f
    review.update(raw_p95_px=raw["reprojection_p95_px"],
                  raw_last_px=float(np.linalg.norm(err[-1], axis=1).max()),
                  common_px=float(common.max()), common_m=float((common * scale).max()),
                  shape_last_px=float(shape[-1].max()), shape_p95_px=float(np.percentile(shape, 95)))
    # 共同平移不能解释某一边跳到窗棂另一侧、整窗换格或大幅错位。
    if (review["common_px"] > min(4.95, 1.65 * limit) or review["common_m"] > .026
            or review["shape_last_px"] > min(1.8, .60 * limit)
            or review["shape_p95_px"] > min(2.1, .70 * limit)
            or shape.max() > min(3., limit)):
        review["status"] = "inconsistent"
        raise ValueError("reprojection_conflict")
    cap = min(1.5, .5 * limit)
    delta = mean * (scale * np.minimum(1., cap / np.maximum(common, 1.e-9)))[:, None]
    corrected = [replace(v, origin=v.origin + v.rotation[:, :2] @ d) for v, d in zip(views, delta)]
    review.update(status="strict_conflict", correction_px=float(min(cap, common.max())),
                  correction_m=float(np.linalg.norm(delta, axis=1).max()))
    fit = _solve(corrected, camera, cfg)
    # 不能靠修正增大视差角、缩小不确定度或越过观测下限。
    for key in ("center_sigma_m", "normal_sigma_deg"):
        fit[key] = max(raw[key], fit[key])
    fit["parallax_deg"] = min(raw["parallax_deg"], fit["parallax_deg"])
    actual = float((views[-1].origin - fit["center_world_m"]) @ fit["normal_world"])
    fit["plane_distance_m"] = min(raw["plane_distance_m"], fit["plane_distance_m"], actual)
    # 补偿解额外要求本帧上下边给出一致的独立斜视方向。用原始位姿检查。
    latest = views[-1]
    cam = latest.rotation.T @ (fit["center_world_m"] - latest.origin)
    normal = latest.rotation.T @ fit["normal_world"]
    gap = slant_gap_deg(cam, normal, slant_deg)
    review.update(strict_p95_px=fit["reprojection_p95_px"], slant_gap_deg=gap)
    if not gap <= 4. or fit["plane_distance_m"] < cfg.position_min_m:
        review["status"] = "geometry_conflict"
        raise ValueError("reprojection_conflict")
    review["status"] = "accepted"
    return fit


class GuidanceFit:
    """每个已确认的窗格独占。输入当前真实匹配的四角，绝不以旧帧补观测。"""

    def __init__(self, camera, cfg=None):
        self.camera = tuple(camera)
        self.cfg = cfg or WindowConfig()
        if self.cfg.fit_frames < self.cfg.min_hits:
            raise ValueError("insufficient_buffer")
        self.views = []
        self.last_stamp = None
        self.pose_review = None

    def _worst_view(self, views):
        # 只为定位坏帧保留残差。最终对有效集合重新跑原始严格门限。
        cfg = self.cfg
        diagnostic = replace(cfg, max_reprojection_px=100., max_disp_residual_px=20.)
        try:
            fit = _solve(views, self.camera, diagnostic)
        except (ValueError, np.linalg.LinAlgError):
            return 0
        xyz = np.asarray(fit["corners_world_m"])
        _, _, f, cx, cy, baseline = self.camera
        scores = []
        for view in views:
            cam = (xyz - view.origin) @ view.rotation
            uv = cam[:, :2] * (f / cam[:, 2:]) + [cx, cy]
            pixel = np.linalg.norm(uv - view.uv, axis=1).max()
            error = np.nanmax(np.abs(f * baseline / cam[:, 2] - view.disp))
            scores.append(max(pixel / cfg.max_reprojection_px, error / cfg.max_disp_residual_px))
        return int(np.argmax(scores))

    def add(self, stamp, p, rotation, quad, disp, *, review_slant_deg=None, review_peer=None,
            require_all_disp_for_translation=False):
        """p 是校正左目光心，rotation 将相机右下前转至局部右上前。"""
        self.pose_review = None
        cfg = self.cfg
        origin = _DOWN @ np.asarray(p, dtype=float)
        rot = _DOWN @ np.asarray(rotation, dtype=float)
        if (origin.shape != (3,) or rot.shape != (3, 3)
                or not np.isfinite(origin).all() or not np.isfinite(stamp)
                or not np.allclose(rot.T @ rot, np.eye(3), atol=1.e-5)
                or np.linalg.det(rot) < 0):
            raise ValueError("bad_pose")
        if self.last_stamp is not None and stamp <= self.last_stamp:
            raise ValueError("stale")
        self.last_stamp = stamp
        single = estimate(dict(quad=quad, disp=disp), self.camera, cfg)
        if single["plane_distance_m"] < cfg.position_min_m:
            raise ValueError("below_position_min")
        uv = np.asarray(quad, dtype=float).copy()
        ds = np.full(4, np.nan)
        for i in single["inlier_indices"]:
            ds[i] = disp[i]
        # 原始四个数值不代表四角都支持同一平面。到位插件复核不接受被剔除的角。
        if require_all_disp_for_translation and not np.isfinite(ds).all():
            review_slant_deg = None
        corners = np.asarray(single["corners_rect_m"]) @ rot.T + origin
        current = View(stamp, origin, rot, uv, ds, corners)
        peer_dx = _check_peer(current, review_peer, cfg)
        if self.views and stamp - self.views[-1].stamp > cfg.lost_timeout:
            self.views = []
        # 高频相机也要留足跨度。替换最新的临时帧，避免前端 30 Hz 时
        # 最近 12 帧总共只有 0.367 s，永远达不到首次定窗的 0.4 s。
        old = self.views
        spacing = cfg.min_fit_span_s / (cfg.min_hits - 1)
        if len(old) >= 2 and old[-1].stamp - old[-2].stamp + 1.e-9 < spacing:
            old = old[:-1]
        views = (old + [current])[-cfg.fit_frames:]
        # 不能用上个点位的历史重复满足视差，不能让单个坏角挤掉全部好帧。
        views = [v for v in views if stamp - v.stamp <= 3. * cfg.lost_timeout]
        while len(views) >= cfg.min_hits:
            peer_ok = review_slant_deg is not None and peer_dx is not None
            upright = peer_ok and _short_upright(views, self.camera, cfg)
            try:
                try:
                    fit = _solve(views, self.camera, cfg)
                except ValueError as exc:
                    if review_slant_deg is None or str(exc) != "reprojection_conflict":
                        raise
                    self.pose_review = {}
                    try:
                        fit = _review_translation(views, self.camera, cfg, self.pose_review, review_slant_deg)
                    except (ValueError, np.linalg.LinAlgError):
                        if not peer_ok:
                            raise
                        fit, self.pose_review = _stereo_review(
                            views, self.camera, cfg, review_slant_deg, peer_dx, False)
                # 短窗的投影竖边即使在窗面倾斜时仍可接近竖直。先求自由解，
                # 竖直先验只能提高精度，不能把显著倾斜的窗面强行拉直。
                if upright and fit["normal_sigma_deg"] > cfg.max_normal_sigma_deg:
                    try:
                        alternate, review = _stereo_review(
                            views, self.camera, cfg, review_slant_deg, peer_dx, True)
                    except (ValueError, np.linalg.LinAlgError):
                        pass
                    else:
                        alignment = np.dot(fit["normal_world"], alternate["normal_world"])
                        if (alignment >= np.cos(np.radians(3.))
                                and alternate["normal_sigma_deg"] < fit["normal_sigma_deg"]):
                            fit, self.pose_review = alternate, review
            except (ValueError, np.linalg.LinAlgError):
                rejected = views.pop(self._worst_view(views))
                if rejected is current:
                    self.views = views
                    raise ValueError("current_view_conflict")
                continue
            if fit["plane_distance_m"] < cfg.position_min_m:
                raise ValueError("below_position_min")
            self.views = views
            sd, sa = fit["center_sigma_m"], fit["normal_sigma_deg"]
            return dict(center=(_DOWN @ fit["center_world_m"]).tolist(),
                        normal=(_DOWN @ fit["normal_world"]).tolist(),
                        corners_world_m=(np.asarray(fit["corners_world_m"]) @ _DOWN).tolist(),
                        hits=fit["frames"], parallax=fit["parallax_deg"],
                        sigma_d=sd, sigma_a=sa,
                        precise=(fit["span_s"] + 1.e-9 >= cfg.min_fit_span_s
                                 and fit["parallax_deg"] >= cfg.min_parallax_deg
                                 and sd <= cfg.max_center_sigma_m
                                 and sa <= cfg.max_normal_sigma_deg))
        self.views = views
        return dict(hits=len(views), precise=False)
