"""已选单窗的滚动多视图估计。仅用于离线引导，不改变正式固定窗位。"""
from dataclasses import replace

import numpy as np

from .config import WindowConfig
from .locate import estimate
from .multiview import View, _solve


# 引导为右、上、前，矩形解算为右、下、前。将局部世界也改为右手系。
_DOWN = np.diag([1., -1., 1.])


class GuidanceFit:
    """每个已确认的窗格独占。输入当前真实匹配的四角，绝不以旧帧补观测。"""

    def __init__(self, camera, cfg=None):
        self.camera = tuple(camera)
        self.cfg = cfg or WindowConfig()
        if self.cfg.fit_frames < self.cfg.min_hits:
            raise ValueError("insufficient_buffer")
        self.views = []
        self.last_stamp = None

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

    def add(self, stamp, p, rotation, quad, disp):
        """p 是校正左目光心，rotation 将相机右下前转至局部右上前。"""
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
        corners = np.asarray(single["corners_rect_m"]) @ rot.T + origin
        current = View(stamp, origin, rot, uv, ds, corners)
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
            try:
                fit = _solve(views, self.camera, cfg)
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
