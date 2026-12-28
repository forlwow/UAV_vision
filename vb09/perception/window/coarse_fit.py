"""同格远距取景。弱双目只参与独立短窗，不能回流到定窗、精锁和到位复核。"""
from dataclasses import replace

import numpy as np

from .guidance_fit import _DOWN, slant_gap_deg
from .locate import estimate
from .multiview import View, _solve


def _lower(delta, normal, sd, sa):
    """和控制器相同的平面距离保守下界，尚未扣除运动制动量。"""
    d = -float(delta @ normal)
    angle = np.radians(sa)
    lateral = np.sqrt(max(0., delta @ delta - d*d))
    return d * np.cos(angle) - lateral * np.sin(angle) - sd


def _single_planes(views):
    """每次独立双目估计的原始窗心、法向，均转到引导世界系。"""
    corners = np.asarray([v.corners for v in views])
    normals = np.cross(corners[:, 3] - corners[:, 0], corners[:, 1] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return corners.mean(axis=1) @ _DOWN, normals @ _DOWN


class FarGuide:
    """曝光姿态和内参来自图像端，单帧视差必须另经左右实测交点复核。"""

    def __init__(self, camera, cfg):
        self.camera, self.cfg = camera, cfg
        self.samples = []

    def direction_support(self, stamp):
        """封存本包之前及本拍的实测。控制端不可从尚未送达的图中取得方向票。"""
        samples, cfg = self.samples, self.cfg
        if (len(samples) < max(5, cfg.min_hits) or samples[-1][0].stamp != stamp or samples[-1][1]
                or sum(not weak for _, weak in samples) < 2
                or stamp - samples[0][0].stamp + 1.e-9 < cfg.min_fit_span_s):
            return None
        views = [v for v, _ in samples[-3:]]
        centers, normals = _single_planes(views)
        return [[float(v.stamp), c.tolist(), n.tolist()] for v, c, n in zip(views, centers, normals)]

    def add(self, obs, p, rotation, uv, peer, disp, *, weak, emit):
        """允许严格帧给粗解提供支持。粗拟合失败不影响主拟合的历史和结果。"""
        cfg = self.cfg
        stamp, angle, z = obs["t"], obs["angle"], obs.get("z")
        if (cfg.coarse_spread_m <= cfg.max_spread_m or angle is None or z is None
                or not np.isfinite([angle, z, stamp]).all() or z <= 6. or abs(angle) >= 70.
                or (self.samples and stamp <= self.samples[-1][0].stamp)):
            return None
        try:
            q, right = np.asarray(uv, float), np.asarray(peer, float)
            dx, dy = (q - right).T
            if (not np.isfinite(right).all() or np.min(dx) < cfg.min_disp_px
                    or np.max(abs(dy)) > min(1., cfg.max_y_px)):
                return None
            # 重新计算本拍内点，不能让三角一致性检查剔除的第四个视差回到优化中。
            fb = self.camera[2] * self.camera[5]
            limit = min(cfg.coarse_spread_m, cfg.coarse_disp_px * z*z / fb) if weak else cfg.max_spread_m
            if weak and limit <= cfg.max_spread_m:
                return None
            single = estimate(dict(quad=q, disp=disp), self.camera, replace(cfg, max_spread_m=limit))
            ds = np.full(4, np.nan)
            use = single["inlier_indices"]
            ds[use] = np.asarray(disp, float)[use]
            if (not np.all(abs(ds[use] - dx[use]) <= min(.8, cfg.max_disp_residual_px))
                    or single["plane_distance_m"] <= max(6., cfg.safety_min_m)
                    or slant_gap_deg(single["center_rect_m"], single["normal_rect"], angle) > 8.):
                return None
            current = p + rotation @ single["center_rect_m"]
            axis = rotation @ single["normal_rect"]
            if abs(axis[1]) > .35:
                return None
            origin, rot = _DOWN @ p, _DOWN @ rotation
            corners = np.asarray(single["corners_rect_m"]) @ rot.T + origin
            view = View(stamp, origin, rot, q.copy(), ds, corners)
            samples = self.samples
            if samples and stamp - samples[-1][0].stamp > cfg.lost_timeout:
                samples = []
            spacing = cfg.min_fit_span_s / (cfg.min_hits - 1)
            if len(samples) >= 2 and samples[-1][0].stamp - samples[-2][0].stamp + 1.e-9 < spacing:
                samples = samples[:-1]
            samples = (samples + [(view, weak)])[-cfg.fit_frames:]
            samples = [s for s in samples if stamp - s[0].stamp <= 3. * cfg.lost_timeout]
            strict = [v.stamp for v, flag in samples if not flag]
            if (not emit or len(samples) < max(5, cfg.min_hits) or len(strict) < 2
                    or stamp - strict[-1] > cfg.lost_timeout + 1.e-9
                    or stamp - samples[0][0].stamp + 1.e-9 < cfg.min_fit_span_s):
                self.samples = samples
                return None
            # 弱帧两种标准差各加倍。小残差的权重变为 1/4，随后仍按标准化残差做 Huber 降权。
            views, flags = zip(*samples)
            fit = _solve(views, self.camera, cfg, sigma_scale=np.where(flags, 2., 1.))
        except (ValueError, np.linalg.LinAlgError):
            return None
        center, normal = _DOWN @ fit["center_world_m"], _DOWN @ fit["normal_world"]
        delta = center - p
        # 同一根框条上的采样存在共模偏差，不能把多拍拟合的形式精度当作绝对精度。
        # 保留单拍视差噪声经 Z=fB/d 传播的尺度及世界窗心、法向的实测离散度。
        centers, normals = _single_planes(views)
        angles = np.degrees(np.arccos(np.clip(normals @ normal, -1., 1.)))
        spread = float(np.median(np.linalg.norm(centers - center, axis=1)))
        sd = max(fit["center_sigma_m"], cfg.disparity_sigma_px * z*z / (fb * np.sqrt(len(use))), spread)
        sa = max(fit["normal_sigma_deg"], float(np.median(angles)))
        gap = slant_gap_deg(delta @ rotation, normal @ rotation, angle)
        if (sd > .50 or sa > 10. or gap > 8. or abs(normal[1]) > .35
                or normal @ axis < np.cos(np.radians(cfg.max_normal_change_deg))
                or abs(delta @ rotation[:, 2] - z) > max(.30, .10 * z)
                or min(_lower(delta, normal, sd, sa), _lower(current - p, axis, sd, sa))
                <= max(6., cfg.safety_min_m)):
            return None
        # 不把当前重投影失败或与多帧方向矛盾的边留在缓冲里污染下一拍。
        self.samples = samples
        return dict(far_guide=True, far_strict_t=float(strict[-1]), coarse_only=True, precise=False, hits=len(samples),
                    center=center.tolist(), normal=normal.tolist(), sigma_d=float(sd), sigma_a=float(sa),
                    sigma_yaw=fit["yaw_sigma_deg"], sigma_pitch=fit["pitch_sigma_deg"],
                    parallax=fit["parallax_deg"], guard_plane=[current.tolist(), axis.tolist()])
