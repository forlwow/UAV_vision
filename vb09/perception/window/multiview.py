"""单窗的多帧矩形重投影。只依赖 NumPy，位姿按已知量处理。"""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass

import numpy as np


# 左上、右上、右下、左下。局部 x 向右，y 向下，-z 指向观察者。
_SIGNS = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])


@dataclass
class View:
    stamp: float
    origin: np.ndarray
    rotation: np.ndarray  # 校正左目到世界
    uv: np.ndarray
    disp: np.ndarray     # 未采用的视差为 NaN
    corners: np.ndarray  # 单帧解，只用来初始化
    peer_y: np.ndarray = None  # 仅保存独立右图贴边测得的行坐标


def _skew(x):
    a, b, c = x
    return np.array([[0., -c, b], [c, 0., -a], [-b, a, 0.]])


def _rotate(delta):
    m = _skew(delta)
    angle = np.linalg.norm(delta)
    if angle < 1e-8:
        return np.eye(3) + m
    return np.eye(3) + np.sin(angle) / angle * m + (1 - np.cos(angle)) / angle**2 * (m @ m)


def _initial(views):
    corners = np.median([v.corners for v in views], axis=0)
    sides = corners.T @ _SIGNS / 4.
    half = np.linalg.norm(sides, axis=0)
    if np.min(half) < 1e-6:
        raise ValueError("degenerate_rectangle")
    # 极分解取最近的正交轴。两个半边长独立估计，不使用标称窗宽或世界竖直先验。
    u, _, vt = np.linalg.svd(sides / half, full_matrices=False)
    axes = u @ vt
    return corners.mean(axis=0), np.column_stack((axes, np.cross(*axes.T))), half


def _linearize(model, rotations, origins, obs, camera, sigma, common=None, upright=False):
    """残差按图像坐标 u、v 和水平视差 d 构造，避免把推算的右目 v 重复计入。"""
    _, _, f, cx, cy, baseline = camera
    center, axes, half = model
    offsets = (_SIGNS * half) @ axes[:, :2].T
    points = center + offsets
    xyz = (points - origins[:, None, :]) @ rotations
    z = xyz[:, :, 2]
    if (np.min(z) <= 1e-5 or np.min(half) <= 0
            or np.any((origins - center) @ axes[:, 2] >= 0)):
        raise ValueError("wrong_side")
    pred = xyz.copy()
    pred[:, :, 2] = baseline
    pred *= (f / z)[:, :, None]
    residual = pred + [cx, cy, 0.] - obs
    # 参数增量为世界系位移、世界系小转角和两个半边长。
    dxyz = np.empty((4, 3, 8))
    dxyz[:, :, :3] = np.eye(3)
    dxyz[:, :, 3:6] = [-_skew(v) for v in offsets]
    dxyz[:, :, 6:] = axes[:, :2] * _SIGNS[:, None, :]
    dp = np.zeros(z.shape + (3, 3))
    dp[:, :, 0, 0] = dp[:, :, 1, 1] = f / z
    dp[:, :, :, 2] = -pred / z[:, :, None]
    jac = dp @ rotations.transpose(0, 2, 1)[:, None] @ dxyz
    if common is not None:
        # 四个角共享曝光位姿误差。只白化 u/v 均值所在的两个方向，保留
        # 去均值后的形状、四个视差和原始光心。残差与雅可比做相同变换。
        residual[:, :, :2] -= common * residual[:, :, :2].mean(axis=1, keepdims=True)
        jac[:, :, :2] -= common[..., None] * jac[:, :, :2].mean(axis=1, keepdims=True)
    mask = np.isfinite(obs)
    r = (residual / sigma)[mask]
    j = (jac / sigma[..., None])[mask]
    # Huber IRLS，2 个标准差以上的分量降权。被单帧拒绝的视差不再参与。
    scale = np.sqrt(np.minimum(1., 2. / np.maximum(np.abs(r), 1e-12)))
    r, j = r * scale, j * scale[:, None]
    if upright:
        # 可选的竖边软约束。仅离线引导确认重力方向与实测边相符后启用。
        side = axes[:, 1]
        prior = np.zeros((3, 8))
        prior[:, 3:6] = -_skew(side)
        std = np.radians(.5)
        r = np.r_[r, (side - [0., 1., 0.]) / std]
        j = np.vstack((j, prior / std))
    return r, j, residual, points


def _solve(views, camera, cfg, *, stereo_review=False, upright=False):
    origins = np.array([v.origin for v in views])
    rotations = np.array([v.rotation for v in views])
    obs = np.array([np.column_stack((v.uv, v.disp)) for v in views])
    sigma = np.array([cfg.corner_sigma_px, cfg.corner_sigma_px, cfg.disparity_sigma_px])
    common = None
    if stereo_review:
        # 单帧横向位姿扰动取 1 cm，对角度误差同样保守地视为共同平移。
        # d/B = f/z。四角的共同方向方差为 sigma² + 4 * (f/z * .01)²。
        jitter = .01 * np.nanmedian(obs[:, :, 2], axis=1) / camera[5]
        sigma = np.tile(sigma, (len(views), 1, 1))
        for i, v in enumerate(views):
            if v.peer_y is not None:
                # 校正后两目同一物理点应共行。独立拟合右边线可减小随机行误差，
                # 同一窗棂的系统偏差仍共享，按半数方差相关作保守估计。
                good = np.isfinite(v.peer_y)
                obs[i, good, 1] = .5 * (obs[i, good, 1] + v.peer_y[good])
                if good.all():  # 共模白化要求同一帧的四角共用行方差。
                    sigma[i, :, 1] *= np.sqrt(.75)
        noise = sigma[:, :, :2]
        common = 1. - noise / np.hypot(noise, 2. * jitter[:, None, None])
    model = _initial(views)
    for _ in range(24):
        r, j, _, _ = _linearize(model, rotations, origins, obs, camera, sigma, common, upright)
        step, _, rank, _ = np.linalg.lstsq(j, -r, rcond=None)
        if rank < 8 or not np.isfinite(step).all():
            raise ValueError("ill_conditioned")
        center, axes, half = model
        model = center + step[:3], _rotate(step[3:6]) @ axes, half + step[6:]
        if np.linalg.norm(step) < 1e-7:
            break
    else:
        if np.linalg.norm(step) > 1e-4:
            raise ValueError("fit_not_converged")
    r, j, error, points = _linearize(model, rotations, origins, obs, camera, sigma, common, upright)
    center, axes, half = model
    normal = -axes[:, 2]
    rays = center - origins
    ray_lengths = np.linalg.norm(rays, axis=1)
    rays /= ray_lengths[:, None]
    parallax = np.degrees(np.arccos(np.clip(np.min(rays @ rays.T), -1., 1.)))
    # 局部线性近似，未建模 VIO、外参及同向偏差。不能当作绝对置信区间。
    cov = np.linalg.inv(j.T @ j) * max(1., float(r @ r / (r.size - 8 - int(upright))))
    tilt_cov = axes[:, :2].T @ cov[3:6, 3:6] @ axes[:, :2]
    center_sigma = np.sqrt(np.linalg.eigvalsh(cov[:3, :3])[-1])
    angle_sigma = np.degrees(np.sqrt(np.linalg.eigvalsh(tilt_cov)[-1]))
    pixel = np.linalg.norm(error[:, :, :2], axis=2)
    disp = np.abs(error[:, :, 2])
    if not np.isfinite([*center, *normal, *half, center_sigma, angle_sigma, parallax]).all():
        raise ValueError("ill_conditioned")
    # 全局分位数之外单独检查最新一帧，避免新来的坏数据被历史多数掩盖。
    reprojection_p95 = float(np.percentile(pixel, 95))
    disparity_p95 = float(np.nanpercentile(disp, 95))
    if (max(reprojection_p95, pixel[-1].max()) > cfg.max_reprojection_px
            or max(disparity_p95, np.nanmax(disp[-1])) > cfg.max_disp_residual_px):
        raise ValueError("reprojection_conflict")
    # 诊断和复核仍使用原始曝光位姿下的像素坐标。
    if common is not None:
        error[:, :, :2] += common / (1. - common) * error[:, :, :2].mean(axis=1, keepdims=True)
    return dict(center_world_m=center.tolist(), normal_world=normal.tolist(),
                corners_world_m=points.tolist(), width_m=float(2 * half[0]), height_m=float(2 * half[1]),
                plane_distance_m=float((origins[-1] - center) @ normal), range_m=float(ray_lengths[-1]),
                frames=len(views), span_s=views[-1].stamp - views[0].stamp, parallax_deg=float(parallax),
                projected_quad_px=(obs[-1, :, :2] + error[-1, :, :2]).tolist(),
                reprojection_p95_px=reprojection_p95, disparity_p95_px=disparity_p95,
                center_sigma_m=float(center_sigma), normal_sigma_deg=float(angle_sigma))


class WindowPosition:
    """每条已选择轨迹独占。输出当前联合解，满足质量条件后另存首个固定位置。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.views = deque(maxlen=cfg.fit_frames)
        self.anchor = None

    def reset(self):
        self.views.clear()
        self.anchor = None

    def add(self, camera, candidate, rotation, origin, stamp, single):
        cfg = self.cfg
        uv = np.asarray(candidate["quad"], float).copy()
        disp = np.full(4, np.nan)
        for i in single["inlier_indices"]:
            disp[i] = candidate["disp"][i]
        corners = np.asarray(single["corners_rect_m"]) @ rotation.T + origin
        # 保留间隔足够的关键帧和当前帧。高帧率时，不能让固定长度队列永远凑不够时间跨度。
        spacing = cfg.min_fit_span_s / (cfg.min_hits - 1)
        if len(self.views) > 1 and self.views[-1].stamp - self.views[-2].stamp + 1e-9 < spacing:
            self.views.pop()
        self.views.append(View(stamp, origin.copy(), rotation.copy(), uv, disp, corners))
        fit = _solve(self.views, camera, cfg)
        if fit["plane_distance_m"] < cfg.position_min_m - 1e-9:
            raise ValueError("below_position_min")
        if fit["frames"] < cfg.min_hits or fit["span_s"] + 1e-9 < cfg.min_fit_span_s:
            reason = "collecting"
        elif (fit["center_sigma_m"] > cfg.max_center_sigma_m
              or fit["normal_sigma_deg"] > cfg.max_normal_sigma_deg):
            reason = "uncertain"
        elif fit["parallax_deg"] < cfg.min_parallax_deg:
            reason = "low_parallax"
        else:
            reason = "ready"
        # 单帧、滤波、拟合和固定窗位的垂距取最小值。安全告警不改变定位状态。
        nearest = min(single["plane_distance_m"], single["filtered_plane_distance_m"],
                      fit["plane_distance_m"])
        if self.anchor is not None:
            a = self.anchor
            delta = np.linalg.norm(np.subtract(a["center_world_m"], fit["center_world_m"]))
            dot = np.dot(a["normal_world"], fit["normal_world"])
            check = dict(shift_m=float(delta), angle_deg=float(np.degrees(np.arccos(np.clip(dot, -1., 1.)))))
            single["anchor_check"] = check
            if delta > cfg.max_anchor_shift_m or dot < np.cos(np.radians(cfg.max_anchor_angle_deg)):
                check["failed"] = "pose"
                raise ValueError("anchor_changed")
            # 始终用本次左右目验证首个固定矩形。相机停下后不再需要重复制造视差。
            _, _, f, cx, cy, baseline = camera
            xyz = (np.asarray(a["corners_world_m"]) - origin) @ rotation
            anchor_distance = float((origin - a["center_world_m"]) @ a["normal_world"])
            nearest = min(nearest, anchor_distance)
            if np.min(xyz[:, 2]) <= 0 or anchor_distance < cfg.position_min_m - 1e-9:
                check["failed"] = "distance"
                raise ValueError("anchor_changed")
            projected = xyz[:, :2] * (f / xyz[:, 2:]) + [cx, cy]
            pixels = np.linalg.norm(projected - uv, axis=1)
            anchor_disp = np.nanmax(np.abs(f * baseline / xyz[:, 2] - disp))
            check.update(corner_errors_px=pixels.tolist(), max_disp_error_px=float(anchor_disp))
            if pixels.max() > cfg.max_reprojection_px or anchor_disp > cfg.max_disp_residual_px:
                check["failed"] = "projection" if pixels.max() > cfg.max_reprojection_px else "disparity"
                raise ValueError("anchor_changed")
            if reason in ("ready", "low_parallax"):
                reason = "reconfirmed"
        if reason == "ready" and self.anchor is None:
            keys = ("center_world_m", "normal_world", "corners_world_m", "width_m", "height_m")
            self.anchor = {k: deepcopy(fit[k]) for k in keys}
            self.anchor["t_cap"] = stamp
        ready = reason in ("ready", "reconfirmed")
        relative = _relative(self.anchor, rotation, origin, single) if ready else None
        # 右图的完整留白只在四角都有实测视差时报告。
        def margin(q):
            return float(np.minimum(q, np.asarray(camera[:2]) - 1. - q).min())
        right = uv.copy()
        right[:, 0] -= disp
        return dict(fit, ready=ready, reason=reason, t_cap=stamp, relative=relative,
                    left_margin_px=margin(uv),
                    right_margin_px=margin(right) if np.isfinite(disp).all() else None,
                    min_distance_m=nearest, below_safety_min=nearest < cfg.safety_min_m - 1e-9,
                    anchor=deepcopy(self.anchor) if ready else None)


def _relative(anchor, rotation, origin, single):
    """固定参考在本次曝光的预测与本帧独立双目比较。坐标转换只应用一次 R1。"""
    center = np.asarray(anchor["center_world_m"])
    normal = np.asarray(anchor["normal_world"])
    predicted = (center - origin) @ rotation
    n = normal @ rotation
    delta = np.asarray(single["center_rect_m"]) - predicted
    tangent = delta - (delta @ n) * n
    return dict(predicted_center_rect_m=predicted.tolist(), predicted_normal_rect=n.tolist(),
                center_delta_world_m=(rotation @ delta).tolist(),
                tangent_m=float(np.linalg.norm(tangent)),
                plane_delta_m=float(single["plane_distance_m"] + predicted @ n),
                normal_delta_deg=float(np.degrees(np.arccos(np.clip(single["normal_rect"] @ n, -1., 1.)))))


class RelativePreview:
    """只记录修正候选，不写入固定窗位、跟踪器或飞行目标。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.corrections = deque(maxlen=self.cfg.min_hits)
        self.previous = np.zeros(3)
        self.last_t = self.anchor_t = None

    def update(self, position, diagnostics):
        age = diagnostics.get("result_age_ms")
        if (not position or not position["ready"] or position["below_safety_min"]
                or diagnostics.get("height_valid") is not True or diagnostics.get("odom_delta_m") is None
                or age is None or not 0 <= age <= self.cfg.preview_max_age_s * 1000):
            self.reset()
            return None
        t, fixed = position["t_cap"], position["anchor"]["t_cap"]
        if (fixed != self.anchor_t or self.last_t is None
                or not 0 < t-self.last_t <= self.cfg.lost_timeout):
            self.reset()
        self.corrections.append(position["relative"]["center_delta_world_m"])
        last = self.last_t
        self.last_t, self.anchor_t = t, fixed
        if len(self.corrections) < self.cfg.min_hits:
            return None
        # 用世界轴作差分，机身旋转不会把上一帧的修正方向一同旋转。
        offset = np.median(self.corrections, axis=0)
        offset *= min(1., self.cfg.preview_limit_m / max(np.linalg.norm(offset), 1e-12))
        step = offset - self.previous
        step *= min(1., self.cfg.preview_rate_mps * (t-last) / max(np.linalg.norm(step), 1e-12))
        self.previous += step
        return self.previous.tolist()
