"""在当前校正双目上逐段复测同格竖框。只提供候选视差，不能独立授权定位。"""
import math

import numpy as np


def _profiles(image, points, half):
    """同极线的短段先纵向平均，减弱噪声和反光。保留亮度及有符号色差。"""
    import cv2
    xy = points[:, None, None] + np.arange(-half, half+1)[None, None, :, None] * [1., 0.]
    xy = xy + np.arange(-4, 5)[None, :, None, None] * [0., 1.]
    raw = cv2.remap(image, np.float32(xy.reshape(-1, 2*half+1, 2)), None, cv2.INTER_LINEAR)
    return raw.reshape(len(points), 9, -1, 3).mean(axis=1, dtype=np.float32)


def _search(a, b, centers, radius, offsets):
    """每个短段独立搜索整段正视差或反向区间，不以 LK 或上一帧视差作初值。"""
    rows = np.arange(len(a))
    cols = centers[:, None] + np.arange(-radius, radius+1)
    template = a[rows[:, None], cols]
    candidates = b[rows[:, None, None], cols[:, None] + offsets[None, :, None]]
    template -= template.mean(axis=1, keepdims=True)
    candidates -= candidates.mean(axis=2, keepdims=True)
    axes = -1
    if a.ndim == 3:
        # 窄带复测聚焦边心，减少同一小片里另一根框条的影响。
        weight = np.exp(-(np.arange(-radius, radius+1) / (.6 * radius))**2)[:, None]
        template *= weight
        candidates *= weight
        axes = (-2, -1)
    strength = np.sqrt((template**2).mean(axis=axes))
    contrast = np.sqrt((candidates**2).mean(axis=axes))
    scores = (candidates * template[:, None]).mean(axis=axes) / np.maximum(
        contrast * strength[:, None], 1.e-6)
    peaks = scores.argmax(axis=1)
    i = peaks.clip(1, len(offsets)-2)
    l, m, r = (scores[rows, i+j] for j in (-1, 0, 1))
    other = np.where(abs(np.arange(len(offsets)) - i[:, None]) > 2, scores, -1.).max(axis=1)
    ok = ((i == peaks) & (m >= .86) & (m-other >= .025)
          & (strength >= 4.) & (contrast[rows, i] >= 4.))
    delta = .5 * (r-l) / np.maximum(2*m-l-r, 1.e-6)
    return offsets[i], np.where(ok, offsets[i] + delta, np.nan)


def _mutual(a, b, radius, limit, cfg):
    centers = np.full(len(a), a.shape[1] // 2)
    offset, fwd = _search(a, b, centers, radius, np.arange(-limit, 1))
    _, back = _search(b, a, centers+offset, radius, np.arange(limit+1))
    return np.where(abs(fwd + back) <= min(.35, cfg.max_fb_px), .5*(back-fwd), np.nan)


def _aggregate(result, votes, factors, q, cfg):
    # 透视下逆深度沿边线性变化。只修正当前角本身的短段量测，不推断缺测端点。
    for i, values in enumerate(votes.reshape(4, -1) / factors):
        if np.isfinite(result[i]):
            continue
        usable = np.isfinite(values) & (values >= cfg.min_disp_px) & (values <= q[i, 0])
        if usable.sum() < 3:
            continue
        d = np.median(values[usable])
        agree = usable & (abs(values-d) <= min(.3, cfg.disparity_sigma_px))
        if agree.sum() >= 3 and np.median(abs(values[usable]-d)) <= .2:
            result[i] = np.median(values[agree])


def measure_segments(left, right, quad, camera, cfg):
    """TL/TR/BR/BL 的当帧候选，缺测为 NaN。各角只从相邻半条竖边取证。"""
    result = np.full(4, np.nan)
    q = np.asarray(quad, dtype=float)
    width, height, f, _, _, baseline = camera
    if (not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray)
            or left.shape != (height, width, 3) or right.shape != left.shape
            or left.dtype != np.uint8 or right.dtype != np.uint8
            or q.shape != (4, 2) or not np.isfinite(q).all()
            or np.min(abs((q - q[::-1])[:, 1])) < 64.
            or np.min(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)) < cfg.min_edge_px):
        return result
    try:
        rays = np.column_stack((q, np.ones(4)))
        depths = np.linalg.solve(np.vstack((rays.T * [1, -1, 1, -1], np.ones(4))), [0., 0., 0., 4.])
    except np.linalg.LinAlgError:
        return result
    if not np.all(depths > 0.):
        return result
    # 至少三个不重叠的短段。禁止越过边界后用零填充得到虚假的强边。
    segments = min(6, int(np.min(abs((q - q[::-1])[:, 1])) * .35 / 9.) + 1)
    t = np.linspace(.08, .43, segments)
    pts = (q[:, None] + (q[::-1] - q)[:, None] * t[None, :, None]).reshape(-1, 2)
    radius = min(10, max(5, round(.008*f)))
    limit = min(width, math.ceil(f * baseline / cfg.position_min_m) + 3)
    half = limit + radius
    inside = np.all((pts >= [half, 4.]) & (pts <= [width-1-half, height-5.]), axis=1)
    if not inside.any():
        return result
    profiles = [_profiles(image, pts[inside], half) for image in (left, right)]
    a, b = (np.concatenate((v[..., 0] - v[..., 2], np.ptp(v, axis=2), v.mean(axis=2)))
            for v in profiles)
    aligned = _mutual(a, b, radius, limit, cfg)
    # 多个通道测量同一处，不重复计票。色差可避开反射与背后纹理造成的亮度峰。
    chroma, span, light = np.split(aligned, 3)
    votes = np.full(len(pts), np.nan)
    color = np.where(np.isfinite(chroma), chroma, span)
    votes[inside] = np.where(np.isfinite(color), color, light)
    contradicted = np.zeros(len(pts), dtype=bool)
    contradicted[inside] = ((abs(chroma-span) > cfg.disparity_sigma_px)
                            | (abs(color-light) > cfg.max_disp_residual_px))
    votes[contradicted] = np.nan
    factors = 1. + t * (depths / depths[::-1] - 1.)[:, None]
    _aggregate(result, votes, factors, q, cfg)
    # 亮度和色差无法单独辨识细框时，联合三色和相邻像素差分再做双向唯一峰检查。
    # 只复测缺失端点，不用历史、另一端或已拟合平面挑选峰值。
    # 多通道明确指向不同框条时，禁止把它当作缺测再挑一个峰。
    missing = np.repeat(~np.isfinite(result), segments) & inside & ~contradicted
    if missing.any():
        a, b = (v[missing[inside]] for v in profiles)
        a, b = (np.concatenate((v, 2. * np.gradient(v, axis=1)), axis=2) for v in (a, b))
        votes[:] = np.nan
        # 至少留一列给中心差分，拒绝用剖面端点处的单侧梯度。
        narrow = min(radius - 1, max(3, round(.7 * radius)))
        votes[missing] = _mutual(a, b, narrow, limit, cfg)
        _aggregate(result, votes, factors, q, cfg)
    return result


def review_segments(left, right, quad, ds, samples, camera, cfg, *, peer=None):
    """补测缺角。短段、二维交点和当前平面必须形成同一个解。"""
    from .locate import estimate
    from .plugin import _match

    old = np.asarray(ds, float)
    good = np.isfinite(old)
    q = np.asarray(quad, float)
    if np.isfinite(samples).sum() < 3:
        return None
    lk = np.asarray(_match(left, right, np.ascontiguousarray(q, np.float32), cfg), float)
    tolerance = min(.8, cfg.max_disp_residual_px)
    supported = abs(samples - lk) <= tolerance
    if supported.sum() < 2:
        return None
    if peer is not None:
        peer = np.asarray(peer, float)
        if peer.shape != q.shape or not np.isfinite(peer).all():
            return None
        dx, dy = (q-peer).T
        if np.max(abs(dy)) > min(1., cfg.max_y_px) or np.min(dx) < cfg.min_disp_px:
            return None
        # 沿单根竖边平移的图像无法限定 y；缺光流处必须有独立右框实测。
        usable = (abs(samples-dx) <= tolerance) & (~np.isfinite(lk) | supported)
    else:
        usable = supported
    usable &= (~good | (abs(samples-old) <= tolerance))
    if usable.sum() < 3 or np.count_nonzero(usable & supported) < 2:
        return None
    # 不把被否决的旧量测当作空缺。两边必须有互相支持的角，仍受原单帧几何门限限制。
    if np.any(good & np.isfinite(samples) & (abs(samples-old) > cfg.max_disp_residual_px)):
        return None
    values = [float(d) if used else None for d, used in zip(samples, usable)]
    try:
        estimate(dict(quad=q, disp=values), camera, cfg)
    except (ValueError, np.linalg.LinAlgError):
        return None
    return values
