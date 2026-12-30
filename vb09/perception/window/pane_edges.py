"""单格上下左右四条实际边的双目支持度。历史只用于限定本拍复测。"""
import numpy as np


def _strips(gray, quad, t, *, nearest=False):
    import cv2
    edge = np.roll(quad, -1, axis=0) - quad
    normal = np.column_stack((-edge[:, 1], edge[:, 0])) / np.linalg.norm(edge, axis=1)[:, None]
    mid = quad[:, None] + edge[:, None] * t[None, :, None]
    xy = mid[:, :, None] + normal[:, None, None] * np.arange(-5, 6)[None, None, :, None]
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    samples = cv2.remap(gray, np.float32(xy.reshape(-1, 11, 2)), None, interp)
    return samples.reshape(4, len(t), 11).astype(float), normal


def _support(samples):
    # 按左上、右上、右下、左下的顺序沿边走，正法向指向格内。
    # 沿边相同位置的两目梯度必须同向。左右错开缺失不能相互补票。
    gradient = samples[..., 5:8] - samples[..., 3:6]
    peaks = np.take_along_axis(gradient, abs(gradient).argmax(-1)[..., None], axis=-1)[..., 0]
    positive = (peaks >= 8.).all(axis=0).mean(axis=1)
    negative = (peaks <= -8.).all(axis=0).mean(axis=1)
    return np.where(positive > negative, positive, -negative)


def _same_level(samples, sign, t):
    """右眼原有长边上，用与左眼实测线相同的灰度过渡重新拟合截距、斜率。"""
    levels = sign * samples
    left, right = levels
    outer = np.median(levels[:, :, :3], axis=2)
    inner = np.median(levels[:, :, 7:10], axis=2)
    level = left[:, 5:6]
    # 两侧背景反差足够且外侧亮度吻合。只取两目各有唯一同向交点的采样。
    good = np.all(inner - outer >= 14., axis=0) & (np.ptp(outer, axis=0) < 8.)
    crossing = (levels[:, :, :-1] <= level) & (levels[:, :, 1:] > level)
    good &= (crossing.sum(axis=2) == 1).all(axis=0)
    i = crossing[1].argmax(1)
    lower = right[np.arange(len(t)), i]
    step = right[np.arange(len(t)), i+1] - lower
    offset = i - 5. + (level[:, 0] - lower) / np.maximum(1., step)
    good &= (abs(offset) <= 2.) & (step >= 4.) & (left[:, 6] - left[:, 4] >= 8.)
    design = np.column_stack((np.ones_like(t), t))
    for radius in (1., .7, .5, None):
        if good.mean() < .50 or np.ptp(t[good]) < .65:
            return None
        coeff = np.linalg.lstsq(design[good], offset[good], rcond=None)[0]
        if radius is not None:
            good &= abs(design @ coeff - offset) < radius
    return coeff


def _intersections(quad, side, normal, coeff):
    """仍和右图独立测得的上下两条边求交，不能从左图平移角点。"""
    start, slope = coeff
    a = quad[side] + normal * start
    u = quad[(side+1) % 4] - quad[side] + normal * slope
    refined = quad.copy()
    for i, j in ((side, side-1), ((side+1) % 4, (side+2) % 4)):
        v = quad[j] - quad[i]
        matrix = np.column_stack((u, -v))
        if abs(np.linalg.det(matrix)) < .4 * np.linalg.norm(u) * np.linalg.norm(v):
            return None
        refined[i] = a + u * np.linalg.solve(matrix, quad[i]-a)[0]
    return refined


def measure_edges(gray, other, uv, peer, disparities, cfg, prior=None):
    """实测边的有符号覆盖率和可选右图复测。原两目及 LK 须先通过原有门限。"""
    t = np.linspace(.06, .94, 96)
    left, _ = _strips(gray, uv, t)
    right, normals = _strips(other, peer, t)
    samples = np.array([left, right])
    support = _support(samples)
    if prior is None:
        return support, None
    # 右目梯度峰可能被窗内纹理拉偏。只复查一根有连续同极性支持的长竖边，
    # 两端 LK 齐全，有足够分散的实测点，且另一根竖边不存在同样的疑点。
    err = abs((uv-peer)[:, 0] - disparities)
    candidates = []
    for side in (1, 3):
        ends = [side, (side+1) % 4]
        if (np.isfinite(err[ends]).all() and err[ends].max() > .60
                and np.linalg.norm(uv[ends[1]]-uv[ends[0]]) * np.ptp(t) >= len(t)):
            candidates.append(side)
    if len(candidates) != 1:
        return support, None
    side = candidates[0]
    sign = np.sign(support[side])
    if min(abs(support[side]), sign * prior[side]) < .70:
        return support, None
    coeff = _same_level(samples[:, side], sign, t)
    if coeff is None:
        return support, None
    revised = _intersections(peer, side, normals[side], coeff)
    if revised is None or np.max(np.linalg.norm(revised-peer, axis=1)) > 1.5:
        return support, None
    dx, dy = (uv - revised).T
    ends = [side, (side+1) % 4]
    if (np.min(dx) < cfg.min_disp_px or np.max(abs(dy)) > min(1., cfg.max_y_px)
            or np.max(abs(dx[ends]-disparities[ends])) > min(.65, cfg.max_disp_residual_px, err[ends].max()-.15)
            or np.ptp(dx) > max(2., .25*np.nanmedian(disparities))
            or np.any(revised < 7.) or np.any(revised > np.array(gray.shape[::-1])-8.)):
        return support, None
    samples[1], _ = _strips(other, revised, t)
    updated = _support(samples)
    if sign * updated[side] < .70:
        return support, None
    return updated, revised


def review_rim(gray, other, uv, peer, disparities, expected, prior, cfg):
    """右图倒角可能拉偏一根竖边。用两目同灰度交点复核，不移动左角或补测争议角。"""
    t = np.linspace(.06, .94, 96)
    left, _ = _strips(gray, uv, t)
    right, normals = _strips(other, peer, t)
    samples = np.array([left, right])
    sign = np.sign(prior)
    support = _support(samples)
    if np.min(support*sign) < .70:
        return None
    err = abs((uv-peer)[:, 0] - disparities)
    sides = [side for side in (1, 3) if np.any(err[[side, (side+1) % 4]] > .60)]
    if len(sides) > 1:
        return None
    if sides:
        side = sides[0]
        if np.linalg.norm(uv[(side+1) % 4]-uv[side])*np.ptp(t) < len(t):
            return None
        coeff = _same_level(samples[:, side], sign[side], t)
        if coeff is None:
            return None
        revised = _intersections(peer, side, normals[side], coeff)
        if (revised is None or np.max(np.linalg.norm(revised-peer, axis=1)) > min(2.5, cfg.max_reprojection_px)
                or np.nanmax(abs((uv-revised)[:, 0]-disparities)) >= np.nanmax(err)):
            return None
        peer = revised
        samples[1], _ = _strips(other, peer, t)
        support = _support(samples)
    dx, dy = (uv-peer).T
    if (np.min(support*sign) < .70 or np.min(dx) < cfg.min_disp_px
            or np.max(abs(dy)) > min(1., cfg.max_y_px)
            or np.max(abs(dx-expected)) > cfg.max_disp_residual_px
            or np.nanmax(abs(dx-disparities)) > min(.8, cfg.max_disp_residual_px)):
        return None
    return peer, support
