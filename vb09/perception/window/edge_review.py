"""已选单格的横边复核。几何只选搜索范围，左右图分别提供实际边线。"""
import numpy as np

from .edges import _edge
from .locate import estimate
from .stereo import match_window
from .tracker import _check_quad


_PAIRS = ((0, 1), (3, 2))  # 每条横边从左到右


def _suspect(q, d, down, camera, cfg):
    """两条竖边吻合重力，横边只有一条符合双目视差趋势时，返回另一条。"""
    _, _, f, cx, cy, _ = camera
    rays = np.column_stack((q - [cx, cy], np.full(4, f)))
    height = rays @ down
    if np.min(abs(height)) < max(12., .10 * np.ptp(q[:, 1])):
        return None  # 横档过于靠近地平线，其两端不能可靠确定水平方向。
    for a, b in ((0, 3), (1, 2)):
        side = q[b] - q[a]
        along = f * down[:2] - rays[[a, b], :2].mean(0) * down[2]
        off = abs(side[0] * along[1] - side[1] * along[0])
        if (side @ along <= 0. or np.linalg.norm(along) < .2 * f
                or off > min(2., cfg.max_reprojection_px) * np.linalg.norm(along)):
            return None
    measured = np.array([d[j] - d[i] for i, j in _PAIRS])
    use = np.isfinite(measured)
    models = []
    for i, j in _PAIRS:
        # 同一水平边上 (下向量 · 射线) / 视差 为常数。与两条竖边共同
        # 确定一个候选面，尺度只取自该拍的有效测距。拒绝接近退化的投影。
        direction = height[i] * rays[j] - height[j] * rays[i]
        plane = np.cross(down, direction)
        scale = rays @ plane
        if scale.min() * scale.max() <= 0.:
            return None
        plane *= np.nanmedian(d / scale)
        pred = rays @ plane
        gradient = np.array([pred[b] - pred[a] for a, b in _PAIRS])
        models.append((plane, pred, gradient[use]))
    for k, (_, _, wrong) in enumerate(models):
        plane, pred, good = models[1-k]
        delta = measured[use]
        if (np.all(wrong * delta < 0.) and np.all(good * delta > 0.)
                and np.min(abs(wrong - delta)) > np.sqrt(2.) * cfg.disparity_sigma_px
                and np.median(abs(good - delta)) <= cfg.disparity_sigma_px
                and np.nanmax(abs(pred - d)) <= min(2. * cfg.disparity_sigma_px,
                                                      cfg.max_disp_residual_px)):
            i, j = _PAIRS[k]
            level = height / pred
            if abs(level[j] - level[i]) * min(pred[i], pred[j]) <= 2. * cfg.max_reprojection_px:
                return None
            line = down - .5 * (level[i] + level[j]) * plane
            if abs(line[1]) > .5 and abs(line[0] / line[1]) <= .5:
                return k, pred, -line[0] / line[1], plane
    return None


def _lines(gray, a, b, slope, radius):
    """保留带内不同位置、正负极性的连续直边。方向先验只用于聚类。"""
    if b[0] - a[0] < 24.:
        return []
    x = np.unique(np.rint(a[0] + np.linspace(.1, .9, 96) * (b[0] - a[0])).astype(int))
    center = np.rint(np.interp(x, [a[0], b[0]], [a[1], b[1]])).astype(int)
    rows = center + np.arange(-radius, radius + 1)[:, None]
    if x[0] < 0 or x[-1] >= gray.shape[1] or rows.min() < 1 or rows.max() + 1 >= gray.shape[0]:
        return []
    grad = gray[rows + 1, x].astype(float) - gray[rows - 1, x]
    lines = []
    for sign in (-1, 1):
        g = sign * grad
        l, m, r = g[:-2], g[1:-1], g[2:]
        peaks = (m >= 15.) & (m > l) & (m >= r)
        iy, ix = np.nonzero(peaks)
        if len(ix) < .6 * len(x):
            continue
        y = rows[iy + 1, ix] + .5 * ((r-l) / np.maximum(2*m-l-r, 1.e-6))[peaks]
        u = x[ix]
        bins = np.rint(y - slope * u).astype(int)
        counts = np.bincount(bins - bins.min())
        votes = np.convolve(counts, [1, 1, 1], mode="full")[1:-1]
        for _ in range(6):
            best = int(votes.argmax())
            if votes[best] < .6 * len(x):
                break
            votes[max(0, best-2):best+3] = 0
            valid = abs(bins - bins.min() - best) <= 1
            for limit in (1., .65, .5):
                if np.unique(ix[valid]).size < .6 * len(x):
                    break
                matrix = np.column_stack((u[valid], np.ones(valid.sum())))
                fit = np.linalg.lstsq(matrix, y[valid], rcond=None)[0]
                valid = abs(u * fit[0] + fit[1] - y) <= limit
            if np.unique(ix[valid]).size >= .6 * len(x) and np.ptp(u[valid]) >= .7 * np.ptp(x):
                lines.append((sign, fit))
    return lines


def _supported_ends(gray, a, b, sign):
    """从两个实际交点向内逐列查同极性峰，防止把窗中悬空短条延长到竖框。"""
    span = b[0] - a[0]
    count = min(16, int(.2 * span))
    if count < 4:
        return False
    x = np.arange(count)
    x = np.stack((int(np.ceil(a[0])) + x, int(np.floor(b[0])) - x))
    y = a[1] + (x - a[0]) * (b[1] - a[1]) / span
    rows = np.rint(y).astype(int) + np.arange(-2, 3)[:, None, None]
    grad = sign * (gray[rows + 1, x].astype(float) - gray[rows - 1, x])
    lo, mid, hi = grad[:-2], grad[1:-1], grad[2:]
    peaks = (mid >= 15.) & (mid > lo) & (mid >= hi)
    pos = rows[1:-1] + .5 * (hi - lo) / np.maximum(2 * mid - lo - hi, 1.e-6)
    support = np.any(peaks & (abs(pos - y) <= 1.), axis=0)
    # 交点的头两列可能受竖边影响。四列内须有连续两列，整段至少四分之三有支持。
    adjacent = support[:, :3] & support[:, 1:4]
    return np.all(adjacent.any(axis=1) & (support.sum(axis=1) >= .75 * count))


def _supported_side(gray, corner, opposite):
    """沿实测竖框从交点向内查短段。中段贴线成功不能证明竖框一直延伸到横档。"""
    dx, dy = opposite - corner
    count = min(10, int(.2 * abs(dy)))
    if count < 4:
        return False
    y = np.rint(corner[1] + np.sign(dy) * np.arange(1, count + 1)).astype(int)
    x = np.rint(corner[0] + (y - corner[1]) * dx / dy).astype(int)
    # 横档附近材质可能改变明暗关系。每个端部单独确认一致极性，允许交点处两行混色。
    contrast = gray[y, x + 2].astype(float) - gray[y, x - 2]
    support = np.stack((contrast >= 12., contrast <= -12.))
    adjacent = support[:, :3] & support[:, 1:4]
    return np.any(adjacent.any(axis=1) & (support.sum(axis=1) >= .6 * count))


def _intersections(q, k, sides, lines, cfg, gray, radius):
    """横档分别与本目两条竖边求交。只接受一个角明显偏离的局部修复。"""
    for sign, (m, b) in lines:
        candidate = q.copy()
        for index, (start, vector) in zip(_PAIRS[k], sides):
            denom = vector[1] - m * vector[0]
            if abs(denom) <= .5 * np.linalg.norm(vector):
                break
            candidate[index] = start + (m * start[0] + b - start[1]) / denom * vector
        else:
            moves = np.linalg.norm(candidate-q, axis=1)[list(_PAIRS[k])]
            if moves.min() > min(3., cfg.max_reprojection_px) or moves.max() > radius:
                continue
            try:
                _check_quad(candidate, gray.shape, cfg.min_edge_px)
            except ValueError:
                continue
            i, j = _PAIRS[k]
            if not _supported_ends(gray, candidate[i], candidate[j], sign):
                continue
            if all(_supported_side(gray, candidate[t], start + vector if k == 0 else start)
                   for t, (start, vector) in zip((i, j), sides)):
                yield sign, candidate


def review_crossbar(left, right, detected, quad, disparities, down, camera, cfg):
    """有唯一、独立双目支持的横档才返回新实测。无解或竞争解都沿用原测量。"""
    import cv2
    q, d = np.asarray(quad, float), np.asarray(disparities, float)
    if np.isfinite(d).sum() < 3:
        return None
    suspect = _suspect(q, d, down, camera, cfg)
    if suspect is None:
        return None
    k, pred, slope, plane = suspect
    i, j = _PAIRS[k]
    shortest = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1).min()
    radius = int(min(.15 * shortest, .022 * camera[2]))
    if radius < 5:
        return None
    gray, peer = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (left, right))
    guess = q.copy()
    guess[:, 0] -= pred
    if np.min(guess[:, 0]) < 7:
        return None
    # 复测另三边。左图此前可能只贴合三边，右图投影也不能替代实测。
    sides, other = [], []
    for a, b in ((0, 3), (1, 2), _PAIRS[1-k]):
        original = _edge(gray, q[a], q[b])
        measured = _edge(peer, guess[a], guess[b])
        if original is None or measured is None:
            return None
        start, vector = original
        if max(np.linalg.norm(start-q[a]), np.linalg.norm(start+vector-q[b])) > min(1.5, cfg.max_reprojection_px):
            return None
        p, v = measured
        if max(np.linalg.norm(p-guess[a]), np.linalg.norm(p+v-guess[b])) > min(1.5, cfg.max_y_px):
            return None
        if (a, b) != _PAIRS[1-k]:
            sides.append(original)
            other.append(measured)
    l = _lines(gray, q[i], q[j], slope, radius)
    r = _lines(peer, guess[i], guess[j], slope, radius)
    peers = list(_intersections(guess, k, other, r, cfg, peer, radius))
    accepted = None
    for sign, uv in _intersections(q, k, sides, l, cfg, gray, radius):
        # 检测器的原始四角作为独立边界约束，防止两次各自小幅的调整累加换层。
        moved = int(np.argmax(np.linalg.norm(uv-q, axis=1)))
        delta = np.linalg.norm(uv - detected, axis=1)
        if (delta[moved] > radius or
                np.delete(delta, moved).max() > min(2. * cfg.corner_sigma_px, cfg.max_reprojection_px)):
            continue
        rays = np.column_stack((uv - camera[3:5], np.full(4, camera[2])))
        expected = rays @ plane
        level = (rays @ down) / expected
        if abs(level[j]-level[i]) * max(expected[i], expected[j]) > min(1.5, cfg.max_reprojection_px):
            continue
        indices = [i, j]
        if not any(s == sign and np.max(abs((uv - rq)[indices, 1])) <= min(1., cfg.max_y_px)
                   and np.max(abs((uv - rq)[indices, 0] - expected[indices])) <= min(.8, cfg.max_disp_residual_px)
                   for s, rq in peers):
            continue
        conflicts = set()
        ds = match_window(left, right, uv, cfg, camera, conflicts=conflicts)
        try:
            fit = estimate(dict(quad=uv, disp=ds), camera, cfg)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if (conflicts or moved not in fit["inlier_indices"]
                or np.nanmax(abs(np.asarray(ds, float) - expected)) > min(.6, cfg.max_disp_residual_px)):
            continue
        if accepted is not None and np.max(abs(accepted[0] - uv)) > .5:
            return None
        accepted = np.float32(uv), ds, dict(edge="top" if k == 0 else "bottom", moved_corner=moved,
                                            before_px=q.tolist(), left_lines=len(l), right_lines=len(r))
    return accepted
