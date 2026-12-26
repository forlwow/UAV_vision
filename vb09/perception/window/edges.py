"""在巡检组已选定的边界附近拟合直边。不搜索其他窗格、不补缺角。"""
import numpy as np


def _edge(gray, a, b):
    import cv2
    edge = b - a
    length = np.linalg.norm(edge)
    normal = np.array([-edge[1], edge[0]]) / length
    # 跳过交点，在法线方向 ±3 px 内找同一极性的梯度峰。
    t = np.linspace(.10, .90, min(80, int(length / 2)))
    xy = a + t[:, None] * edge
    coords = xy[:, None, :] + normal * np.arange(-5, 6)[None, :, None]
    samples = cv2.remap(gray, coords.astype(np.float32), None, cv2.INTER_LINEAR).astype(float)
    gradient = samples[:, 2:] - samples[:, :-2]
    weights = np.abs(gradient)
    rows = np.arange(len(t))
    peak = 1 + weights[:, 1:-1].argmax(axis=1)
    y = weights[rows, peak]
    l, r = weights[rows, peak - 1], weights[rows, peak + 1]
    valid = (y >= 15) & (y > l) & (y >= r)
    sign = np.sign(gradient[rows, peak])
    valid &= sign == np.sign(sign[valid].sum())
    offsets = peak - 4 + .5 * (r - l) / np.maximum(2 * y - l - r, 1e-6)
    # 迭代剔除反光、把手和窗框交叉处的离群点。线段两端都须有支持。
    A = np.column_stack([np.ones_like(t), t])
    for radius in (1., .65, .5):
        if valid.sum() < max(6, .55 * len(t)) or np.ptp(t[valid]) < .55:
            return None
        coef = np.linalg.lstsq(A[valid], offsets[valid], rcond=None)[0]
        valid &= np.abs(A @ coef - offsets) <= radius
    if valid.sum() < max(6, .55 * len(t)) or np.ptp(t[valid]) < .55:
        return None
    start, slope = np.linalg.lstsq(A[valid], offsets[valid], rcond=None)[0]
    return a + start * normal, edge + slope * normal


def refine_corners(left, quad):
    """至少两条可靠边才参与求交，弱边保留给定直线。单角移动超过 4 px 则整组回退。"""
    import cv2
    gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    q = np.asarray(quad, float)
    lines = []
    count = 0
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        fitted = _edge(gray, a, b)
        lines.append(fitted or (a, b - a))
        count += int(fitted is not None)
    if count < 2:
        return quad, 0
    refined = []
    for i, (a, u) in enumerate(lines):
        b, v = lines[i - 1]
        matrix = np.column_stack((u, -v))
        if abs(np.linalg.det(matrix)) < .2 * np.linalg.norm(u) * np.linalg.norm(v):
            return quad, 0
        refined.append(a + np.linalg.solve(matrix, b - a)[0] * u)
    refined = np.asarray(refined, np.float32)
    if (np.max(np.linalg.norm(refined - q, axis=1)) > 4 or np.any(refined < 7)
            or np.any(refined > np.array(gray.shape[::-1]) - 8)
            or not cv2.isContourConvex(refined)):
        return quad, 0
    return refined, count
