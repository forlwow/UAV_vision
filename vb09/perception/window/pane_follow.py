"""用位姿预测限定搜索范围，再在当帧双目重测同一组窗边。"""
import numpy as np

from .plugin import _match
from .tracker import _check_quad, _patches


def adjacent(box, boxes):
    """同排相邻窗格的尺寸与间距检查，仅决定是否启用逐边复测。"""
    lo, hi = np.asarray(box, dtype=float).reshape(2, 2)
    for other in boxes:
        a, b = np.asarray(other, dtype=float).reshape(2, 2)
        dx, dy = np.abs((a+b-lo-hi)*.5)/(hi-lo)
        size = (b-a)/(hi-lo)
        if (.75 <= dx <= 1.35 and dy < .28 and size.min() >= .65 and size.max() <= 1.55):
            return True
    return False


def _corners(gray, rough):
    """在四边附近找一致的梯度峰。按边分别拟合，交点不可由投影替代。"""
    import cv2
    start = rough.astype(float)
    edge = np.roll(start, -1, axis=0) - start
    length = np.linalg.norm(edge, axis=1)
    normal = np.column_stack((-edge[:, 1], edge[:, 0])) / length[:, None]
    t = np.linspace(.08, .92, 56)
    xy = start[:, None] + edge[:, None] * t[None, :, None]
    coords = xy[:, :, None] + normal[:, None, None] * np.arange(-6, 7)[None, None, :, None]
    strip = cv2.remap(gray, np.float32(coords.reshape(-1, 13, 2)), None,
                      cv2.INTER_LINEAR).astype(float).reshape(4, len(t), -1)
    grad = strip[:, :, 2:] - strip[:, :, :-2]
    strengths = np.abs(grad)
    # 拟合四根线。用靠近前一帧同一条边的梯度峰，避免内外沿间反复跳动。
    lines = []
    for a, u, v, mag in zip(start, edge, normal, strengths):
        peak = 1 + (mag[:, 1:-1] / (1. + .12 * np.arange(-4, 5)**2)).argmax(1)
        ix = np.arange(len(t))
        m = mag[ix, peak]
        l, r = mag[ix, peak-1], mag[ix, peak+1]
        # 整像素阶跃可产生两个等高峰，允许平台边缘但仍拒绝平坦梯度。
        good = (m >= 8.) & (m >= l) & (m >= r) & ((m > l) | (m > r))
        offset = peak - 5. + .5 * (r-l) / np.maximum(2*m-l-r, 1.e-6)
        A = np.column_stack((np.ones_like(t), t))
        for radius in (1.8, 1., .65, None):
            if good.sum() < 16 or np.ptp(t[good]) < .48:
                return None
            intercept, slope = np.linalg.lstsq(A[good], offset[good], rcond=None)[0]
            if radius is not None:
                good &= np.abs(offset - intercept - t*slope) < radius
        lines.append((a + intercept * v, u + slope * v))
    corners = []
    for i, (a, u) in enumerate(lines):
        b, v = lines[i-1]
        mat = np.column_stack((u, -v))
        if abs(np.linalg.det(mat)) < .40*np.linalg.norm(u)*np.linalg.norm(v):
            return None
        corners.append(a + u*np.linalg.solve(mat, b-a)[0])
    q = np.float32(corners)
    return q if np.linalg.norm(q-rough, axis=1).max() < 5. else None


def follow_pane(previous, gray, left, right, projected, camera, cfg):
    """需有上一帧实测角、当前四边、右目对应及一致性验证，不使用预测点充数。"""
    import cv2
    old, q = previous
    guess = np.float32(projected)
    try:
        _check_quad(guess, gray.shape, cfg.min_edge_px)
        opts = dict(winSize=(25, 25), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        cur, ok, _ = cv2.calcOpticalFlowPyrLK(old, gray, q, guess.copy(), **opts)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, old, cur, q.copy(), **opts)
        good = ((ok[:, 0] > 0) & (valid[:, 0] > 0) & (np.linalg.norm(back-q, axis=1) <= 1.5)
                & (np.linalg.norm(cur-guess, axis=1) < 12.))
        if good.sum() < 3:
            return None
        cur[~good] = guess[~good] + np.median(cur[good]-guess[good], axis=0)
        _check_quad(cur, gray.shape, cfg.min_edge_px)
        if np.count_nonzero(good & ((_patches(gray, cur, 19)*_patches(old, q, 19)).sum(1) > .68)) < 3:
            return None
        uv = _corners(gray, cur)
        if uv is None:
            return None
        _check_quad(uv, gray.shape, cfg.min_edge_px)
        d = np.asarray(_match(left, right, uv, cfg), float)
        if np.isfinite(d).sum() < 3:
            return None
        # 一处反光会骗过双向 LK。仅用三处以上一致视差初始化右目找边，
        # 仍须四根右目边全部实测，且实测视差与其余 LK 一致。
        median = np.nanmedian(d)
        if np.nanmax(d)-np.nanmin(d) > max(2., .25*median):
            inliers = np.abs(d - median) <= max(1., .13 * median)
            if inliers.sum() < 3:
                return None
            d[~inliers] = np.nan
        peer = uv.copy()
        peer[:, 0] -= np.where(np.isfinite(d), d, np.nanmedian(d))
        found = _corners(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), peer)
        if found is None:
            return None
        _check_quad(found, gray.shape, cfg.min_edge_px)
        dx, dy = (uv-found).T
        if (np.min(dx) < cfg.min_disp_px or np.max(np.abs(dy)) > cfg.max_y_px
                or (np.isnan(d).any() and np.ptp(dx) > max(2., .25 * np.median(dx)))
                or np.nanmax(np.abs(dx-d)) > 1.5*cfg.max_disp_residual_px):
            return None
    except (ValueError, np.linalg.LinAlgError):
        return None
    return dict(box=np.r_[uv.min(0), uv.max(0)].tolist(), raw_quad=uv.tolist(),
                right_quad=found.tolist(), track=None, corner_source="stereo_lines",
                stereo_depth_m=float(camera[2]*camera[-1]/np.nanmedian(d)), followed_edges=True)
