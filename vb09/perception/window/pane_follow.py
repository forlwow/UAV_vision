"""用位姿预测限定搜索范围，再在当帧双目重测同一组窗边。"""
import numpy as np

from .plugin import _match
from .pane_edges import _strips, _support, measure_edges, review_rim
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


def _corners(gray, rough, *, color=None):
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
    if color is not None:
        # 反光会把竖框的最强亮度峰推向室内。复查时独立测量有符号色差峰，
        # 只重采两条窄带，保留原亮度图中的横档。
        bands = cv2.remap(color, np.float32(coords[1::2].reshape(-1, 13, 2)), None, cv2.INTER_LINEAR)
        strip[1::2] = 2.*(bands[..., 0].astype(float) - bands[..., 2]).reshape(2, len(t), -1)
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


def _track(old, q, gray, guess, cfg, allow_retry=False, *, native=False):
    """重复窗棂在粗金字塔上易混叠。失败时单独用细尺度复测，不能拼接两次的投票。"""
    import cv2
    retry = None
    for level, size in (((0, 25),) if native else ((2, 25), (1, 17))):
        opts = dict(winSize=(size, size), maxLevel=level, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        cur, ok, _ = cv2.calcOpticalFlowPyrLK(old, gray, q, guess.copy(), **opts)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, old, cur, q.copy(), **opts)
        good = ((ok[:, 0] > 0) & (valid[:, 0] > 0) & (np.linalg.norm(back-q, axis=1) <= min(1.5, cfg.max_fb_px))
                & (np.linalg.norm(cur-guess, axis=1) < 12.))
        if good.sum() < 3:
            continue
        cur[~good] = guess[~good] + np.median(cur[good]-guess[good], axis=0)
        _check_quad(cur, gray.shape, cfg.min_edge_px)
        reliable = good & ((_patches(gray, cur, 19)*_patches(old, q, 19)).sum(1) > .68)
        if reliable.sum() < 3:
            continue
        if not native:
            uv = _corners(gray, cur)
            if uv is not None:
                return uv
        # 单角可能吸到同窗的另一条平行边。其余三角的位移只能重置搜索中心，
        # 仍须重新测得四条边并通过后续右目独立检查，不能填入预测角。
        if allow_retry:
            shift = np.median(cur[reliable]-guess[reliable], axis=0)
            if np.count_nonzero(reliable & (np.linalg.norm(cur-guess-shift, axis=1) < 2.)) >= 3:
                retry = guess + shift
    return _corners(gray, retry) if retry is not None else None


def follow_pane(previous, gray, left, right, projected, camera, cfg, allow_retry=False, diagnostics=None,
                edge_prior=None, *, native=False):
    """需有上一帧实测角、当前四边、右目对应及一致性验证，不使用预测点充数。"""
    import cv2
    old, q = previous
    guess = np.float32(projected)
    try:
        _check_quad(guess, gray.shape, cfg.min_edge_px)
        uv = _track(old, q, gray, guess, cfg, allow_retry, native=native)
        if uv is None:
            return None
        _check_quad(uv, gray.shape, cfg.min_edge_px)
        if diagnostics is not None:
            # 只保留当拍左图实测的四线交点。右图后续失败时可独立复核，不能直接交出。
            diagnostics["tracked_quad"] = uv
        d = np.asarray(_match(left, right, uv, cfg), float)
        if np.isfinite(d).sum() < 3:
            return None
        # 已获得独立视差。若下游左右边线或几何不一致，调用方不能当作空拍。
        if diagnostics is not None:
            diagnostics["measured_stereo"] = True
        # 一处反光会骗过双向 LK。仅用三处以上一致视差初始化右目找边，
        # 仍须四根右目边全部实测，且实测视差与其余 LK 一致。
        median = np.nanmedian(d)
        if np.nanmax(d)-np.nanmin(d) > max(2., .25*median):
            inliers = np.abs(d - median) <= max(1., .13 * median)
            if inliers.sum() < 3:
                return None
            d[~inliers] = np.nan
        other = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        # 四角 LK 视差不一致会令搜索边倾斜。用统一平移再找一次右图实测线。
        # 两种初值都沿用同一次独立视差和行坐标检查，不用中值代替右目交点。
        fallback = None
        for offset in (np.where(np.isfinite(d), d, np.nanmedian(d)), np.nanmedian(d)):
            peer = uv.copy()
            peer[:, 0] -= offset
            found = _corners(other, peer)
            if found is None:
                continue
            _check_quad(found, gray.shape, cfg.min_edge_px)
            dx, dy = (uv-found).T
            if (np.min(dx) < cfg.min_disp_px or np.max(np.abs(dy)) > cfg.max_y_px
                    or (np.isnan(d).any() and np.ptp(dx) > max(2., .25 * np.median(dx)))):
                continue
            err = np.abs(dx-d)
            if np.nanmax(err) <= 1.5 * cfg.max_disp_residual_px:
                fallback = None
                break
            # 一处轻微交点分歧只可在其余三角严格一致时舍弃。保留原测量，
            # 下游会禁用分歧角视差，不能借同一次光流或 NCC 再补回。
            if (fallback is None and np.max(err) <= min(2., 2.*cfg.max_disp_residual_px)
                    and np.sum(err <= min(.60, cfg.max_disp_residual_px)) == 3
                    and np.max(np.abs(dy)) <= .75 and np.ptp(dx) <= max(2., .25*np.median(dx))):
                fallback = found, int(np.argmax(err))
        else:
            if fallback is None:
                return None
            found, disputed = fallback
            d[disputed] = np.nan
        support, revised = measure_edges(gray, other, uv, found, d, cfg,
                                         edge_prior if fallback is None else None)
        if revised is not None:
            _check_quad(revised, gray.shape, cfg.min_edge_px)
            found = revised
    except (ValueError, np.linalg.LinAlgError):
        return None
    return _measurement(uv, found, d, camera, support, revised is not None,
                        disputed if fallback is not None else None)


def _measurement(uv, found, d, camera, support, recovered, disputed):
    result = dict(box=np.r_[uv.min(0), uv.max(0)].tolist(), raw_quad=uv.tolist(),
                  right_quad=found.tolist(), track=None, corner_source="stereo_lines",
                  stereo_depth_m=float(camera[2]*camera[-1]/np.nanmedian(d)), followed_edges=True,
                  edge_confidence=abs(support).tolist(), edge_polarity=np.sign(support).tolist())
    if recovered:
        result["edge_recovered"] = True
    if disputed is not None:
        result["disputed_index"] = disputed
    return result


def recover_chroma(gray, left, right, uv, projected, camera, cfg):
    """已跟住同格但左右交点与 LK 不一致。只在原边附近用色差重测同一整格。"""
    import cv2
    q = _corners(gray, uv, color=left)
    if q is None or np.max(np.linalg.norm(q-uv, axis=1)) > min(4., .05*np.min(np.ptp(uv, axis=0))):
        return None
    movement = q-projected
    if (np.max(np.linalg.norm(movement, axis=1)) > 8.
            or np.max(np.linalg.norm(movement-movement.mean(0), axis=1)) > cfg.max_reprojection_px):
        return None
    _check_quad(q, gray.shape, cfg.min_edge_px)
    d = np.asarray(_match(left, right, q, cfg), float)
    if np.isfinite(d).sum() < 3 or np.nanmax(d) - np.nanmin(d) > max(2., .25*np.nanmedian(d)):
        return None
    other = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    peer = _corners(other, q - [np.nanmedian(d), 0.], color=right)
    if peer is None:
        return None
    _check_quad(peer, gray.shape, cfg.min_edge_px)
    dx, dy = (q-peer).T
    if (np.min(dx) < cfg.min_disp_px or np.max(abs(dy)) > min(1., cfg.max_y_px)
            or np.ptp(dx) > max(2., .25*np.nanmedian(d))
            or np.nanmax(abs(d-dx)) > 1.5*cfg.max_disp_residual_px):
        return None
    support, _ = measure_edges(gray, other, q, peer, d, cfg)
    if np.min(abs(support[::2])) < .70:
        return None
    # 亮度相同的反射棱仍可能在两眼呈相反的色差。对两条竖边的
    # 同一高度独立核对有符号梯度，不以横档或光流一致代替。
    t = np.linspace(.08, .92, 56)
    samples = [_strips(2.*(im[..., 0].astype(np.float32) - im[..., 2]), corners, t)[0]
               for im, corners in ((left, q), (right, peer))]
    if np.min(abs(_support(np.asarray(samples))[1::2])) < .50:
        return None
    return _measurement(q, peer, d, camera, support, True, None)


def recover_rim(gray, left, right, uv, reference, depth, prior, camera, cfg):
    """到位后跟边失去右目互检时，沿同一圈实测左边复查，避免重新选中窗棂另一侧。"""
    import cv2
    from .stereo import match_window
    # 长期精锁只作否决。小幅共同平移可来自曝光位姿误差，换一条边的形变不能被抵消。
    shift = uv-reference
    common = shift.mean(0)
    if (not np.isfinite(prior).all() or np.min(abs(prior)) < .70
            or np.linalg.norm(common) > min(9., .06*np.min(np.ptp(reference, axis=0)))
            or np.max(np.linalg.norm(shift-common, axis=1)) > cfg.max_reprojection_px):
        return None
    conflicts = set()
    d = np.asarray(match_window(left, right, uv, cfg, camera, conflicts=conflicts), float)
    expected = camera[2]*camera[-1]/depth
    if (len(conflicts) > 1 or np.isfinite(d).sum() < 3
            or np.nanmax(abs(d-expected)) > cfg.max_disp_residual_px):
        return None
    other = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    # 只用当前图的视差给出搜索带。四条右边都要独立拟合，不能平移复制左角。
    peer = _corners(other, uv-[np.nanmedian(d), 0.])
    if peer is None:
        return None
    measured = review_rim(gray, other, uv, peer, d, expected, prior, cfg)
    if measured is None:
        return None
    found, support = measured
    _check_quad(found, gray.shape, cfg.min_edge_px)
    return _measurement(uv, found, d, camera, support, True, next(iter(conflicts), None))
