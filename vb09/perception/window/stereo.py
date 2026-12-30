"""同一窗格的极线匹配。单帧、无历史，只看当前左右图及外部给定的四角。"""
from dataclasses import replace
import math

import numpy as np

from .plugin import _match


def _peak(src, dst, x, y, rx, ry, limit, reverse=False):
    """在同一行搜索有唯一峰的零均值归一化互相关，用相邻三个分数拟合亚像素峰。"""
    import cv2
    if not (rx <= x < src.shape[1] - rx and ry <= y < src.shape[0] - ry):
        return None
    rows = slice(y - ry, y + ry + 1)
    patch = src[rows, x - rx:x + rx + 1]
    if cv2.meanStdDev(patch)[1].item() < 4.:
        return None
    start = x - rx if reverse else max(0, x - rx - limit)
    stop = x + rx + 1 + (limit if reverse else 0)
    score = cv2.matchTemplate(dst[rows, start:stop], patch, cv2.TM_CCOEFF_NORMED)[0]
    if not reverse:
        score = score[::-1]
    i = int(score.argmax())
    # 峰在搜索区之外、只有一侧支持或存在重复框条时都不外推。
    if i == 0 or i == len(score) - 1 or score[i] < .86:
        return None
    if ((i >= 3 and score[:i - 2].max() >= score[i] - .02)
            or (i + 3 < len(score) and score[i + 3:].max() >= score[i] - .02)):
        return None
    prev, peak, nxt = map(float, score[i - 1:i + 2])
    return i + .5 * (nxt - prev) / max(2 * peak - prev - nxt, 1e-9)


def _patch_disparity(a, b, x, y, rx, ry, limit, cfg, *, lk=None):
    """同行双向唯一峰。直接补角时还要求独立二维光流指向同一处。"""
    d = _peak(a, b, x, y, rx, ry, limit)
    if d is None or d < cfg.min_disp_px:
        return None
    if lk is not None and abs(d - lk) > min(cfg.disparity_sigma_px, cfg.max_disp_residual_px):
        return None
    back = _peak(b, a, x - round(d), y, rx, ry, limit, reverse=True)
    if back is None or abs(d - back) > min(.35, cfg.max_fb_px):
        return None
    return .5 * (d + back)


def _edge_disparity(a, b, start, end, ratio, rx, ry, limit, cfg, *, span=(.04, .32)):
    """只从此角附近同一侧框条取证。平面逆深度沿像素直线线性变化。"""
    votes, seen = [], set()
    for t in np.linspace(*span, 6):
        x, y = np.rint(start + t * (end - start)).astype(int)
        if (x, y) in seen:
            continue
        seen.add((x, y))
        d = _patch_disparity(a, b, x, y, rx, ry, limit, cfg)
        if d is None:
            continue
        # ratio 为该竖边另一端与起点的逆深度之比。尺度完全来自本地左右图实测。
        votes.append(d / (1. + t * (ratio - 1.)))
    if len(votes) < 3:
        return None
    d = float(np.median(votes))
    if np.median(np.abs(np.asarray(votes) - d)) > .20 or not cfg.min_disp_px <= d <= start[0]:
        return None
    return d


def _strip_measurements(gray, peer, color_pair, q, dx, ds, z, limit, cfg):
    """反光改变亮度时，窄条色差仍可保留框条。只复测已被双目支持的角。"""
    import cv2

    def chroma(image):
        channel = cv2.addWeighted(image[:, :, 0], 4., image[:, :, 2], -4., 128.)
        return cv2.GaussianBlur(channel, (3, 11), .6, sigmaY=2.5)

    pairs = ((gray, peer), tuple(chroma(im) for im in color_pair))
    values = [None] * 4
    for i, j in enumerate((3, 2, 1, 0)):
        if ds[i] is None:
            continue
        votes = []
        for a, b in pairs:
            for rx, ry in ((5, 6), (7, 10), (10, 9)):
                d = _edge_disparity(a, b, q[i], q[j], z[i]/z[j], rx, ry, limit, cfg, span=(.09, .44))
                if d is not None:
                    votes.append(d)
        if len(votes) < 2:
            continue
        d = float(np.median(votes))
        if (np.count_nonzero(np.abs(np.subtract(votes, d)) <= cfg.disparity_sigma_px) >= 2
                and abs(d - ds[i]) <= cfg.max_disp_residual_px
                and abs(d - dx[i]) <= min(.75, cfg.max_disp_residual_px)):
            values[i] = d
    return values


def remeasure_sides(gray, peer, quad, right_quad, ds, camera, cfg, *, color_pair=None, slant=None,
                    coarse_candidates=None):
    """斜视时大块可能跨到隔壁窗。只在原三角以上测量的尺度不一致时复测窄条。"""
    from .locate import estimate
    try:
        estimate(dict(quad=quad, disp=ds), camera, cfg)
        return None
    except ValueError as exc:
        if str(exc) != "disparity_conflict":
            return None
    q = np.asarray(quad, dtype=float)
    dx = (q - np.asarray(right_quad, dtype=float))[:, 0]
    _, _, f, _, _, baseline = camera
    limit = min(gray.shape[1], math.ceil(2 * f * baseline / cfg.position_min_m) + 3)
    # 仅把同一竖边上小块的实测视差换算到各自端点。两种宽度、左右方向
    # 和当帧右目交点必须一致，不能从另一条边或模型填补缺失、被否决的角。
    rays = np.column_stack((q, np.ones(4)))
    z = np.linalg.solve(np.vstack((rays.T * [1, -1, 1, -1], np.ones(4))), [0., 0., 0., 4.])
    new = [None] * 4
    for i, j in enumerate((3, 2, 1, 0)):
        if ds[i] is None:
            continue
        a, b = (_edge_disparity(gray, peer, q[i], q[j], z[i] / z[j], rx, 4, limit, cfg)
                for rx in (5, 9))
        if a is None or b is None or abs(a-b) > cfg.disparity_sigma_px:
            continue
        d = .5 * (a+b)
        if abs(d - ds[i]) <= cfg.max_disp_residual_px and abs(d - dx[i]) <= min(.75, cfg.max_disp_residual_px):
            new[i] = d
    try:
        estimate(dict(quad=q, disp=new), camera, cfg)
        return new
    except ValueError as exc:
        if coarse_candidates is not None and str(exc) == "disparity_conflict":
            coarse_candidates.append(new)
        if color_pair is None or slant is None:
            return None
    # 长竖边可把小片的纵向支持扩至半边。横档透视与本次左图矩形须独立同意，
    # 避免误把整格竖边和半格横档拼在一起。仍按原来的米制散布门限验收。
    if np.min(np.abs(q[[3, 2], 1] - q[:2, 1])) < 64.:
        return None
    new = _strip_measurements(gray, peer, color_pair, q, dx, ds, z, limit, cfg)
    try:
        state = estimate(dict(quad=q, disp=new), camera, cfg)
    except ValueError as exc:
        if coarse_candidates is not None and str(exc) == "disparity_conflict":
            coarse_candidates.append(new)
        return None
    from .guidance_fit import slant_gap_deg
    gap = slant_gap_deg(state["center_rect_m"], state["normal_rect"], slant)
    return new if gap <= 8. else None


def _signed_edges(gray, a, b, rows):
    """在同一条竖边附近找单一梯度峰。两条相近的强边不能择优拼接。"""
    x = a[0] + (rows - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
    u = np.rint(x).astype(int)
    if np.min(u) < 4 or np.max(u) + 4 >= gray.shape[1]:
        return None
    strip = gray[rows[:, None], u[:, None] + np.arange(-4, 5)].astype(float)
    grad = strip[:, 2:] - strip[:, :-2]
    mag = np.abs(grad)
    i = np.arange(len(rows))
    j = 1 + mag[:, 1:-1].argmax(axis=1)
    l, m, r = mag[i, j-1], mag[i, j], mag[i, j+1]
    alt = np.max(np.where(abs(np.arange(7) - j[:, None]) > 1, mag, 0.), axis=1)
    xp = u + j - 3. + .5 * (r-l) / np.maximum(2*m-l-r, 1.e-6)
    ok = ((m >= 8.) & (m >= l) & (m >= r) & ((m > l) | (m > r))
          & (alt < .8*m) & (abs(xp - x) <= 2.))
    return xp, np.where(ok, np.sign(grad[i, j]), 0.)


def _paired_measurements(gray, peer, q, right, ds, cfg, *, strip_limit=None):
    """同一行、同一极性的内/外沿独立复测。不可补回缺测或争议角。"""
    rays = np.column_stack((q, np.ones(4)))
    z = np.linalg.solve(np.vstack((rays.T * [1, -1, 1, -1], np.ones(4))), [0., 0., 0., 4.])
    values = [None] * 4
    for i, j in enumerate((3, 2, 1, 0)):
        if ds[i] is None or min(abs(q[j, 1] - q[i, 1]), abs(right[j, 1] - right[i, 1])) < 32.:
            continue
        rows = np.unique(np.rint(q[i, 1] + np.linspace(.09, .42, 12) * (q[j, 1]-q[i, 1])).astype(int))
        left_edge = _signed_edges(gray, q[i], q[j], rows)
        right_edge = _signed_edges(peer, right[i], right[j], rows)
        if left_edge is None or right_edge is None:
            continue
        x, sign = left_edge
        xr, other = right_edge
        same = (sign == other) & (sign != 0)
        if abs(sign[same].sum()) < .67 * len(rows):
            continue
        t = (rows - q[i, 1]) / (q[j, 1] - q[i, 1])
        votes = ((x-xr) / (1. + t * (z[i]/z[j] - 1.)))[same]
        d = float(np.median(votes))
        mad = np.median(abs(votes - d))
        if strip_limit is not None:
            # 饱和度受暗部噪声影响大，须由至少两种大小的同行图块独立双向验证。
            if mad > min(.3, cfg.disparity_sigma_px):
                continue
            patches = [_edge_disparity(gray, peer, q[i], q[j], z[i]/z[j], rx, ry, strip_limit,
                                       cfg, span=(.09, .44)) for rx, ry in ((5, 6), (7, 10), (10, 9))]
            patches = np.asarray([value for value in patches if value is not None])
            if len(patches) < 2:
                continue
            center = float(np.median(patches))
            if (np.count_nonzero(abs(patches - center) <= cfg.disparity_sigma_px) < 2
                    or abs(center - d) > min(.5, cfg.max_disp_residual_px)):
                continue
            d = .5 * (d + center)
        elif mad > .2:
            continue
        tolerance = .8 if strip_limit is not None else .75
        if (abs(d - ds[i]) <= cfg.max_disp_residual_px
                and abs(d - (q[i, 0] - right[i, 0])) <= min(tolerance, cfg.max_disp_residual_px)):
            values[i] = d
    return values


def coarse_range_measurement(quad, right_quad, candidates, camera, cfg, slant, *, images=None, far_pair=None):
    """严格角点、窄条及色差复测均未通过时，只返回单帧粗深度，绝不输出平面。"""
    from .guidance_fit import slant_gap_deg
    from .locate import estimate

    if not candidates or slant is None or cfg.coarse_spread_m <= cfg.max_spread_m:
        return None
    q = np.asarray(quad, float)
    right = np.asarray(right_quad, float)
    dx, dy = (q - right).T
    if not np.isfinite(dy).all() or np.max(abs(dy)) > min(1., cfg.max_y_px):
        return None
    _, _, f, cx, cy, baseline = camera
    fb = f * baseline

    def measurements():
        for candidate in candidates:
            yield candidate, "disparity"
        if images is not None:
            yield _paired_measurements(*images, q, right, candidates[0], cfg), "signed_edges"
        # 只在抵近中缺一个视差、且两条长竖边都可见时复测原三角。不能拼角，
        # 不能从明确冲突的两对视差中另挑一组，也不改变交接或严格测量。
        if (far_pair is not None and sum(d is not None for d in candidates[0]) == 3
                and min(np.min(abs(a[[3, 2], 1] - a[:2, 1])) for a in (q, right)) >= 64.):
            import cv2
            saturation = [cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 1],
                                           (3, 11), .6, sigmaY=2.5) for im in far_pair]
            limit = min(saturation[0].shape[1], math.ceil(2 * fb / cfg.position_min_m) + 3)
            yield _paired_measurements(*saturation, q, right, candidates[0], cfg,
                                       strip_limit=limit), "saturation_edges"

    for ds, source in measurements():
        d = np.asarray(ds, float)
        valid = np.isfinite(d) & (d >= cfg.min_disp_px) & (d <= q[:, 0])
        if valid.sum() < 3:
            continue
        # Z=fB/d。用本次实际视差估计相同亚像素误差对应的深度变化，近距不放宽。
        z = fb / np.median(d[valid])
        limit = float(min(cfg.coarse_spread_m, cfg.coarse_disp_px * z * z / fb))
        if limit <= cfg.max_spread_m:
            continue
        try:
            state = estimate(dict(quad=q, disp=ds), camera, replace(cfg, max_spread_m=limit))
        except ValueError:
            continue
        use = state["inlier_indices"]
        # 按每个有效角复核独立右目交点。四角分为相互冲突的两对时不允许取中间值。
        if not np.all(abs(dx[use] - d[use]) <= min(.8, cfg.max_disp_residual_px)):
            continue
        if valid.all():
            rays = np.column_stack(((q - [cx, cy]) / f, np.ones(4)))
            distances = np.sort(-(rays @ state["normal_rect"]) * fb / d)
            lo, gap, hi = np.diff(distances)
            if gap > cfg.max_spread_m or gap > max(.5 * cfg.max_spread_m, 2. * max(lo, hi)):
                continue
        if (state["plane_distance_m"] < cfg.position_min_m
                or not slant_gap_deg(state["center_rect_m"], state["normal_rect"], slant) <= 8.):
            continue
        return dict(z=float(fb / np.median(d[use])), disp=ds, source=source,
                    spread_m=state["spread_m"], limit_m=limit)
    return None


def review_single_corner(gray, peer, quad, right_quad, ds, wide_flow, camera, cfg):
    """宽条唯一离群时复测同一角。只保存旁证，不补角、不替换原始测量。"""
    from .locate import estimate
    q = np.asarray(quad, float)
    right = np.asarray(right_quad, float)
    d, lk = np.asarray(ds, float), np.asarray(wide_flow, float)
    if (q.shape != (4, 2) or right.shape != q.shape or d.shape != (4,) or lk.shape != d.shape
            or not all(np.isfinite(a).all() for a in (q, right, d, lk))):
        return None
    dx, dy = (q - right).T
    # 要求另外三角的宽条、二维光流、右目交点全部相容。整条边错位不能拆开处理。
    good = ((abs(d - lk) <= cfg.disparity_sigma_px) &
            (abs(d - dx) <= min(.8, cfg.max_disp_residual_px)))
    if good.sum() != 3 or np.min(dx) < cfg.min_disp_px or np.max(abs(dy)) > min(1., cfg.max_y_px):
        return None
    i = int(np.flatnonzero(~good)[0])
    if (not cfg.max_disp_residual_px < abs(d[i] - lk[i]) <= 1.5 * cfg.max_disp_residual_px
            or not .8 < abs(d[i] - dx[i]) <= 1.6
            or abs(lk[i] - dx[i]) > min(.5, cfg.max_disp_residual_px)):
        return None
    sizes = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    if min(sizes[::2]) < 40. or min(abs(q[:2, 1] - q[[3, 2], 1])) < 64.:
        return None
    try:
        single = estimate(dict(quad=q, disp=d), camera, cfg)
        if single["matches"] != 3 or i in single["inlier_indices"]:
            return None
        # 沿原竖边重新搜完整极线。只借用相对深度比，不使用拟合尺度选峰。
        z = np.asarray(single["corners_rect_m"])[:, 2]
        ry = min(8, max(2, int(min(sizes[1::2]) / 24)))
        limit = min(gray.shape[1], math.ceil(2 * camera[2] * camera[5] / cfg.position_min_m) + 3)
        j = 3 - i
        narrow = _edge_disparity(gray, peer, q[i], q[j], z[i] / z[j], 5, ry, limit, cfg)
        if (narrow is None or max(abs(narrow-lk[i]), abs(narrow-dx[i])) > cfg.disparity_sigma_px):
            return None
        trial = d.copy()
        trial[i] = narrow
        if estimate(dict(quad=q, disp=trial), camera, cfg)["matches"] != 4:
            return None
    except (ValueError, np.linalg.LinAlgError):
        return None
    return dict(corner=i, wide_px=float(d[i]), lk_px=float(lk[i]), peer_px=float(dx[i]), narrow_px=narrow)


def match_window(left, right, quad, cfg, camera, *, conflicts=None, wide_flow=None):
    """返回 TL/TR/BR/BL 视差。可另取冲突角序号及原四角均有宽条实测时的光流。"""
    import cv2
    q = np.ascontiguousarray(quad, dtype=np.float32)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise ValueError("bad_quad")
    _, _, f, _, _, baseline = camera
    # 给斜视和临界距离留出搜索余量。实际垂距另由几何模块检查。
    limit = min(left.shape[1], math.ceil(2 * f * baseline / cfg.position_min_m) + 3)
    lk = _match(left, right, q, cfg)
    # 仅凭一条直边，不能检测垂直错位。仍须有至少两个角通过二维 LK 互检。
    if sum(v is not None for v in lk) < 2:
        return [None] * 4
    q = q.astype(float)
    sizes = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    if min(sizes) < cfg.min_edge_px:
        return [None] * 4
    # 由三维矩形两条对角线互相平分求相对 Z。不给定窗宽，也不假设窗面竖直。
    rays = np.column_stack((q, np.ones(4)))
    try:
        z = np.linalg.solve(np.vstack((rays.T * [1, -1, 1, -1], np.ones(4))), [0., 0., 0., 4.])
    except np.linalg.LinAlgError:
        return [None] * 4
    if not np.all(z > 0):
        return [None] * 4
    a, b = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in (left, right))
    rx = min(15, max(3, int(min(sizes[::2]) / 4)))
    ry = min(8, max(2, int(min(sizes[1::2]) / 24)))
    out, agreed, missing = [], 0, []
    for i, j in enumerate((3, 2, 1, 0)):
        d = _edge_disparity(a, b, q[i], q[j], z[i] / z[j], rx, ry, limit, cfg)
        if d is None and lk[i] is not None:
            missing.append(i)
        elif d is not None and lk[i] is not None:
            gap = abs(d - lk[i])
            if gap <= cfg.disparity_sigma_px:
                # 一致时以角点实测为主，减轻沿边取样对远处细框的偏差。
                d = .75 * lk[i] + .25 * d
            if gap <= cfg.max_disp_residual_px:
                agreed += 1
            elif gap > 1.5 * cfg.max_disp_residual_px:
                if conflicts is not None:
                    conflicts.add(i)
                d = None
        out.append(d)
    if agreed < 2:
        return [None] * 4
    if wide_flow is not None and all(d is not None for d in out):
        # 交点或 LK 补出的视差不能再由同一来源证明宽条误配。
        wide_flow.extend(lk)
    # 仅在两角通过互检、仍凑不齐三个角时检查交点。已有或相互冲突的测量均不覆盖。
    radius = min(12, int(min(sizes) // 4))
    if sum(d is not None for d in out) < 3 and radius >= 5:
        for i in missing:
            x, y = np.rint(q[i]).astype(int)
            d = _patch_disparity(a, b, x, y, radius, radius, limit, cfg, lk=lk[i])
            if d is not None and cfg.min_disp_px <= d <= q[i, 0]:
                out[i] = .5 * (lk[i] + d)
    return out
