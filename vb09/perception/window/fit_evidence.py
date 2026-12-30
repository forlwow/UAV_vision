"""滚动单窗拟合的测量证据。仅使用原始观测，不据此修正视差或提高精度。"""
import numpy as np


def _baseline(rays, cfg):
    # 以首次定窗所需的总视差角分配相邻视点的最小间隔。
    # 原地转动相机不会改变光心到同一世界点的射线。
    spacing = cfg.min_parallax_deg / (cfg.min_hits - 1)
    distinct = (rays[:-1] @ rays[-1] < np.cos(np.radians(spacing))).all()
    return bool(distinct)


def _coherent(stamps, mask, count, cfg):
    times = stamps[mask]
    return len(times) >= count and times[-1] - times[0] + 1.e-9 >= cfg.min_fit_span_s


def _peer_conflict(views, stamps, disp, sensitivity, cfg):
    """左右两根竖边都出现同向分歧。每次曝光至多一票，缺测不算反证。"""
    paired = [i for i, v in enumerate(views) if v.veto_dx is not None]
    if len(paired) < cfg.min_hits:
        return False
    delta = np.array([views[i].veto_dx for i in paired]) - disp[paired]
    # 至少三个角有视差和极线有效的右图交点，同根竖边两端合为一次观测。
    sides = np.column_stack((np.nanmean(delta[:, [0, 3]], axis=1),
                             np.nanmean(delta[:, [1, 2]], axis=1)))
    for sign in (-1., 1.):
        # 双目交点和局部匹配两种测量本身都可能偏，不选取其中一个当真值。
        common = (sign * sides).min(axis=1)
        bad = (common > .5 * cfg.disparity_sigma_px) & (common * sensitivity[paired] > cfg.max_center_sigma_m)
        mask = np.zeros(len(stamps), dtype=bool)
        mask[paired] = bad
        if (_coherent(stamps, mask, max(cfg.min_hits, .75 * len(paired)), cfg)
                and stamps[-1] - stamps[mask][-1] <= cfg.lost_timeout + 1.e-9):
            return True
    return False


def _corner_rechecks(views, expected, corner, cfg):
    """新拟合逐次核对同一曝光的窄条。分段有异议时保留原反证。"""
    checked = np.zeros(len(views), dtype=bool)
    for j, view in enumerate(views):
        if view.corner_review is None or view.corner_review[0] != corner:
            continue
        narrow = view.corner_review[1]
        if view.segment_disp is not None:
            segment = view.segment_disp[corner]
            if np.isfinite(segment) and abs(segment - narrow) > cfg.disparity_sigma_px:
                continue
        checked[j] = abs(narrow - expected[j, corner]) <= cfg.disparity_sigma_px
    return checked


def _segment_review(views, stamps, expected, fit, corner, cfg, excluded):
    """分段复测未参与拟合，要求有足够多当拍实测覆盖争议角及另一竖边。"""
    independent = [i for i, v in enumerate(views) if not excluded[i] and v.segment_disp is not None]
    if len(independent) < cfg.min_hits:
        return None
    segments = np.array([views[i].segment_disp for i in independent])
    present = np.isfinite(segments)
    use = (present.sum(1) >= 3) & present[:, corner]
    times = stamps[independent]
    if (not _coherent(times, use, cfg.min_hits, cfg)
            or stamps[-1] - times[use][-1] > cfg.min_fit_span_s + 1.e-9):
        return None
    # 同一曝光中四个角共享位姿误差，先合成一票。将视差差异折算成沿法线
    # 的距离差，仅供检查共偏量级。单个大错或两边反向分歧都不能作为佐证。
    pred = expected[independent][use]
    delta = segments[use] - pred
    swing = np.nanmean(delta[:, [0, 3]], axis=1) - np.nanmean(delta[:, [1, 2]], axis=1)
    if (np.nanmax(abs(delta)) > cfg.max_disp_residual_px
            or np.median(abs(delta[:, corner])) > cfg.disparity_sigma_px
            or np.nanpercentile(abs(delta), 75) > cfg.disparity_sigma_px
            or abs(np.median(swing)) > cfg.disparity_sigma_px):
        return None
    impact = fit["plane_distance_m"] * np.nanmedian(delta / pred, axis=1)
    return float(np.median(impact))


def fit_evidence(views, fit, camera, cfg):
    """保留有序曝光，用于跨拟合去重。不同机位的反证和有方向的残差独立检查。"""
    stamps = np.array([v.stamp for v in views], float)
    origins = np.array([v.origin for v in views])
    rays = fit["center_world_m"] - origins
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    evidence = dict(stamps=stamps.tolist(), new_view=_baseline(rays, cfg), conflict=False)
    xyz = np.asarray(fit["corners_world_m"])
    z = np.array([(xyz - v.origin) @ v.rotation[:, 2] for v in views])
    fb = camera[2] * camera[5]
    # d = fB/Z。用深度对视差的一阶灵敏度判断同样的像素分歧是否值得复测。
    sensitivity = np.median(z, axis=1)**2 / fb
    disp = np.array([v.disp for v in views])
    if _peer_conflict(views, stamps, disp, sensitivity, cfg):
        evidence.update(conflict=True, reason="peer_disagreement")
        return evidence

    # 单帧去掉的一角不参与拟合。只有同一角多次主动否决、极少支持、
    # 残差同向且潜在深度影响大时才降级。无匹配、偶发离群不构成反证。
    support = np.isfinite(disp)
    weak = np.flatnonzero(support.sum(0) < len(views) / 3.)
    if not len(weak):
        return evidence
    expected = fb / z
    for i in weak:
        rejected = np.array([np.nan if v.rejected_disp is None else v.rejected_disp[i] for v in views])
        delta = rejected - expected[:, i]
        measured = np.isfinite(rejected)
        checked = _corner_rechecks(views, expected, i, cfg)
        # 粗估将同一偏差分摊到四个角产生的深度变化，不将其直接加到估计值。
        large = (abs(delta) > cfg.disparity_sigma_px) & (abs(delta) * sensitivity / 4. > cfg.max_center_sigma_m)
        # 至少两次不同曝光独立复现同向的宽条误配。只抵消各自那一票，
        # 不把窄条转成内点，也不让重叠的分段再次背书。
        resolved = np.zeros(len(views), dtype=bool)
        for direction in (delta < 0., delta > 0.):
            confirmed = large & direction & checked
            if confirmed.sum() >= 2:
                resolved |= confirmed
        if resolved.any():
            # 也要从另一方向的分母剔除，避免误配稀释剩余的强反证。
            measured &= ~resolved
            large &= ~resolved
            evidence["corner_review"] = dict(corner=int(i), stamps=stamps[resolved].tolist(),
                                              remaining=int(large.sum()))
        # 若该角仍缺测，等反证退出原滚动历史。连续两次重新成为内点也可解除警告。
        for sign in (-1., 1.):
            offset = sign * delta
            bad = large & (offset > 0.)
            if (_coherent(stamps, bad, max(3, .75 * measured.sum()), cfg)
                    and np.median(offset[bad]) > 2. * cfg.disparity_sigma_px and not support[-2:, i].all()):
                check = _segment_review(views, stamps, expected, fit, i, cfg, resolved)
                evidence.update(corner=int(i), disputed=int(bad.sum()),
                                median_offset_px=float(np.median(delta[bad])), segment_offset_m=check)
                if check is None or abs(check) > cfg.max_center_sigma_m:
                    evidence.update(conflict=True, reason="repeated_corner_conflict")
                    return evidence
                # 仅消除本角反证。拟合本身仍需通过原有全部门限。
                break
    return evidence
