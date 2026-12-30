"""连排窗的整格、局部框与碎框判别。只复查候选，不能写回关联参考。"""
import numpy as np

from .association_reference import PaneReference
from .guidance_boxes import _iou, _pane_quad, projected_match, spans_row
from .pane_competition import unpartitioned_row, weak_fragments, weak_row


def partial_row(ref: PaneReference, detections, b, predicted):
    """低分短框不能和另两条长框拼成贯穿整格的三联窗。"""
    boxes = np.asarray(detections["boxes"], dtype=float)
    scores = np.asarray(detections["scores"])
    # 竞争框的尺寸范围须与首次关联一致。拒绝投影或当帧实测任一处的歧义。
    if any(projected_match(boxes, scores, box)[1] == "ambiguous" for box in (predicted, b)):
        return False
    lo, hi = b[:2], b[2:]
    coverage = (np.minimum(hi, boxes[:, 2:]) - np.maximum(lo, boxes[:, :2])) / (hi-lo)
    keep = (scores >= .10) | (coverage.max(axis=1) >= .85)
    short = ((~keep) & (coverage.min(axis=1) >= .16) & (coverage.min(axis=1) <= .50)
             & (coverage.max(axis=1) >= .65))
    # 低分短框若有当帧实测的分格线索，不可再当反光丢弃。直接验原轮廓，
    # 避免可点选候选的长宽比或整排筛选把真实窄格提前滤掉。
    for item in detections["items"]:
        if item.get("boundary") != "frame_outer":
            continue
        try:
            q = _pane_quad(item.get("polygon"), ref.size)
        except (TypeError, ValueError):
            continue
        center = q.mean(0)
        if not np.all((lo < center) & (center < hi)):
            continue
        measured = np.r_[q.min(0), q.max(0)]
        if any(_iou(measured, box) >= .45 for box in boxes[short]):
            return False
        span = (np.minimum(hi, measured[2:]) - np.maximum(lo, measured[:2])) / (hi-lo)
        if .16 <= span.min() <= .50 and span.max() >= .65:
            return False
    if spans_row(boxes[keep], lo, hi):
        return False
    # 仅允许一条没有实测轮廓的弱错位框。两个同尺寸候选和强错位框仍否决。
    similar = [i for i, box in enumerate(boxes) if ref._same_extent(box, b, .75)
               and _iou(box, b) >= .35]
    if len(similar) > 1:
        return False
    return not similar or scores[similar[0]] < .10 or _iou(boxes[similar[0]], b) >= .80


def intact_row(ref: PaneReference, detections, predicted, p, rot, t, cfg, gray, right, match):
    """低分内框只能降为短时双目票，永远不能借此建立或续期精锚。"""
    if (ref._identity_hits < 2 or ref.world_quad is None or ref._last_supported is None
            or not 0. < t - ref.world_stamp <= min(1., cfg.lost_timeout) + 1.e-9
            or not 0. < t - ref._last_supported <= .60 + 1.e-9
            or "disputed_index" in match or match.get("temporary_seed")):
        return False
    return (_row_geometry(ref, ref.world_quad, p, rot, match, cfg)
            and unpartitioned_row(detections, predicted, gray, right, match))


def _row_geometry(ref: PaneReference, world, p, rot, match, cfg, *, seed=False):
    """逐角复核视差和投影。早期等深射线可随里程计缓慢漂移，但不能跨过窗棂。"""
    world = np.asarray(world, float)
    if world.shape != (4, 3) or not np.isfinite(world).all():
        return False
    guess = ref._world_pixels(world, p, rot)
    if guess is None:
        return False
    uv = np.asarray(match["raw_quad"])
    z = (world - p) @ rot[:, 2]
    dx = (uv - match["right_quad"])[:, 0]
    tolerance = min(12., (.125 if seed else .08) * np.min(np.ptp(guess, axis=0)))
    return (np.linalg.norm(uv-guess, axis=1).max() <= tolerance
            and abs(match["stereo_depth_m"] - z.mean()) <= max(cfg.max_anchor_shift_m, .05*z.mean())
            and np.max(np.abs(dx-ref.f*ref.camera[-1]/z)) <= cfg.max_disp_residual_px)


def continuous_row(ref: PaneReference, detections, predicted, projected, p, rot, t, cfg, gray, right, match, world):
    """仅复测已连续跟上的整格。内框弱时保留短时观测，不让本拍替下一拍作证。"""
    if (ref.seed is None or ref.seed_z is None or ref._last_supported != ref.stamp
            or ref.without_quad or ref.misses or "disputed_index" in match or match.get("temporary_seed")
            or not 0. < t-ref.stamp <= min(.40, cfg.lost_timeout)+1.e-9):
        return False
    # 须有足够多次独立曝光，四边在每张左右图中的同位置均为同极性。
    history = [(s, e) for s, e in ref._edge_history if ref.stamp-s <= cfg.lost_timeout+1.e-9]
    if (len(history) < cfg.min_hits or history[0][0] != ref.stamp
            or ref.stamp-history[-1][0]+1.e-9 < cfg.min_fit_span_s
            or min(match["edge_confidence"]) < .70
            or any(np.min(e * match["edge_polarity"]) < .70 for _, e in history)):
        return False
    b = np.asarray(match["box"])
    origin, rays = ref.seed
    # 四边须吻合上一拍投影和长期点选射线。有精解时，还要逐个核对全部有效参照。
    if (not ref._guard(b, p, rot) or not ref._same_extent(b, predicted, .95)
            or np.min(b[2:]-b[:2]) < detections.get("min_box_px", 12.)
            or np.max(np.linalg.norm(match["raw_quad"]-projected, axis=1)) > cfg.max_reprojection_px
            or not _row_geometry(ref, origin+ref.seed_z*rays, p, rot, match, cfg, seed=True)
            or ref.world_quad is not None and (
                not 0. < t-ref.world_stamp <= min(1., cfg.lost_timeout)+1.e-9
                or not _row_geometry(ref, ref.world_quad, p, rot, match, cfg))
            or world is not None and not _row_geometry(ref, world, p, rot, match, cfg)):
        return False
    return unpartitioned_row(detections, predicted, gray, right, match, continuous=True)


def review_fragments(ref: PaneReference, left, right, gray, detections, predicted, p, rot, t, cfg,
                      trusted_corners, row_index=None):
    """精锁后独立复测低分残框。返回 None 时继续沿用原有强冲突处理。"""
    from .pane_follow import follow_pane
    boxes = np.asarray(detections["boxes"], float)
    if (ref.outline_image is None or ref.quad is None or ref.stamp is None
            or ref._last_supported is None or not 0. < t-ref.stamp <= .60 + 1.e-9
            or not 0. < t-ref._last_supported <= min(1., cfg.lost_timeout) + 1.e-9):
        return None
    if row_index is None:
        if (projected_match(boxes, detections["scores"], predicted)[1] != "ambiguous"
                or not weak_fragments(detections, predicted, ref.size)):
            return None
    elif trusted_corners is None or not weak_row(detections, predicted, ref.size, row_index):
        return None
    # 近期锚点优先。曝光位姿下的长期精解、近期锚点和上一拍实测应指向同一格。
    # 任何一个来源矛盾都不能择优跳过，且不能仅凭逐帧跟踪解除冲突。
    recent = (ref.world_quad is not None and 0. < t - ref.world_stamp <= .60 + 1.e-9)
    reference = ref._project_points(ref.quad, p, rot)
    if reference is None:
        return None
    tolerance = min(12., .08 * np.min(predicted[2:] - predicted[:2]))
    guesses = []
    for world in (ref.world_quad if recent else None, trusted_corners):
        if world is None:
            continue
        world = np.asarray(world, float)
        if world.shape != (4, 3) or not np.isfinite(world).all():
            return None
        guess = ref._world_pixels(world, p, rot)
        if guess is None or np.linalg.norm(guess-reference, axis=1).max() > tolerance:
            return None
        guesses.append((guess, (world-p) @ rot[:, 2]))
    if not guesses or not ref._trusted(predicted, predicted, p, rot):
        return None
    # 投影只给搜索起点；四条边及右目对应都重新测量。没有实测时不外推。
    diagnostics = {}
    if row_index is None:
        match = follow_pane((ref.outline_image, np.float32(ref.quad)), gray, left, right,
                            guesses[0][0], ref.camera, cfg, True, diagnostics, ref._edge_prior(t, cfg))
    else:
        # 到位前不能以缺测消歧。只允许用原精锁关键帧独立复测，首个得到的
        # 结果必须服从全部核对；不能用另一关键帧覆盖相矛盾的测量。
        for stamp, world, image, pixels in ref._keyframes:
            if not 0. < t - stamp <= min(1., cfg.lost_timeout) + 1.e-9:
                continue
            guess = ref._world_pixels(world, p, rot)
            if guess is None or np.linalg.norm(guess-reference, axis=1).max() > tolerance:
                return None
            match = follow_pane((image, pixels), gray, left, right, guess, ref.camera, cfg, True, diagnostics)
            if match is not None:
                guesses.append((guess, (world-p) @ rot[:, 2]))
                match["keyframe_age_s"] = t - stamp
                break
            if diagnostics.get("measured_stereo"):
                return None
        else:
            return None
    min_iou = max(.45, detections.get("box_iou", .30))
    if match is None:
        if diagnostics.get("measured_stereo"):
            return None
        # 没有实测框可核对时，至少应符合操作者设定的投影重合度。两个
        # 不同深度的平面可能投影重合，另将上次测距变换至当前曝光作否决。
        ray = np.r_[(ref.quad.mean(0) - ref.pp) / ref.f, 1.]
        expected = (ref.p - p + ref.z * (ref.rot @ ray)) @ rot[:, 2]
        if (not any(score > 0. and _iou(x, predicted) >= min_iou
                    for x, score in zip(boxes, detections["scores"]))
                or any(abs(expected - z.mean()) > max(cfg.max_anchor_shift_m, .05 * z.mean())
                       for _, z in guesses)):
            return None
        return "lost", None, None
    b = np.asarray(match["box"])
    uv = np.asarray(match["raw_quad"])
    dx = (uv - match["right_quad"])[:, 0]
    depth = match["stereo_depth_m"]
    if row_index is not None and ("disputed_index" in match or _iou(boxes[row_index], b) < min_iou
                                  or not partial_row(ref, detections, b, predicted)
                                  or not weak_row(detections, b, ref.size, row_index)):
        return None
    if (not ref._trusted(b, predicted, p, rot)
            or np.min(b[2:] - b[:2]) < detections.get("min_box_px", 12.)
            or max(_iou(x, b) for x in boxes) < min_iou
            or spans_row(boxes, b[:2], b[2:]) or not np.isfinite(depth)
            or abs(depth - ref.z) > max(.30, .15 * ref.z)):
        return None
    for guess, z in guesses:
        if (np.linalg.norm(uv - guess, axis=1).max() > tolerance
                or abs(depth - z.mean()) > max(cfg.max_anchor_shift_m, .05 * z.mean())
                or np.max(np.abs(dx - ref.f*ref.camera[-1]/z)) > 1.5*cfg.max_disp_residual_px):
            return None
    return "stereo", b, match
