"""点击或同窗投影附近的直线补角。只产生当前双目候选，不持有身份、不发移动许可。"""
from itertools import product

import numpy as np

from .association_edges import same_box_alternatives, single_support
from .config import WindowConfig
from .edges import refine_corners
from .guidance_boxes import _aligned_neighbor, _box, _iou, _pane_quad, spans_row
from .plugin import _match
from .tracker import _check_image, _check_quad


def _segments(image, xy, radius):
    """以提示点为原点，依次返回左、右、上、下四侧支持的线段。"""
    import cv2
    u, v = np.maximum(0, np.floor(xy-radius)).astype(int)
    r, b = np.ceil(xy+radius).astype(int)
    roi = image[v:b, u:r]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(cv2.GaussianBlur(roi, (3, 3), 0), cv2.COLOR_BGR2LAB)
    channels = [gray] + [np.clip(128 + (a.astype(np.int16)-128)*8, 0, 255).astype(np.uint8)
                         for a in cv2.split(lab)[1:]]
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    groups = [[], [], [], []]
    for channel in channels:
        found = detector.detect(channel)[0]
        if found is None:
            continue
        lines = found.reshape(-1, 4).astype(float)
        lines[:, ::2] += u - xy[0]
        lines[:, 1::2] += v - xy[1]
        for x, y, a, b in lines.tolist():
            horizontal = abs(a-x) >= abs(b-y)
            if not horizontal:
                x, y, a, b = y, x, b, a
            if abs(a-x) < 17 or abs(b-y) > .38*abs(a-x):
                continue
            m = (b-y)/(a-x)
            c = y - m*x
            lo, hi = sorted((x, a))
            if hi < -12 or lo > 12:
                continue
            groups[2*horizontal + int(c > 0)].append((m, c, lo, hi))
    # 合并颜色通道中的重复线，同一根窗棂的两条平行边保留。
    for side, group in enumerate(groups):
        keep = []
        for line in sorted(group, key=lambda e: e[2]-e[3]):
            m, c, lo, hi = line
            if any(abs(c-b) < 2.5 and abs(m-a) < .035 for a, b, _, _ in keep):
                continue
            keep.append(line)
        groups[side] = sorted(keep, key=lambda e: abs(e[1])+.25*(e[2]-e[3]))[:8]
    return groups


def _cross(v, h):
    u = (v[0]*h[1] + v[1]) / (1. - v[0]*h[0])
    return u, h[0]*u + h[1]


def _coverage(line, start, end):
    return max(0., min(end, line[3])-max(start, line[2])) / max(1., end-start)


def _quads(groups, xy, minimum):
    """必须由四条真实线段围合。分隔条之后的整排外圈不作为单格。"""
    for left, right, top, bottom in product(*groups):
        if abs(left[0]-right[0]) > .13 or abs(top[0]-bottom[0]) > .16:
            continue
        width, height = right[1]-left[1], bottom[1]-top[1]
        if min(width, height) < minimum or max(width, height) > 5.*min(width, height):
            continue
        if min(-left[1], right[1], -top[1], bottom[1]) < 5.:
            continue
        tl, tr = _cross(left, top), _cross(right, top)
        bl, br = _cross(left, bottom), _cross(right, bottom)
        sides = [(left, tl[1], bl[1]), (right, tr[1], br[1]),
                 (top, tl[0], tr[0]), (bottom, bl[0], br[0])]
        supports = [_coverage(*a) for a in sides]
        if min(supports) < .45 or sum(supports) < 2.75:
            continue
        # 中间有一对长而平行的窗棂边时，不跨过它取整排边界。
        inner = 0
        dividers = []
        for side, (group, (line, start, end)) in enumerate(zip(groups, sides)):
            inside = [e for e in group if abs(e[1])+3. < abs(line[1])
                      and abs(e[0]-line[0]) < .085 and _coverage(e, start, end) >= .68]
            # 玻璃内的近邻倒影也可能形成双线。仅当实测横档穿过左右竖框，
            # 且内侧线都紧贴横档、均未连接两根竖框时，才排除短反光。
            if (side >= 2 and len(inside) >= 2 and line[2] <= start-.08*width
                    and line[3] >= end+.08*width and line[3]-line[2] >= 1.35*width
                    and all(abs(line[1])-abs(e[1]) <= .11*height
                            and (e[2] > start or e[3] < end) for e in inside)
                    and any(_coverage(e, start, end) < .93 for e in inside)):
                inside = []
            if any(3. < abs(a[1]-b[1]) < .25*min(width, height)
                   and abs(a[0]-b[0]) < .035 for a in inside for b in inside):
                break
            inner += bool(inside)
            dividers.append(any(abs(e[1]) < .60*abs(line[1]) and abs(e[0]-line[0]) < .07
                                and _coverage(e, start, end) > .42 for e in group))
        else:
            if (all(dividers[:2]) or all(dividers[2:])):
                continue
            offset = abs(left[1]+right[1])/width + abs(top[1]+bottom[1])/height
            score = sum(supports)/4 + .3*min(supports) - .18*offset - .10*inner
            yield score, np.asarray([tl, tr, br, bl]) + xy


def _left_candidates(image, xy, groups, boxes, eligible, ref, cfg):
    minimum = max(cfg.min_edge_px, eligible.get("min_box_px", 12.))
    threshold = max(.45, eligible.get("box_iou", .3))
    candidates = []
    for score, quad in _quads(groups, xy, minimum):
        lo, hi = quad.min(0), quad.max(0)
        box = np.r_[lo, hi]
        if ref is not None:
            overlap = _iou(box, ref)
            # 先筛掉尺寸不可能通过宿主同格复核的内框/外框，再给候选排序。
            # 它们不应抢走一致的实测格，也不应把缺角变成一次虚假的歧义。
            ratio = (hi-lo)/(ref[2:]-ref[:2])
            if overlap < .60 or ratio.min() < .80 or ratio.max() > 1.25:
                continue
            score += .9*overlap
        span = np.maximum(0., np.minimum(boxes[:, 2:], hi)-np.maximum(boxes[:, :2], lo))
        inter = span.prod(1)
        overlap = inter / ((boxes[:, 2:]-boxes[:, :2]).prod(1) + (hi-lo).prod() - inter)
        i = int(overlap.argmax())
        if overlap[i] < threshold or spans_row(boxes, lo, hi):
            continue
        try:
            _check_quad(quad, image.shape[:2], cfg.min_edge_px)
        except ValueError:
            continue
        candidates.append((score+.45*overlap[i], i, box, quad))
    return sorted(candidates, key=lambda a: -a[0])[:24]


def _paired_edges(quad, xy, groups):
    """找同一框条的两条长边。用于区分玻璃内反射线和贯穿的物理窗棂。"""
    paired = []
    for i, (start, end) in enumerate(((0, 3), (1, 2), (0, 1), (3, 2))):
        axis = i//2
        other = 1-axis
        p, q = quad[start] - xy, quad[end] - xy
        slope = (q[axis]-p[axis]) / (q[other]-p[other])
        offset = p[axis] - slope*p[other]
        paired.append(any(3. <= abs(c-offset) <= 14. and abs(m-slope) < .035
                          and _coverage(line, p[other], q[other]) >= .65
                          for line in groups[i] for m, c in (line[:2],)))
    return np.asarray(paired)


def _initial_identity(best, boxes, support, xy, groups):
    """首帧没有身份锚。跨框、大框内的单线反光、压边点选都须等待。"""
    box = np.asarray(best["box"])
    lo, hi = box[:2], box[2:]
    size = hi-lo
    extent = support[2:]-support[:2]
    if (np.any(support[:2]-lo > .18*extent) or np.any(hi-support[2:] > .18*extent)
            or np.any(np.minimum(xy-lo, hi-xy) < .1*size)):
        return False
    # 完整围框内还有贯穿大半边的内框，不能将整排当成一格。
    span = np.maximum(0., np.minimum(boxes[:, 2:], hi)-np.maximum(boxes[:, :2], lo))
    ratio = span / size
    clicked = np.all((boxes[:, :2] < xy) & (xy < boxes[:, 2:]), axis=1)
    if np.any(clicked & (ratio.min(1) > .17) & (ratio.min(1) < .53) & (ratio.max(1) > .58)
              & np.all(span > .90*(boxes[:, 2:]-boxes[:, :2]), axis=1)):
        return False
    # 同列或同行的大框若继续越过某一侧，要求该侧出现独立双边窗棂。
    # 单条高反差倒影和玻璃内的百叶线不能作为分格证据。
    paired = _paired_edges(np.asarray(best["raw_quad"]), xy, groups)
    if paired.sum() < 2:
        return False
    outer = boxes[clicked & (ratio.min(1) >= .82)]
    if not len(outer):
        return True
    # 局部高光也可能有双边。多个不同尺度的二维父框同时包含它时，
    # 还需要同排等尺寸邻格佐证，否则等待更清楚的一帧。
    scale = (outer[:, 2:]-outer[:, :2])/size
    broad = scale[scale.min(1) >= 1.6]
    if (len(broad) >= 2 and np.max(broad.max(0)/broad.min(0)) >= 1.5
            and not _aligned_neighbor(boxes, lo, hi)):
        return False
    margins = np.column_stack(((lo-outer[:, :2])/size, (outer[:, 2:]-hi)/size))
    expands = margins[:, [0, 2, 1, 3]].max(0) > .40
    return bool(np.all(paired[expands]))


def _hint_candidate(left, eligible, ref, indices, cfg):
    """插件提示只给左图拟合初值。四边必须实测，不能把提示框的顶点交给双目。"""
    size = left.shape[1::-1]
    try:
        guess = _pane_quad(eligible["hint_quad"], size)
        q, count = refine_corners(left, guess)
        if count != 4:
            return None
        _check_quad(q, left.shape[:2], cfg.min_edge_px)
    except (ValueError, TypeError, OverflowError, np.linalg.LinAlgError):
        return None
    b = np.r_[q.min(0), q.max(0)]
    if (_iou(ref, b) < .80 or np.min(b[2:]-b[:2]) < eligible.get("min_box_px", 12.)
            or np.max(np.linalg.norm(q-guess, axis=1)) > cfg.max_reprojection_px):
        return None
    index = single_support(eligible, ref, b, size)
    if index is None or index not in indices:
        return None
    return 0., int(np.flatnonzero(indices == index)[0]), b, q


def stereo_pane(left, right, camera, eligible, *, click_px=None, projected_box=None, cfg=None,
                boundary_check=None):
    """点击和投影提示二选一。返回独立实测候选或 None，不能用作跨帧确认。

    与 pick_pane 同样返回左目 box、raw_quad、index、track，另有右目实测
    right_quad、corner_source 和诊断用 stereo_depth_m。深度及平面仍由宿主重算。
    传入原边检查时，明确的竞争或换边以 boundary_veto 区别于无测量。
    """
    if (click_px is None) == (projected_box is None):
        raise ValueError("invalid_selection")
    w, h, f, _, _, baseline = camera
    _check_image(left)
    _check_image(right)
    if left.shape != (h, w, 3) or right.shape != left.shape or not (f > 0 and baseline > 0):
        raise ValueError("bad_camera")
    ref = _box(projected_box) if projected_box is not None else None
    xy = (ref[:2]+ref[2:])*.5 if ref is not None else np.asarray(click_px, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("bad_aim")
    if np.any(xy < 7) or np.any(xy > [w-8, h-8]):
        return None
    boxes = np.asarray(eligible["boxes"], dtype=float)
    if not len(boxes):
        return None
    scores = np.asarray(eligible["scores"], dtype=float)
    if (boxes.shape != (len(boxes), 4) or scores.shape != (len(boxes),)
            or not np.isfinite(boxes).all() or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1)) or np.any(boxes[:, 2:] <= boxes[:, :2])):
        raise ValueError("invalid_selection")
    valid = (scores > 0) & ((boxes[:, 2:]-boxes[:, :2]).min(1) >= eligible.get("min_box_px", 12.))
    indices = np.flatnonzero(valid)
    if not len(indices):
        return None
    boxes = boxes[indices]
    if ref is None and not np.any(np.all((boxes[:, :2] < xy) & (xy < boxes[:, 2:]), axis=1)):
        return None
    radius = (.8*(ref[2:]-ref[:2]) + 24. if ref is not None else min(240., .42*h))
    groups = _segments(left, xy, radius)
    cfg = cfg or WindowConfig()
    candidates = _left_candidates(left, xy, groups, boxes, eligible, ref, cfg)
    hint = False
    if not candidates:
        if ref is None or boundary_check is None or eligible.get("hint_quad") is None:
            return None
        candidate = _hint_candidate(left, eligible, ref, indices, cfg)
        if candidate is None:
            return None
        candidates, hint = [candidate], True
    # 左右图独立提线。双向角点 LK 只用于确定右图搜索中心和检查交点对应。
    max_y = min(2., cfg.max_y_px)
    points = np.float32([c[3] for c in candidates]).reshape(-1, 2)
    ds = np.asarray(_match(left, right, points, cfg), float).reshape(-1, 4)
    if not np.isfinite(ds).any():
        return None
    aim = xy - [np.nanmedian(ds), 0.]
    if aim[0] < 7:
        return None
    others = list(_quads(_segments(right, aim, radius), aim, cfg.min_edge_px))
    if others:
        right_scores, quads = map(np.asarray, zip(*others))
    else:
        right_scores, quads = np.empty(0), np.empty((0, 4, 2))
    results = []
    for (score, i, box, quad), lk in zip(candidates, ds):
        if np.isfinite(lk).sum() < 3:
            continue
        diff = quad - quads
        disp = diff[:, :, 0]
        dy = np.max(np.abs(diff[:, :, 1]), axis=1)
        offsets = np.abs(disp - lk)
        # 首选不忽略有结果的异议角；跟踪可剔除唯一一个离群角，
        # 其余三角仍须来自右目真实线段且通过 LK 往返。
        dx = (np.nanmax(offsets, axis=1) if ref is None or hint else
              np.partition(offsets, 2, axis=1)[:, 2])
        good = ((dy <= max_y) & (dx <= (min(1.6, cfg.max_disp_residual_px) if hint else 1.6))
                & (disp.min(1) >= cfg.min_disp_px)
                & (np.ptp(disp, axis=1) <= np.maximum(2., .25*np.nanmedian(lk))))
        if not good.any():
            continue
        quality = np.where(good, right_scores-.14*dx-.07*dy, -np.inf)
        j = int(quality.argmax())
        try:
            _check_quad(quads[j], right.shape[:2], cfg.min_edge_px)
        except ValueError:
            continue
        results.append((score+quality[j], box, dict(
            box=box.tolist(), raw_quad=quad.tolist(), right_quad=quads[j].tolist(),
            index=int(indices[i]), track=None, corner_source="stereo_lines",
            stereo_depth_m=float(f*baseline / np.nanmedian(lk)))))
    # 黑色窗棂上 LSD 有时只找出一段。已有同窗投影时，用双向 LK 中值
    # 引导右图逐边回归，必须四条都测得，绝不将初始平移量填作缺边。
    if not results and ref is not None and not hint:
        for (score, i, box, quad), lk in zip(candidates[:8], ds):
            if np.isfinite(lk).sum() < 3:
                continue
            peer, count = refine_corners(right, quad - [np.nanmedian(lk), 0.])
            if count != 4:
                continue
            dx, dy = (quad - peer).T
            if ((np.abs(dx - lk) <= 1.6).sum() >= 3 and np.max(np.abs(dy)) <= max_y
                    and np.min(dx) >= cfg.min_disp_px and np.ptp(dx) <= max(2., .25*np.nanmedian(lk))):
                results.append((score, box, dict(
                    box=box.tolist(), raw_quad=quad.tolist(), right_quad=peer.tolist(),
                    index=int(indices[i]), track=None, corner_source="stereo_lines",
                    stereo_depth_m=float(f*baseline / np.nanmedian(lk)))))
                break
    if not results:
        return None
    results.sort(key=lambda a: -a[0])
    score, box, best = results[0]
    if any(score-other < .10 and _iou(box, b) < .7 for other, b, _ in results[1:]):
        return dict(boundary_veto=True) if ref is not None and boundary_check is not None else None
    if ref is not None and boundary_check is not None:
        if hint:
            best["hint_remeasured"] = True
        alternatives = same_box_alternatives(results, eligible, ref, (w, h))
        return boundary_check(left, right, best, alternatives) or dict(boundary_veto=True)
    support = np.asarray(eligible["boxes"][best["index"]])
    if ref is None and not _initial_identity(best, boxes, support, xy, groups):
        return None
    if ref is None:
        from .pane_hypotheses import nearby_rims
        # 候选也须通过初选身份检查。只输出待复测的左图种子，不授予它身份或深度。
        eligible_rims = [results[0]] + [
            row for row in results[1:] if _initial_identity(row[2], boxes, support, xy, groups)]
        alternatives = nearby_rims(left, right, eligible_rims, boxes, xy, f)
        if alternatives:
            best["boundary_candidates"] = [q.tolist() for q in alternatives]
    return best
