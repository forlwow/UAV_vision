"""区分同窗附近的局部轮廓、低分残框与身份冲突。"""
import numpy as np

from .guidance_boxes import _iou, _pane_quad, projected_match, spans_grid, spans_row


def _strong_subpane(detections, ref):
    """窄格与整格的 IoU 天然很小，须在筛选竞争大框前检查贯穿的强子框。"""
    lo, hi = ref[:2], ref[2:]
    for raw, score in zip(detections["boxes"], detections["scores"]):
        if score < .25:
            continue
        b = np.asarray(raw, float)
        covered = (np.minimum(b[2:], hi) - np.maximum(b[:2], lo)) / (hi-lo)
        if .16 <= min(covered) <= .65 and max(covered) >= .80:
            return True
    return False


def projected_row(detections, ref):
    """仅定位原关联因候选内部存在多个分格而否决的框。"""
    boxes = np.asarray(detections["boxes"], float)
    i, _ = projected_match(boxes, detections["scores"], ref)
    if i is not None and spans_row(boxes, boxes[i, :2], boxes[i, 2:]):
        return i
    return None


def supported_divider(detections, size, index):
    """候选内分格已有高分框或当帧轮廓支撑。常规跟边也不能覆盖这种冲突。"""
    boxes = np.asarray(detections["boxes"], float)
    lo, hi = boxes[index].reshape(2, 2)
    cover = (np.minimum(boxes[:, 2:], hi) - np.maximum(boxes[:, :2], lo)) / (hi-lo)
    children = (cover.min(1) >= .16) & (cover.min(1) <= .50) & (cover.max(1) >= .65)
    if np.any(np.asarray(detections["scores"])[children] >= .10):
        return True
    for item in detections["items"]:
        if item.get("boundary") != "frame_outer":
            continue
        try:
            q = _pane_quad(item.get("polygon"), size)
        except (TypeError, ValueError):
            continue
        if any(_iou(b, np.r_[q.min(0), q.max(0)]) >= .45 for b in boxes[children]):
            return True
    return False


def _mullion(image, q, side, extent, threshold=18.):
    """被截断处有贯穿的双边窗棂时，不把分格当成单边反光。"""
    import cv2
    start, end = ((0, 3), (0, 1), (1, 2), (3, 2))[side]
    axis = side % 2
    radius = int(np.clip(.08 * extent[axis], 4, 16))
    samples = np.linspace(q[start], q[end], 32)[4:-4]
    xy = np.tile(samples, (2*radius+1, 1, 1))
    xy[:, :, axis] += np.arange(-radius, radius+1)[:, None]
    strip = cv2.remap(image, xy.astype(np.float32), None, cv2.INTER_LINEAR)
    values = (cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY) if strip.ndim == 3 else strip).astype(float)
    gradient = values[2:] - values[:-2]
    return (np.max(np.mean(gradient >= threshold, axis=1)) >= .65
            and np.max(np.mean(gradient <= -threshold, axis=1)) >= .65)


def _continuous_edge(inner, paired_only=False):
    """只投票给同一斜率、同一截距的边，允许透视校正后仍有约 ±4.6° 的误差。"""
    d = inner[2:] - inner[:-2]
    n = d.shape[1]
    y, x = np.nonzero(abs(d) >= 9.)
    if len(y) < .55*n:
        return False
    values = d[y, x]
    strong, up, down = abs(values) >= 16., values > 0., values < 0.
    span = int(np.ceil(.08*(n-1)))
    x = x/(n-1) - .5
    threshold = (.85 if paired_only else .55)*n
    for rise in range(-span, span+1):
        # 按整段高差每像素一步。每列只给同一截距投一票，不能跨列拼接杂乱纹理。
        intercept = y + span - np.rint(rise*x).astype(np.intp)
        strength = np.bincount(intercept, weights=strong)
        if (not paired_only and strength.max() >= .60*n
                or np.bincount(intercept, weights=up).max() >= threshold
                and np.bincount(intercept, weights=down).max() >= threshold):
            return True
        if paired_only:
            # 同极性的两条横边中有一条可能被虚化。弱梯度须贯穿窗宽，
            # 若另一条只有部分可见，则要求它有足够强的对比度。两像素
            # 差分和透视插值会扩宽单条边，因此两次支持须相隔至少两倍差分跨度。
            full = np.bincount(intercept) >= threshold
            lines = np.flatnonzero(full | (strength >= .65*n))
            if np.any(full) and np.max(np.abs(lines[[0, -1], None] - np.flatnonzero(full))) >= 4:
                return True
            # 两端都被遮挡时，单块远景矩形也有两条强反向边。另有一条
            # 同向的独立边才足以否决，避免仅凭远景矩形就推断存在横档。
            for polarity in (up, down):
                aligned = np.flatnonzero(np.bincount(intercept, weights=polarity) >= .65*n)
                if len(aligned) >= 2 and aligned[-1]-aligned[0] >= 4 and np.any(strength[aligned] >= .65*n):
                    return True
    return False


def _blurred_bar(inner):
    """低反差横档散焦后，核对同一批列上两侧的反向过渡及中间平台。"""
    stride = 6
    delta = inner[stride:] - inner[:-stride]
    up, down = (delta >= 9.).mean(1), (delta <= -9.).mean(1)
    if max(up.max(), down.max()) < .85 or min(up.max(), down.max()) < .65:
        return False
    # 每个连续过渡只取一条支持最强的线。单条模糊边不能重复投票。
    def peaks(support):
        rows = np.flatnonzero(support >= .65)
        result = []
        for part in np.split(rows, np.flatnonzero(np.diff(rows) > 1)+1):
            # 并列时取实际峰值行的中位。总取首行会把窄档的三行检查带推到过渡边。
            strongest = part[support[part] == support[part].max()]
            result.append(strongest[len(strongest)//2])
        return result

    falling = peaks(down)
    for rise in peaks(up):
        for fall in falling:
            a, b = sorted((rise, fall))
            # 在两条过渡外各取一个完整跨度的对照点，排除上框和窗台边缘。
            start, end = a-stride, b+2*stride
            if start < 0 or end >= len(inner) or b-a < stride or max(up[rise], down[fall]) < .85:
                continue
            # 只有同一处亮带或暗带才否决。两条外沿之间的大面积渐变、
            # 不同列各自的一段反光不能拼成实体横档。
            sign = 1. if rise < fall else -1.
            valid = (delta[rise] >= 9.) & (delta[fall] <= -9.)
            mid = (a+b+stride)//2
            middle = inner[mid]
            tolerance = .5 * np.minimum(delta[rise], -delta[fall])
            valid &= (abs(middle-inner[a+stride]) <= tolerance) & (abs(middle-inner[b]) <= tolerance)
            level = sign * middle
            if b-a < 2*stride:
                # 窄档的两段差分可能共用中间一行。要求同列连续三行形成平台，
                # 最弱一行也要同时区别于两侧，避免单行反光被当作实体横档。
                band = sign * inner[mid-1:mid+2]
                valid &= np.ptp(band, axis=0) <= tolerance
                level = band.min(axis=0)
            valid &= level - np.maximum(sign*inner[start], sign*inner[end]) >= 9.
            if valid.mean() >= .65:
                return True
    return False


def _rectified(image, quad, w, h):
    import cv2
    flat = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    warp = cv2.getPerspectiveTransform(np.float32(quad), flat)
    plane = cv2.warpPerspective(image, warp, (w, h))
    return cv2.cvtColor(plane, cv2.COLOR_BGR2GRAY) if plane.ndim == 3 else plane


def _divider(image, quad, *, horizontal_bar=False):
    """按实测四边校正透视。任一方向有连续强边或一对较弱反向边，均保留分格否决。"""
    w, h = np.ceil(np.ptp(quad, axis=0)).astype(int)
    if min(w, h) < 32:
        return True
    plane = _rectified(image, quad, w, h)
    if horizontal_bar:
        # 某一条横边本身可能来自室内。检查整格内部是否还有贯穿窗宽的
        # 第二条横边，不能让宽横档的另一侧落在局部搜索带之外。
        inner = plane[h//20: h-h//20, w//20: w-w//20].astype(float)
        return _continuous_edge(inner, paired_only=True) or _blurred_bar(inner)
    inner = plane[h//10: h-h//10, w//10: w-w//10].astype(float)
    return _continuous_edge(inner) or _continuous_edge(inner.T)


def _clear_interior(gray, right, match):
    """只在两目独立实测四边后检查内部分格。单眼竖纹须证明确在窗平面后方。"""
    q, peer = np.asarray(match["raw_quad"]), np.asarray(match["right_quad"])
    w, h = np.ceil(np.ptp(q, axis=0)).astype(int)
    if min(w, h) < 32:
        return False
    planes = [_rectified(im, uv, w, h)[h//10:h-h//10].astype(float)
              for im, uv in ((gray, q), (right, peer))]
    margin = w//10
    inside = [im[:, margin:-margin] for im in planes]
    if any(_continuous_edge(im) or _blurred_bar(im) or _blurred_bar(im.T) for im in inside):
        return False
    vertical = [_continuous_edge(im.T) for im in inside]
    if not any(vertical):
        return True
    # 双眼均有贯通边或一眼内有多条独立竖边，不能只挑其中最像背景的一条消歧。
    if all(vertical):
        return False
    left, other = planes if vertical[0] else [im[:, ::-1] for im in reversed(planes)]
    grad = left[:, 2:] - left[:, :-2]
    support = np.maximum((grad >= 16.).mean(0), (grad <= -16.).mean(0))
    x = margin + int(support[margin-1:w-margin-1].argmax())
    if (support[x-1] < .70 or _continuous_edge(left[:, margin:x-4].T)
            or _continuous_edge(left[:, x+5:-margin].T)):
        return False
    # 在拉回同一窗平面的图中，窗棂应在零偏移处吻合。逐行去均值，要求上中下
    # 三段都在更小的视差处吻合，且该峰明显优于同平面和其他重复纹理。
    disp = float(np.median((q-peer)[:, 0]))
    if not 3. <= disp <= 24.:
        return False
    cols = x + np.arange(-5, 6)
    shifts = np.arange(max(1-cols.min(), -4), min(int(np.ceil(disp))+3, w-1-cols.max()))
    if len(shifts) < 5 or shifts[0] >= 0 or shifts[-1] <= 0:
        return False
    patch = left[:, cols]
    samples = other[:, cols[None, :] + shifts[:, None]]
    patch -= patch.mean(1, keepdims=True)
    samples -= samples.mean(2, keepdims=True)
    corr = np.mean(samples*patch[:, None, :], axis=2) / np.maximum(
        1.e-8, samples.std(2)*patch.std(1, keepdims=True))
    score = corr.mean(0)
    best = int(score.argmax())
    return (max(2., .25*disp) <= shifts[best] <= disp+1. and best < len(shifts)-1
            and min(part.mean() for part in np.array_split(corr[:, best], 3)) >= .90
            and score[best] - score[shifts == 0][0] >= .15
            and score[best] - score[abs(shifts-shifts[best]) >= 2].max() >= .05)


def unpartitioned_row(detections, ref, gray, right, match, *, continuous=False):
    """整窗框唯一、仅有弱碎框且左右实测窗内均无分隔证据。只供精锁后独立复测。"""
    boxes = np.asarray(detections["boxes"], float)
    scores = np.asarray(detections["scores"])
    measured = np.asarray(match["box"])
    index, _ = projected_match(boxes, scores, ref)
    if (index is None or projected_match(boxes, scores, measured)[0] != index
            or min(_iou(boxes[index], b) for b in (ref, measured)) < max(.80, detections.get("box_iou", .30))):
        return False
    for b in (ref, measured):
        lo, hi = b[:2], b[2:]
        if spans_grid(boxes, b) or _strong_subpane(detections, b):
            return False
        coverage = (np.minimum(boxes[:, 2:], hi) - np.maximum(boxes[:, :2], lo)) / (hi-lo)
        strips = (coverage.min(1) >= .16) & (coverage.min(1) <= .65) & (coverage.max(1) >= .65)
        if np.count_nonzero(scores[strips] >= .10) > (0 if continuous else 1) or np.any(scores[strips] >= .25):
            return False
        if any(i != index and _iou(box, b) >= .35 and np.all((box[2:]-box[:2]) >= .67*(hi-lo))
               for i, box in enumerate(boxes)):
            return False
    outlines = list(_near_outlines(detections, measured, gray.shape[::-1]))
    if len(outlines) > 1 or any(_iou(box, measured) < .85 for _, box in outlines):
        return False
    if continuous:
        return not spans_grid(boxes, boxes[index]) and _clear_interior(gray, right, match)
    return not (_divider(gray, match["raw_quad"]) or _divider(right, match["right_quad"]))


def _near_outlines(detections, ref, size):
    for item in detections["items"]:
        if item.get("boundary") != "frame_outer":
            continue
        try:
            q = _pane_quad(item.get("polygon"), size)
        except (TypeError, ValueError):
            continue
        b = np.r_[q.min(0), q.max(0)]
        if _iou(b, ref) >= .35 or np.all((ref[:2] < q.mean(0)) & (q.mean(0) < ref[2:])):
            yield q, b


def inner_outline(detections, ref, size):
    """即使只剩合框、局部四角不够资格点选，仍不能把分格证据当成单纯漏检。"""
    for _, b in _near_outlines(detections, ref, size):
        ratio = (b[2:] - b[:2]) / (ref[2:] - ref[:2])
        if .16 <= ratio.min() < .80 and .65 <= ratio.max() <= 1.25:
            return True
    return False


def _background_cut(gray, right, q, side, transform):
    """水平截断处有纹理时，验证其视差是否显著小于两目实测外框所确定的平面。"""
    import cv2
    if side not in (1, 3) or np.min(np.ptp(q, axis=0)) < 48.:
        return False
    a, b = (0, 1) if side == 1 else (3, 2)
    # 只看截断线中段，不让两端真实外框的纹理参与。按行去均值，避免把
    # 没有水平纹理、无法判断视差的单根水平边当成强匹配。
    xy = np.linspace(q[a], q[b], 65, dtype=np.float32)[13:-13]
    grid = np.tile(xy, (21, 1, 1))
    grid[:, :, 1] += np.arange(-10, 11)[:, None]
    peer = cv2.perspectiveTransform(grid, transform)
    dx = np.median(grid[:, :, 0] - peer[:, :, 0])
    if not 3. <= dx <= 20.:
        return False
    shifts = np.arange(-4., 4.1, .5)
    search = peer + shifts[:, None, None, None] * np.array([1., 0.])
    if (np.any(grid < 0.) or np.any(grid >= np.array(gray.shape[::-1])-1)
            or np.any(search < 0.) or np.any(search >= np.array(gray.shape[::-1])-1)):
        return False
    left = cv2.remap(gray, grid, None, cv2.INTER_LINEAR).astype(float)
    left -= left.mean(axis=1, keepdims=True)
    if left.std() < 6.:
        return False
    other = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    samples = cv2.remap(other, np.float32(search.reshape(-1, len(xy), 2)), None, cv2.INTER_LINEAR)
    samples = samples.reshape(len(shifts), *left.shape).astype(float)
    samples -= samples.mean(axis=2, keepdims=True)
    corr = np.mean(samples*left, axis=(1, 2)) / np.maximum(1.e-8, samples.std(axis=(1, 2))*left.std())
    best = int(corr.argmax())
    # 被截掉的那一侧必须独立支持同一视差。另一侧单独出现的室内纹理
    # 不能替横档投票。跳过中间三行，避免把截断边的插值算成纹理。
    missing = slice(None, 9) if side == 1 else slice(12, None)
    patch = left[missing]
    peers = samples[:, missing]
    if patch.std() < 6.:
        return False
    support = np.mean(peers*patch, axis=(1, 2)) / np.maximum(1.e-8, peers.std(axis=(1, 2))*patch.std())
    # 右移代表更小的视差。边界峰、邻近平面及相近的重复纹理峰一律不消歧。
    return (max(1., .15*dx) <= shifts[best] < min(dx-1., shifts[-1])
            and support[best] >= .90 and support[best] - support[shifts == 0.][0] >= .02
            and corr[best] >= .90 and corr[best] - corr[shifts == 0.][0] >= .02
            and corr[best] - corr[abs(shifts-shifts[best]) >= 1.5].max() >= .03)


def partial_outline(detections, ref, gray, right, match, *, inner_margin=None):
    """仅允许一个三边贴齐、单边截短的实测轮廓。返回独立框序号与截断处的背景反证。"""
    import cv2
    boxes, scores = np.asarray(detections["boxes"], float), detections["scores"]
    size = gray.shape[::-1]
    index, _ = projected_match(boxes, scores, ref)
    lo, hi = ref[:2], ref[2:]
    if (index is None or spans_row(boxes, lo, hi) or spans_grid(boxes, ref)
            or _strong_subpane(detections, ref) or supported_divider(detections, size, index)):
        return None
    extent = hi - lo
    unit = np.float32([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    rectify = cv2.getPerspectiveTransform(np.float32(match["raw_quad"]), unit)
    candidate = None
    for q, b in _near_outlines(detections, ref, size):
        # 外接框重合不代表三条边重合。先把本拍实测原窗映射到单位方形，
        # 再检查每一条边的两个端点，排除来自斜切反光或隔壁窗格的角。
        x, y = cv2.perspectiveTransform(q[None], rectify)[0].T
        inward = np.array((x[[0, 3]], y[[0, 1]], 1.-x[[1, 2]], 1.-y[[3, 2]]))
        side = int(inward.mean(1).argmax())
        skew = np.ptp(inward[side])
        crossed = skew > .10 or np.max(abs(np.delete(inward, side, axis=0))) > .12
        if crossed:
            # 仅当本次缺一条横边，且额外内缩恰好落在点选时另一条双目实测竖沿时，
            # 才按已知的双层框检查。另一端竖边及对面的横档必须吻合得更紧。
            if (inner_margin is None or side not in (1, 3) or skew > .15
                    or np.max(abs(inward[inner_margin[0]] - inner_margin[1])) > .06
                    or np.max(abs(np.delete(inward, [inner_margin[0], side], axis=0))) > .08):
                return None
        if (candidate is not None or not .20 < inward[side].min() <= inward[side].max() <= .45
                or not .55 <= (b[2:]-b[:2])[side % 2] / extent[side % 2] < .80
                or _mullion(gray, q, side, extent)):
            return None
        candidate = b, side, q
    if candidate is None:
        return None
    b, side, q = candidate
    # 两目外框各自实测。映射只用于在右眼查找反证，不充当任何角点的测量。
    transform = cv2.getPerspectiveTransform(np.float32(match["raw_quad"]), np.float32(match["right_quad"]))
    peer = cv2.perspectiveTransform(q[None], transform)[0]
    if _mullion(right, peer, side, extent):
        return None
    # 框必须在被截断方向继续覆盖原窗，不能仅靠同一局部重复支持自己。
    extra = (b[side]-boxes[index, side]) * (1 if side < 2 else -1)
    if (extra < .08 * extent[side % 2] or _iou(boxes[index], ref) < .60
            or _iou(boxes[index], b) < max(.45, detections.get("box_iou", .30))):
        return None
    for j, box in enumerate(boxes):
        if j == index or _iou(box, ref) < .35:
            continue
        ratio = (box[2:] - box[:2]) / extent
        if scores[j] >= .10 or (.67 <= ratio.min() and ratio.max() <= 1.48):
            return None
    full = (min(_iou(boxes[index], np.asarray(match["box"])), _iou(boxes[index], ref)) >= .80
            and not _mullion(gray, q, side, extent, 9.)
            and not _mullion(right, peer, side, extent, 9.)
            and not _divider(gray, match["raw_quad"], horizontal_bar=True)
            and not _divider(right, match["right_quad"], horizontal_bar=True))
    if crossed and not full:
        return None
    background = full and _background_cut(gray, right, q, side, transform)
    return index, background


def weak_row(detections, ref, size, index):
    """仅截断框内有低分分格、完整原窗没有分格或竞争轮廓，才可独立复测。"""
    boxes, scores = np.asarray(detections["boxes"], float), np.asarray(detections["scores"])
    if (scores[index] >= .10 or sum(_iou(x, ref) > .42 for x in boxes) != 1
            or _strong_subpane(detections, ref) or spans_row(boxes, ref[:2], ref[2:]) or spans_grid(boxes, ref)):
        return False
    lo, hi = boxes[index].reshape(2, 2)
    # 只允许一边向内缺失，另外三边须紧贴原投影。错位整框、跨格大框均否决。
    delta = np.r_[lo - ref[:2], ref[2:] - hi] / np.tile(ref[2:] - ref[:2], 2)
    if delta.max() < .20 or np.max(abs(np.delete(delta, delta.argmax()))) > .10:
        return False
    if supported_divider(detections, size, index):
        return False
    return next(_near_outlines(detections, ref, size), None) is None


def weak_fragments(detections, ref, size):
    """只识别一对互相垂直的截断框和外延框。调用前须有投影关联歧义。"""
    boxes = np.asarray(detections["boxes"], float)
    lo, hi = ref[:2], ref[2:]
    if _strong_subpane(detections, ref) or spans_row(boxes, lo, hi) or spans_grid(boxes, ref):
        return False
    # 只有一轴明显截短，另一框在正交方向越过原边，才有解释为局部和
    # 合框的依据。相似大小的偏移框、同轴两格即使低分也不能降级。
    extent = hi - lo
    fragments = []
    for b, score in zip(boxes, detections["scores"]):
        if score <= 0. or _iou(b, ref) <= .42:
            continue
        delta = (b.reshape(2, 2) - ref.reshape(2, 2)) / extent
        edge = np.abs(delta).max(axis=0)
        axis = int(edge.argmax())
        change = delta[1, axis] - delta[0, axis]
        if (score >= .25 or edge[axis] < .20 or edge[1-axis] > .12
                or -.20 < change < .12):
            return False
        fragments.append((axis, change))
    if (len(fragments) != 2 or fragments[0][0] == fragments[1][0]
            or fragments[0][1] * fragments[1][1] >= 0.):
        return False
    # 原插件内已测到的分格不可由残框解释。未达到可点选面积的窄格也检查，
    # 但仅在格子内部占很小一块、没有贯穿任一轴的反光块不作为竞争外沿。
    for item in detections["items"]:
        if item.get("boundary") != "frame_outer":
            continue
        try:
            q = _pane_quad(item.get("polygon"), size)
        except (TypeError, ValueError):
            continue
        box = np.r_[q.min(0), q.max(0)]
        span = (np.minimum(hi, box[2:]) - np.maximum(lo, box[:2])) / extent
        if _iou(ref, box) >= .35 or (span.min() >= .16 and span.max() >= .65):
            return False
    return True
