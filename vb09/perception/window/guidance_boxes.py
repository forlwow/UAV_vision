"""单窗引导的可选候选框筛选。只用于离线取景，身份确认由调用方负责。"""
import numpy as np


def _box(value):
    b = np.asarray(value, dtype=float)
    if b.shape != (4,) or not np.isfinite(b).all() or np.any(b[2:] <= b[:2]):
        raise ValueError("bad_box")
    return b


def _iou(a, b):
    size = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    inter = np.maximum(0., size).prod()
    return inter / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter)


def select_box(boxes, scores, *, aim_px=None, click_px=None, projected_box=None):
    """返回左图候选序号或 None。首选用准星，后续只用原窗当前预测框。

    xyxy 单位为校正左图像素。首帧取景范围针对 960×540 竖窗试验。
    click_px 是操作员在首帧点击窗格内部的位置，必须实际落在候选中。
    已有明确的人工选择或稳定同窗编号时，直接使用已确认框即可。
    不允许丢失后自动按准星重新选窗。
    """
    if (sum(v is not None for v in (aim_px, click_px, projected_box)) != 1
            or len(boxes) != len(scores)):
        raise ValueError("invalid_selection")
    candidates = [_box(b) for b in boxes]
    confidence = np.asarray(scores, dtype=float)
    if (confidence.shape != (len(boxes),) or not np.isfinite(confidence).all()
            or np.any(confidence < 0.) or np.any(confidence > 1.)):
        raise ValueError("bad_score")
    if aim_px is not None or click_px is not None:
        click = click_px is not None
        aim = np.asarray(click_px if click else aim_px, dtype=float)
        if aim.shape != (2,) or not np.isfinite(aim).all():
            raise ValueError("bad_aim")
        nearby = []
        for i, b in enumerate(candidates):
            w, h = b[2:] - b[:2]
            x, y = np.abs((b[:2] + b[2:]) * .5 - aim)
            if click and (x >= .5*w or y >= .5*h or confidence[i] <= 0.):
                continue
            if .20 < w/h < .95 and x < min(.88*w, 80.) and y < .85*h and w*h > 2000.:
                nearby.append((x/w + .42*y/h - .4*confidence[i], i))
        if not nearby:
            return None
        if click:
            # 高分框可能横跨数格。点击本身提供独立证据，保留包含它的低分单格。
            nearby.sort()
            if len(nearby) >= 2:
                cost, best = nearby[0]
                other, second = nearby[1]
                if other - cost < .04 and _iou(candidates[best], candidates[second]) < .5:
                    return None
            return nearby[0][1]
        peak = max(confidence[i] for _, i in nearby)
        if peak <= 0.:
            return None
        return min((cost, i) for cost, i in nearby if confidence[i] >= .5*peak)[1]

    return projected_match(candidates, confidence, _box(projected_box))[0]


def projected_match(candidates, confidence, ref):
    """输入已经过校验的框。身份冲突必须与单纯漏检分开，不能由光流覆盖。"""
    extent = np.maximum(ref[2:] - ref[:2], 1.)
    matches = []
    for i, b in enumerate(candidates):
        ratio = (b[2:] - b[:2]) / extent
        overlap = _iou(ref, b)
        # 单靠重叠率会沿着分裂窗框逐步缩小，也可能把相邻两格合并。
        if overlap > .42 and ratio.min() > .67 and ratio.max() < 1.48 and confidence[i] > 0.:
            matches.append((overlap + .30*confidence[i], i))
    if not matches:
        return None, "lost"
    matches.sort(reverse=True)
    score, best = matches[0]
    if len(matches) > 1:
        other, second = matches[1]
        if score - other < .08 and _iou(candidates[best], candidates[second]) < .5:
            return None, "ambiguous"
    return best, "yolo"


def _contains(q, xy):
    """校正图内按四边形判断，压在公共边上的点击不归属任一窗。"""
    q = np.asarray(q)
    edge = np.roll(q, -1, axis=0) - q
    d = xy - q
    return bool(np.all(edge[:, 0] * d[:, 1] > edge[:, 1] * d[:, 0]))


def _pane_quad(value, size):
    from .config import WindowConfig
    from .tracker import _check_quad
    q = np.asarray(value, dtype=float)
    _check_quad(q, size[::-1], WindowConfig.min_edge_px)
    if (q[0, 0] + q[3, 0] >= q[1, 0] + q[2, 0]
            or q[0, 1] + q[1, 1] >= q[2, 1] + q[3, 1]):
        raise ValueError("corner_order")
    return q


def spans_row(boxes, lo, hi, *, confirmed=False):
    """多格外圈也可能有清晰四角。寻找沿同一方向排开的互不重叠子框。"""
    # 两个半框可能来自一格玻璃内的反射。至少三个并排、基本贯穿另一轴的框
    # 才凭这种证据否决外圈。按终点从小到大挑选，重复报框不重复计数。
    if len(boxes) < 3:
        return False
    boxes = np.asarray(boxes, dtype=float)
    span = np.minimum(boxes[:, 2:], hi) - np.maximum(boxes[:, :2], lo)
    coverage = span / (hi - lo)
    for axis in (0, 1):
        other = 1 - axis
        children = ((coverage[:, other] >= .65) & (coverage[:, axis] >= .16)
                    & (coverage[:, axis] <= .50))
        if children.sum() < 3:
            continue
        # 已连续验证的单格内可能同时冒出三个半截反射框。要推翻这种历史，
        # 至少应有两段独立的分格线索，子框同时贴近两端，不能只齐一端。
        # 初选、缺角和没有稳定参考的情况下仍沿用保守的三框否决。
        if confirmed:
            aligned = children & (coverage[:, other] >= .85)
            aligned_intervals = boxes[aligned, axis::2]
            if (len(aligned_intervals) < 2
                    or aligned_intervals[:, 0].max() < aligned_intervals[:, 1].min()
                    - .05 * (hi[axis] - lo[axis])):
                continue
        intervals = boxes[children, axis::2]
        intervals = (intervals - lo[axis]) / (hi[axis] - lo[axis])
        end, number = 0., 0
        for left, right in intervals[np.argsort(intervals[:, 1])]:
            if left >= end - .05 and right <= 1.05:
                end, number = right, number + 1
                if number >= 3:
                    return True
    return False


def _aligned_neighbor(boxes, lo, hi):
    """大框内仍有单格时，要求另一格与其贴边、同排且大小接近。"""
    extent = hi - lo
    ratio = (boxes[:, 2:] - boxes[:, :2]) / extent
    alike = (ratio.min(axis=1) >= .85) & (ratio.max(axis=1) <= 1. / .85)
    gap = (np.maximum(lo, boxes[:, :2]) - np.minimum(hi, boxes[:, 2:])) / extent
    aligned = np.maximum(abs(boxes[:, :2] - lo), abs(boxes[:, 2:] - hi)) / extent
    for axis in (0, 1):
        # 两侧只允许窄窗棂或少量标框重叠，隔着明显空洞的框不是相邻格。
        if np.any(alike & (gap[:, axis] >= -.05) & (gap[:, axis] <= .125)
                  & (aligned[:, 1 - axis] <= .15)):
            return True
    return False


def pane_candidates(detections, *, trusted=None):
    """从本帧合格框重新核对实测外轮廓。框只提供语义支持，位置取四角本身。"""
    boxes = np.asarray(detections["boxes"], dtype=float)
    scores = np.asarray(detections["scores"], dtype=float)
    if not len(boxes):
        return []
    if (boxes.shape != (len(boxes), 4) or not np.isfinite(boxes).all()
            or np.any(boxes[:, 2:] <= boxes[:, :2]) or scores.shape != (len(boxes),)
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
        raise ValueError("invalid_selection")
    extent = boxes[:, 2:] - boxes[:, :2]
    areas = extent.prod(axis=1)
    size = detections.get("size", (16384, 16384))
    minimum = detections.get("min_box_px", 12.)
    eligible = (scores > 0) & (extent.min(axis=1) >= minimum)
    # 插件可以收紧门限。保留宿主原先四角绑定的 0.45 下限。
    minimum_iou = max(.45, detections.get("box_iou", .30))
    candidates = []
    for item in detections["items"]:
        if item.get("boundary") != "frame_outer":
            continue
        try:
            q = _pane_quad(item.get("polygon"), size)
        except (TypeError, ValueError):
            continue
        lo, hi = q.min(axis=0), q.max(axis=0)
        if np.min(hi - lo) < minimum:
            continue
        span = np.minimum(boxes[:, 2:], hi) - np.maximum(boxes[:, :2], lo)
        inter = np.maximum(span, 0.).prod(axis=1)
        overlap = inter / (areas + np.prod(hi - lo) - inter)
        overlap[~eligible] = 0.
        support = int(np.argmax(overlap))
        if overlap[support] < minimum_iou:
            continue
        # 反射的局部也能形成高分四角。跨多行多列的大框若包含或紧邻
        # 该候选，且共用大部分水平或垂直跨度，暂不确认。单行合并框
        # 只在一个方向变大，仍可为多格独立实测四角提供语义支持。
        ratio = extent / (hi - lo)
        normalized = span / (hi - lo)
        # 只有实测轮廓与独立的单格框重合，才允许用邻格或可靠历史解释冲突。
        # 首帧不能凭单个子框、插件编号或预测框放过多格外圈。
        direct = overlap[support] >= .80
        known = direct and trusted is not None and trusted(np.r_[lo, hi])
        if spans_row(boxes[eligible], lo, hi, confirmed=known):
            continue
        broad = eligible & (ratio.min(axis=1) >= 1.5) & (ratio.max(axis=1) >= 3.)
        if (np.any(broad & (normalized.max(axis=1) >= .80) & (normalized.min(axis=1) >= -.35))
                and not known and not (direct and _aligned_neighbor(boxes[eligible], lo, hi))):
            continue
        # 极狭长的检测，若旁边有更宽的同排窗，需先确认是否反光竖条。
        slim = int(np.argmin(hi - lo))
        if (np.max(hi - lo) > 5. * (hi - lo)[slim]
                and np.any(eligible & (ratio[:, slim] >= 1.5) & (normalized[:, slim] >= -.5)
                           & (normalized[:, 1 - slim] >= .80))):
            continue
        candidates.append(dict(box=np.r_[lo, hi].tolist(), index=support,
                               raw_quad=q.tolist(), track=item.get("track_id")))
    return candidates


def spans_grid(boxes, box):
    """仅初选。两列独立的上下分格共同否决多行外圈，不从子框中猜选另一格。"""
    if len(boxes) < 4:
        return False
    b = _box(box)
    # 宽高按待选外圈归一化。不能裁剪跨出外圈的邻窗，否则会凭空制造子格。
    cells = ((np.asarray(boxes, dtype=float).reshape(-1, 2, 2) - b[:2])
             / (b[2:] - b[:2])).reshape(-1, 4)
    w, h = (cells[:, 2:] - cells[:, :2]).T
    inside = (cells.min(axis=1) >= -.06) & (cells.max(axis=1) <= 1.06)
    cells = cells[inside & (w >= .12) & (w <= .60) & (h >= .12) & (h <= .80)]
    upper = cells[cells[:, 1] <= .12]
    lower = cells[cells[:, 3] >= .72]
    if len(upper) < 2 or len(lower) < 2:
        return False
    # 下格可能被竖条切分。必须落在同一列、至少覆盖上格半宽并贴合一侧竖边；
    # 相邻横档只允许窄窗棂或轻微重叠。
    gap = lower[:, 1] - upper[:, None, 3]
    left = lower[:, 0] - upper[:, None, 0]
    right = upper[:, None, 2] - lower[:, 2]
    same_col = ((abs(np.minimum(left, right)) <= .045)
                & (lower[:, 2] - lower[:, 0] >= .5 * (upper[:, None, 2] - upper[:, None, 0]))
                & (gap >= -.03) & (gap <= .10))
    columns = upper[same_col.any(axis=1)]
    if len(columns) < 2:
        return False
    # 同一列的重复框不能充当第二列，两列的横档还须对齐且横跨至少半个候选。
    return bool(np.any((columns[:, 0] >= columns[:, None, 2] - .025)
                       & (columns[:, 2] - columns[:, None, 0] >= .50)
                       & (abs(columns[:, 3] - columns[:, None, 3]) <= .07)
                       & (abs(columns[:, 1] - columns[:, None, 1]) <= .07)))


def tentative_allowed(index, boxes, panes, *, support=None):
    """显示和点选必须共用排除规则，防止点到未画出的局部框或跨格大框。"""
    a = np.asarray(boxes[index], dtype=float)
    support = boxes if support is None else support
    if spans_row(support, a[:2], a[2:]) or spans_grid(support, a):
        return False
    for pane in panes:
        b = np.asarray(pane["box"])
        overlap = np.maximum(0., np.minimum(b[2:], a[2:]) - np.maximum(b[:2], a[:2])).prod()
        smaller = min((b[2:] - b[:2]).prod(), (a[2:] - a[:2]).prod())
        if index == pane["index"] or overlap >= .5 * smaller or _iou(a, b) >= .25:
            return False
    return True


def pick_pane(detections, click_px):
    """点击明确的一格，或暂选唯一粗框等待实测。多个轮廓竞争时不按分数猜。"""
    xy = np.asarray(click_px, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("bad_aim")
    panes = pane_candidates(detections)
    boxes = np.asarray(detections["boxes"], dtype=float)
    if not len(boxes):
        return None
    eligible = ((np.asarray(detections["scores"]) > 0)
                & ((boxes[:, 2:] - boxes[:, :2]).min(axis=1) >= detections.get("min_box_px", 12.)))
    hits = [pane for pane in panes if _contains(pane["raw_quad"], xy)]
    if hits:
        # 已否决的多格外圈不与画面中独立的单格四角争抢点击。仅命中
        # 外圈时仍直接拒绝，不能绕回暂选框或让补边猜一格。
        singles = [p for p in hits if not spans_grid(boxes[eligible], p["box"])]
        return singles[0] if len(singles) == 1 else None
    # 在斜窗外接框的空角、相邻格共边、已识别单格之外的大合并框上均不暂选。
    hits = np.flatnonzero(eligible & np.all((boxes[:, :2] < xy) & (xy < boxes[:, 2:]), axis=1))
    if len(hits) != 1:
        return None
    index = int(hits[0])
    box = boxes[index]
    if not tentative_allowed(index, boxes, panes, support=boxes[eligible]):
        return None
    return dict(box=box.tolist(), raw_quad=None, track=None, index=index)
