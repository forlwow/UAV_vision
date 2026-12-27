"""区分同窗附近的低分残框与身份冲突。仅服务于末段有精锁的复测和到位后检索。"""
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
    for item in detections["items"]:
        if item.get("boundary") != "frame_outer":
            continue
        try:
            q = _pane_quad(item.get("polygon"), size)
        except (TypeError, ValueError):
            continue
        if (_iou(ref, np.r_[q.min(0), q.max(0)]) >= .35
                or np.all((ref[:2] < q.mean(0)) & (q.mean(0) < ref[2:]))):
            return False
    return True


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
