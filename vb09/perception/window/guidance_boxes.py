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


def select_box(boxes, scores, *, aim_px=None, projected_box=None):
    """返回左图候选序号或 None。首选用准星，后续只用原窗当前预测框。

    xyxy 单位为校正左图像素。首帧取景范围针对 960×540 竖窗试验。
    已有明确的人工选择或稳定同窗编号时，直接使用已确认框即可。
    不允许丢失后自动按准星重新选窗。
    """
    if (aim_px is None) == (projected_box is None) or len(boxes) != len(scores):
        raise ValueError("invalid_selection")
    candidates = [_box(b) for b in boxes]
    confidence = np.asarray(scores, dtype=float)
    if (confidence.shape != (len(boxes),) or not np.isfinite(confidence).all()
            or np.any(confidence < 0.) or np.any(confidence > 1.)):
        raise ValueError("bad_score")
    if aim_px is not None:
        aim = np.asarray(aim_px, dtype=float)
        if aim.shape != (2,) or not np.isfinite(aim).all():
            raise ValueError("bad_aim")
        nearby = []
        for i, b in enumerate(candidates):
            w, h = b[2:] - b[:2]
            x, y = np.abs((b[:2] + b[2:]) * .5 - aim)
            if .20 < w/h < .95 and x < min(.88*w, 80.) and y < .85*h and w*h > 2000.:
                nearby.append((x/w + .42*y/h - .4*confidence[i], i))
        if not nearby:
            return None
        peak = max(confidence[i] for _, i in nearby)
        if peak <= 0.:
            return None
        return min((cost, i) for cost, i in nearby if confidence[i] >= .5*peak)[1]

    ref = _box(projected_box)
    extent = np.maximum(ref[2:] - ref[:2], 1.)
    matches = []
    for i, b in enumerate(candidates):
        ratio = (b[2:] - b[:2]) / extent
        overlap = _iou(ref, b)
        # 单靠重叠率会沿着分裂窗框逐步缩小，也可能把相邻两格合并。
        if overlap > .42 and ratio.min() > .67 and ratio.max() < 1.48 and confidence[i] > 0.:
            matches.append((overlap + .30*confidence[i], i))
    if not matches:
        return None
    matches.sort(reverse=True)
    score, best = matches[0]
    if len(matches) > 1:
        other, second = matches[1]
        if score - other < .08 and _iou(candidates[best], candidates[second]) < .5:
            return None
    return best
