"""地面站与巡检组共用的左目分割接口。可随联调包独立分发。"""
import math

import numpy as np

MAX_WINDOWS = 32
MAX_POINTS = 256


def _outline(item, width, height):
    import cv2
    if ("mask" in item) == ("polygon" in item):
        raise ValueError("每个实例须提供 mask 或 polygon，二选一")
    if "mask" in item:
        mask = np.asarray(item["mask"])
        if mask.shape != (height, width) or mask.dtype not in (np.bool_, np.uint8):
            raise ValueError("mask 必须是与输入图同尺寸的 bool 或 uint8 二维数组")
        if not np.all((mask == 0) | (mask == 1) | (mask == 255)):
            raise ValueError("mask 须先二值化，背景 0，前景 1 或 255")
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) != 1:
            raise ValueError("一个 mask 对应一个连续实例，空结果请返回 []")
        points = cv2.approxPolyDP(contours[0], 0.5, True).reshape(-1, 2)
    else:
        points = np.asarray(item["polygon"], dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all() or np.any(points < 0)
            or np.any(points > [width - 1, height - 1])
            or cv2.contourArea(points.astype(np.float32)) <= 0):
        raise ValueError("轮廓须在输入图内，至少三个有效点且面积非零")
    if len(points) > MAX_POINTS:
        raise ValueError("单窗轮廓点过多，请先简化到 %d 点以内" % MAX_POINTS)
    return points.tolist()


def make_reply(meta, items):
    """meta 来自本次请求，模型只返回 items。帧内索引不会跨帧沿用。"""
    if not isinstance(items, list):
        raise ValueError("segment 必须返回列表")
    if len(items) > MAX_WINDOWS:
        raise ValueError("请返回至多 %d 个候选，或只返回目标窗" % MAX_WINDOWS)
    out = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict) or item.get("boundary") not in ("glass", "frame_outer"):
            raise ValueError("boundary 必须明确为 glass 或 frame_outer")
        score = item.get("score")
        if score is not None:
            score = float(score)
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("score 应在 0 到 1 之间，没有请省略")
        out.append(dict(idx=idx, boundary=item["boundary"], score=score,
                        polygon=_outline(item, *meta["size"])))
    return dict(meta=meta.copy(), candidates=out)
