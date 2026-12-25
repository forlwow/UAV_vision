"""同一格窗的帧间图像复核。投影仅用于关联，不用几何预测代替图像观测。"""
import numpy as np

from .edges import refine_corners
from .tracker import _check_quad, _patches


def predicted_box_source(selected, position, camera, R1, T_WC):
    """在当前视角核对上一格的位置。未提供稳定编号时保持原有图像重叠要求。"""
    if not position or selected.get("track_id") is None:
        return selected
    _, _, f, cx, cy, _ = camera
    T = np.asarray(T_WC, float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("no_pose")
    corners = (position.get("anchor") or position)["corners_world_m"]
    xyz = (np.asarray(corners) - T[:3, 3]) @ (T[:3, :3] @ R1.T)
    if np.any(xyz[:, 2] <= 0):
        raise ValueError("wrong_side")
    uv = xyz[:, :2] * (f / xyz[:, 2:]) + [cx, cy]
    # 只传给 _reidentify。成功后拿到的仍是本次检测器返回的实测单窗。
    return dict(selected, polygon=uv.tolist())


def _link(previous, gray, detected):
    """双向光流、局部外观与四个新检测角必须同时一致。失败时回退当前图测量。"""
    import cv2
    last, p = previous
    opts = dict(winSize=(25, 25), maxLevel=2, minEigThreshold=1.e-5, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    tracked, ok, _ = cv2.calcOpticalFlowPyrLK(last, gray, p, detected.copy(), **opts)
    if not ok.all() or not np.isfinite(tracked).all():
        return None
    shortest = np.linalg.norm(np.roll(detected, -1, axis=0) - detected, axis=1).min()
    shift = np.linalg.norm(tracked - detected, axis=1).max()
    if shift > min(6., .06 * shortest):
        return None
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, last, tracked, p.copy(), **opts)
    fb = np.linalg.norm(back - p, axis=1).max()
    if not reverse.all() or not np.isfinite(fb) or fb > 1.:
        return None
    # 暗部角点常要包含相邻的框条才有对比度。小窗限制在半条短边内，不跨到对侧。
    radius = min(10, int(shortest // 4))
    size = 2 * radius + 1
    for q in (p, tracked):
        if np.any(q < radius) or np.any(q > np.array(gray.shape[::-1]) - radius - 1):
            return None
    try:
        similarity = np.sum(_patches(gray, tracked, size) * _patches(last, p, size), axis=1).min()
    except ValueError:
        return None
    if similarity < .8:
        return None
    return tracked, dict(flow_max_fb_px=float(fb), flow_min_ncc=float(similarity),
                         flow_max_offset_px=float(shift))


class CornerHistory:
    """按选窗任务持有上次左图。只接受四个当前角，禁止在漏检时单独维持位置。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.previous = None
        self.stamp = None

    def measure(self, left, detected, stamp, *, locked):
        import cv2
        gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        # 三条直边即可直接约束两个交点。保留清晰窄框的线拟合，避免角点沿框滑动。
        q, count = refine_corners(left, detected)
        link = None
        if (count < 3 and self.previous is not None and 0 < stamp - self.stamp <= self.cfg.lost_timeout
                and gray.shape == self.previous[0].shape):
            link = _link(self.previous, gray, detected)
        if link is None:
            details = dict(refined_edges=count, temporal=False)
        else:
            tracked, stats = link
            # 起步时保留更多独立检测信息。定窗后加大实测帧间位移的权重，抑制选点抖动。
            weight = .8 if locked else .5
            q = weight * tracked + (1. - weight) * detected
            details = dict(refined_edges=0, temporal=True, **stats)
        _check_quad(q, gray.shape, self.cfg.min_edge_px)
        self.previous, self.stamp = (gray, q.copy()), stamp
        return q, details
