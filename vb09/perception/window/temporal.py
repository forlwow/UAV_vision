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


def _same_outline(detected, measured, *, tracked=None):
    """要求四边实测交点仍对应同格外框。只允许一个向外突出的疑似窗台角另行复核。"""
    error = np.linalg.norm(measured - detected, axis=1)
    shortest = np.linalg.norm(np.roll(detected, -1, axis=0) - detected, axis=1).min()
    if error.max() <= min(6., .06 * shortest):
        return True
    # 其余三角必须贴近检测。无帧间外观证据时只在当前图小邻域内复查。
    if (np.count_nonzero(error > min(4., .04 * shortest)) != 1
            or error.max() > min(shortest / 6., 12. if tracked is None else 48.)):
        return False
    if tracked is not None and np.linalg.norm(measured - tracked, axis=1).max() > 2.:
        return False
    i = error.argmax()
    inward = measured.mean(axis=0) - measured[i]
    return inward @ (measured[i] - detected[i]) >= .35 * np.linalg.norm(inward) * error[i]


def _remeasure_frame(left, gray, detected, previous, min_edge):
    """仅给带稳定编号的外框。搜索初值不参与输出，四条边均须在本帧独立拟合成功。"""
    import cv2

    def fit(seed):
        # 近邻角点或错误光流可能把两角吸到同一点。退化初值不能送入梯度采样。
        try:
            _check_quad(seed, gray.shape, min_edge)
        except ValueError:
            return None
        q, count = refine_corners(left, seed)
        return q if count == 4 else None

    if previous is not None:
        # 检测角之一可能落到凸出的窗台。用中位位移初始化光流，仍逐角双向和外观复核。
        last = previous[1]
        guide = last + np.median(detected - last, axis=0)
        linked = _link(previous, gray, guide)
        if linked is not None:
            tracked, stats = linked
            q = fit(tracked)
            if q is not None and _same_outline(detected, q, tracked=tracked):
                return q, dict(temporal=True, corner_source="flow_edges", **stats)

    # 初次定位、重建或某一角靠近图边时，整块光流可能不可用。只在一角的邻域
    # 寻找二维角点，以它为引导重测四边。若能拟合出互相冲突的外框则不采纳。
    fits = []
    for i, (x, y) in enumerate(np.rint(detected).astype(int)):
        x0, y0 = max(0, x - 14), max(0, y - 14)
        points = cv2.goodFeaturesToTrack(gray[y0:y + 15, x0:x + 15], maxCorners=3,
                                         qualityLevel=.15, minDistance=5)
        if points is None:
            continue
        for point in points[:, 0]:
            delta = point + [x0, y0] - detected[i]
            for weight in (1., .75):
                if np.linalg.norm(delta) * weight > 12.:
                    continue
                seed = detected.copy()
                seed[i] += weight * delta
                q = fit(seed)
                if (q is not None and np.linalg.norm(q - detected, axis=1).argmax() == i
                        and np.linalg.norm(q[i] - (point + [x0, y0])) <= 5.
                        and _same_outline(detected, q)):
                    fits.append(q)
    if not fits or np.linalg.norm(np.ptp(fits, axis=0), axis=1).max() > 1.:
        return None
    return np.median(fits, axis=0), dict(temporal=False, corner_source="feature_edges")


class CornerHistory:
    """按选窗任务持有上次左图。只接受四个当前角，禁止在漏检时单独维持位置。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.previous = None
        self.stamp = None

    def measure(self, left, detected, stamp, *, locked, identified=False):
        import cv2
        gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        if identified:
            _check_quad(detected, gray.shape, self.cfg.min_edge_px)
        # 三条直边即可直接约束两个交点。保留清晰窄框的线拟合，避免角点沿框滑动。
        q, count = refine_corners(left, detected)
        previous = None
        if (self.previous is not None and 0 < stamp - self.stamp <= self.cfg.lost_timeout
                and gray.shape == self.previous[0].shape):
            previous = self.previous
        details = dict(refined_edges=count, temporal=False)
        if identified and count < 4:
            measured = _remeasure_frame(left, gray, detected, previous, self.cfg.min_edge_px)
            if measured is not None:
                q, details = measured
                count = 4
                details.update(refined_edges=4, corner_max_correction_px=float(
                    np.linalg.norm(q - detected, axis=1).max()))
        link = _link(previous, gray, detected) if count < 3 and previous is not None else None
        if link is not None:
            tracked, stats = link
            # 起步时保留更多独立检测信息。定窗后加大实测帧间位移的权重，抑制选点抖动。
            weight = .8 if locked else .5
            q = weight * tracked + (1. - weight) * detected
            details = dict(refined_edges=0, temporal=True, **stats)
        _check_quad(q, gray.shape, self.cfg.min_edge_px)
        self.previous, self.stamp = (gray, q.copy()), stamp
        return q, details
