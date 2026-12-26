"""同机观测用的单窗局部跟踪。调用方负责帧号、时间、标定和世界系复核。

只从已选的单窗四角开始，跟丢后必须重新选窗。相邻画面若恰好跳了整格
且图像完全一样，光流本身无法判断身份，不能用本模块单独放行移动。
"""
import numpy as np

from .config import WindowConfig
from .plugin import _match


def _check_image(image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 16):
        raise ValueError("bad_image")


def _check_quad(q, shape, min_edge):
    h, w = shape
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise ValueError("bad_quad")
    if np.any(q < 7) or np.any(q > [w - 8, h - 8]):
        raise ValueError("clipped")
    edges = np.roll(q, -1, axis=0) - q
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if np.any(turns <= 0) or np.min(np.linalg.norm(edges, axis=1)) < min_edge:
        raise ValueError("bad_quad")
    return edges


def _patches(gray, q, size=15):
    import cv2
    patches = np.array([cv2.getRectSubPix(gray, (size, size), (float(x), float(y)))
                        for x, y in q], dtype=np.float32).reshape(4, -1)
    patches -= patches.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(patches, axis=1, keepdims=True)
    if np.any(norm < 3 * size):
        raise ValueError("weak_corner")
    return patches / norm


class LocalWindowTracker:
    """输入同一标定下的校正 BGR 双目。任何跟踪失败都清除旧种子。"""

    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else WindowConfig()
        self.reset()

    def reset(self):
        self._state = None

    def seed(self, left_bgr, candidate):
        """使用选中帧的真实四角，拒绝只含外接框的远距建议。"""
        import cv2
        self.reset()
        _check_image(left_bgr)
        if not isinstance(candidate, dict) or "quad" not in candidate:
            raise ValueError("no_quad")
        if candidate.get("boundary") not in ("glass", "frame_outer"):
            raise ValueError("bad_boundary")
        try:
            q = np.array(candidate["quad"], dtype=np.float32, order="C", copy=True)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("bad_quad") from exc
        gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        _check_quad(q, gray.shape, self.cfg.min_edge_px)
        self._state = (gray, q, _patches(gray, q), candidate["boundary"])

    def update(self, left_bgr, right_bgr):
        """只在新帧上计算视差，返回可供 locate.estimate 复核的单窗候选。"""
        import cv2
        if self._state is None:
            raise ValueError("not_seeded")
        prev, p, anchor, boundary = self._state
        self.reset()
        _check_image(left_bgr)
        _check_image(right_bgr)
        if left_bgr.shape != right_bgr.shape or prev.shape != left_bgr.shape[:2]:
            raise ValueError("size_changed")
        gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        opts = dict(winSize=(35, 35), maxLevel=2, minEigThreshold=1.e-5)
        try:
            q, fwd, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p, None, **opts)
            if not fwd.all():
                raise ValueError("corner_lost")
            edges = _check_quad(q, gray.shape, self.cfg.min_edge_px)
            back, rev, _ = cv2.calcOpticalFlowPyrLK(gray, prev, q, None, **opts)
            if not rev.all() or not np.all(np.linalg.norm(p - back, axis=1) <= self.cfg.max_fb_px):
                raise ValueError("flow_conflict")

            # 限制单帧位移和形变，拒绝跳到相邻格。再与最初的角点比对，限制累积漂移。
            old = np.roll(p, -1, axis=0) - p
            lengths = np.linalg.norm(old, axis=1)
            # 横长窗允许较大的水平位移，竖长窗同理，仍须小于跨格运动。
            if (np.any(np.abs(q - p) > np.minimum(48., .30 * np.ptp(p, axis=0)))
                    or np.any(np.linalg.norm(edges - old, axis=1) > .20 * lengths)):
                raise ValueError("motion_jump")
            if np.any(np.sum(_patches(gray, q) * anchor, axis=1) < .60):
                raise ValueError("appearance_changed")
            disparities = _match(left_bgr, right_bgr, q, self.cfg)
            if sum(d is not None for d in disparities) < 3:
                raise ValueError("few_matches")
        except cv2.error as exc:
            raise ValueError("flow_error") from exc
        self._state = (gray, q, anchor, boundary)
        # idx 是新单窗帧内的索引。旧检测分数与旧视差都不能作为这一帧的证据。
        return dict(idx=0, boundary=boundary, score=None, polygon=q.tolist(),
                    quad=q.tolist(), disp=disparities)
