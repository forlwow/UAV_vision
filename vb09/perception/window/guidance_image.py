"""离线单窗引导的图像入口。只消费调用方已选中并关联到同一格窗的左框和四角。"""
from math import atan2, degrees

import numpy as np

from .guidance_fit import GuidanceFit
from .stereo import match_window
from .temporal import CornerHistory


def _slant(gray, box, f, cx):
    """由上下两条线的斜率差估计斜视方向，只作取景依据。"""
    import cv2
    x, y = (box[:2] + box[2:]) * .5
    w, h = box[2:] - box[:2]
    a, t = max(0, int(x - .7*w)), max(0, int(y - .79*h))
    roi = gray[t:int(y + .79*h), a:int(x + .7*w)]
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(roi)[0]
    if lines is None:
        return None
    choices = [[], []]
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        span = abs(x2 - x1)
        if span < .38*w or abs(a + .5*(x1 + x2) - x) > .31*w:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) > .32:
            continue
        v = y1 + t + slope * (x - a - x1)
        if .27*h < abs(v - y) < .77*h:
            score = min(float(span) / w, 1.) - .9 * abs(abs(v - y) / h - .5)
            choices[int(v > y)].append((score, float(v), float(slope)))
    if not all(choices):
        return None
    (_, vt, st), (_, vb, sb) = [max(group, key=lambda e: e[0]) for group in choices]
    slope = (sb - st) / (vb - vt)
    # 竖直窗框在像素列 u 上的投影高度 h(u) 与平面逆深度成正比。
    # slope = h'(x)/h(x)，恢复光轴处的高度 h(cx) 时须减去偏心项。
    normal = degrees(atan2(f * slope, 1. - (x - cx) * slope))
    return normal - degrees(atan2(x - cx, f))


def _stereo_band(left, right, box, fb):
    """窗框附近稀疏点的双向 LK 视差。排除窗心，避免将玻璃反射当作精定位。"""
    import cv2
    x, y = (box[:2] + box[2:]) * .5
    w, h = box[2:] - box[:2]
    mask = np.zeros_like(left)
    for dx, dy, value in ((.67*w, .70*h, 255), (.32*w, .33*h, 0)):
        cv2.rectangle(mask, (int(x-dx), int(y-dy)), (int(x+dx), int(y+dy)), value, -1)
    pts = cv2.goodFeaturesToTrack(left, 100, .005, 6, mask=mask, blockSize=5)
    if pts is None or len(pts) < 4:
        return None, 0
    kw = dict(winSize=(15, 15), maxLevel=2)
    to, valid, _ = cv2.calcOpticalFlowPyrLK(left, right, pts, None, **kw)
    back, valid2, _ = cv2.calcOpticalFlowPyrLK(right, left, to, None, **kw)
    diff = (pts - to)[:, 0]
    ds = diff[:, 0]
    keep = ((valid[:, 0] != 0) & (valid2[:, 0] != 0) & (np.abs(diff[:, 1]) < .7)
            & (np.linalg.norm((pts-back)[:, 0], axis=1) < .75) & (ds > 1.) & (ds < 40.))
    dd = ds[keep]
    if len(dd) < 4:
        return None, len(dd)
    d = np.median(dd)
    inliers = np.abs(dd - d) < max(.65, .12*d)
    n = int(inliers.sum())
    if n < max(4, .60*len(dd)):
        return None, n
    depth = float(fb / np.median(dd[inliers]))
    return (depth if 2. < depth < 20. else None), n


class GuidanceObserver:
    """同一选窗任务、标定和里程计原点独占，输入已校正 BGR 图像及曝光时刻的位姿。"""

    def __init__(self, camera, cfg=None):
        self.fit = GuidanceFit(camera, cfg)
        self.history = CornerHistory(self.fit.cfg)
        self.camera = self.fit.camera

    def observe(self, left, right, sensors, box, quad=None, *, locked=False):
        """box 为 xyxy。quad 可选，只接受同格外框 TL/TR/BR/BL。缺角时只出粗观测。"""
        import cv2
        w, h, f, cx, cy, baseline = self.camera
        obs = {k: sensors.get(k) for k in ("t", "dt", "pose_ok", "p", "v", "yaw")}
        obs.update(seen=False, precise=False, hits=0)
        detail = dict(quad=None, center_cam=None, normal_cam=None, fit_reason="no_quad")
        if box is None or not obs["pose_ok"]:
            return obs, detail
        if left.shape != (h, w, 3) or right.shape != left.shape:
            raise ValueError("bad_image")
        box = np.asarray(box, dtype=float)
        if (box.shape != (4,) or not np.isfinite(box).all() or np.any(box[:2] < 0)
                or np.any(box[2:] > [w, h]) or np.min(box[2:] - box[:2]) < self.fit.cfg.min_edge_px):
            raise ValueError("bad_box")
        p = np.asarray(obs["p"], dtype=float)
        rot = np.asarray(sensors["R"], dtype=float)
        if (rot.shape != (3, 3) or p.shape != (3,) or not np.isfinite(p).all()
                or not np.allclose(rot.T @ rot, np.eye(3), atol=1.e-5)
                or np.linalg.det(rot) > 0):
            raise ValueError("bad_pose")
        gray, other = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (left, right)]
        xy = .5 * (box[:2] + box[2:]) - [cx, cy]
        ray = rot @ np.r_[xy / f, 1.]
        z, count = _stereo_band(gray, other, box, f*baseline)
        obs.update(seen=True, angle=_slant(gray, box, f, cx), n=count,
                   box_ray=(ray / np.linalg.norm(ray)).tolist(), optical=rot[:, 2].tolist())
        if quad is not None:
            try:
                uv, stats = self.history.measure(left, np.asarray(quad, np.float32), obs["t"],
                                                 locked=locked, identified=True)
                ds = match_window(left, right, uv, self.fit.cfg, self.camera)
                detail.update(quad=uv.tolist(), edges=stats["refined_edges"], disp=ds)
                good = [d for d in ds if d is not None and d > 0]
                if len(good) >= 3 and np.ptp(good) < 1.7:
                    z = float(f * baseline / np.median(good))
                fit = self.fit.add(obs["t"], p, rot, uv, ds)
                obs.update(fit)
                detail["fit_reason"] = "collect"
                if "center" in fit:
                    ray = fit["center"] - p
                    detail.update(fit_reason="fit", center_cam=(rot.T @ ray).tolist(),
                                  normal_cam=(rot.T @ fit["normal"]).tolist())
            except (ValueError, np.linalg.LinAlgError) as exc:
                detail["fit_reason"] = str(exc)
        obs.update(z=z, ray=(ray / np.linalg.norm(ray)).tolist())
        return obs, detail
