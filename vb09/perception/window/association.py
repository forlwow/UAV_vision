"""离线单窗关联。用曝光时刻的相对位姿预测已选框，只用当帧实测轮廓给出四角。"""
import numpy as np

from .guidance_boxes import _box, _iou, projected_match


def _flow(previous, gray, box):
    """短时丢框仅在窗框多侧的往返光流一致时外推一个像素框。"""
    import cv2
    x1, y1, x2, y2 = np.rint(box).astype(int)
    mask = np.zeros_like(previous)
    cv2.rectangle(mask, (x1-4, y1-4), (x2+4, y2+4), 255, -1)
    dx, dy = (x2-x1)//5, (y2-y1)//5
    cv2.rectangle(mask, (x1+dx, y1+dy), (x2-dx, y2-dy), 0, -1)
    pts = cv2.goodFeaturesToTrack(previous, 100, .006, 5, mask=mask, blockSize=5)
    if pts is None or len(pts) < 8:
        return None
    after, ok, err = cv2.calcOpticalFlowPyrLK(previous, gray, pts, None)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, previous, after, None)
    keep = ((ok[:, 0] > 0) & (valid[:, 0] > 0) & (err[:, 0] < 20)
            & (np.linalg.norm((back - pts)[:, 0], axis=1) < .65))
    if keep.sum() < 8:
        return None
    offsets = (after - pts)[:, 0][keep]
    shift = np.median(offsets, axis=0)
    support = pts[:, 0][keep][np.linalg.norm(offsets - shift, axis=1) < 2.]
    if (len(support) < max(8, .60 * len(offsets)) or np.linalg.norm(shift) > 24
            or np.any(np.ptp(support, axis=0) < .40 * (box[2:] - box[:2]))):
        return None
    return box + np.tile(shift, 2)


def _pose(sensors):
    p = np.asarray(sensors.get("p"), dtype=float)
    rot = np.asarray(sensors.get("R"), dtype=float)
    if (sensors.get("pose_ok") is not True or sensors.get("reset")
            or p.shape != (3,) or not np.isfinite(p).all() or rot.shape != (3, 3)
            or not np.allclose(rot.T @ rot, np.eye(3), atol=1.e-5) or np.linalg.det(rot) > 0):
        raise ValueError("bad_pose")
    return p.copy(), rot.copy(), (sensors.get("world_id"), sensors.get("reset_id"))


class Association:
    """一次人工点选绑定一格窗。坐标系与 GuidanceObserver 一致，像素系右下前。"""

    def __init__(self, camera):
        w, h, self.f, cx, cy, _ = camera
        self.pp = np.array([cx, cy])
        self.size = (w, h)
        self.box = None

    def bind(self, box, sensors):
        b = _box(box)
        if np.any(b[:2] < 0) or np.any(b[2:] > self.size):
            raise ValueError("bad_box")
        self.p, self.rot, self.origin = _pose(sensors)
        self.box = b.copy()
        self.prev = None
        self.misses = 0
        self.z = 8.  # 只给初始像素投影使用，不能充当双目距离。

    def depth(self, z):
        if z is not None and np.isfinite(z) and z > 0:
            self.z = float(z)

    def _project(self, p, rot):
        corners = self.box.reshape(2, 2)
        rays = np.column_stack(((corners - self.pp) / self.f, np.ones(2)))
        xyz = (rays * self.z @ self.rot.T + self.p - p) @ rot
        if np.any(xyz[:, 2] <= 0.):
            return None
        rect = (xyz[:, :2] / xyz[:, 2:] * self.f + self.pp).ravel()
        return rect if np.all(rect[2:] > rect[:2]) else None

    def match(self, left, detections, sensors):
        import cv2
        out = dict(box=None, raw_quad=None, via="lost", track=None)
        if self.box is None:
            return out
        p, rot, origin = _pose(sensors)
        if origin != self.origin or self.misses > 14:
            self.box = self.prev = None
            return out
        if left.shape != (self.size[1], self.size[0], 3):
            raise ValueError("bad_image")
        gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        predicted = self._project(p, rot)
        cur = None
        if predicted is not None:
            boxes = [_box(b) for b in detections["boxes"]]
            idx, out["via"] = projected_match(boxes, detections["scores"], predicted)
            if idx is not None:
                cur = boxes[idx]
        self.misses = self.misses + 1 if cur is None else 0
        if (out["via"] == "lost" and predicted is not None
                and self.misses <= 3 and self.prev is not None):
            cur = _flow(self.prev, gray, self.box)
            if cur is not None:
                out["via"] = "flow"
        self.prev = None
        if cur is None:
            return out
        if (np.any(cur[:2] < 0) or np.any(cur[2:] > self.size)
                or np.min(cur[2:] - cur[:2]) < 12.):
            out["via"] = "lost"
            return out
        self.box, self.p, self.rot, self.prev = cur.copy(), p, rot, gray
        out["box"] = cur.tolist()
        if out["via"] == "yolo":
            matches = []
            for item in detections["items"]:
                q = np.asarray(item["polygon"])
                if (item["boundary"] == "frame_outer"
                        and _iou(cur, np.r_[q.min(0), q.max(0)]) >= .45):
                    matches.append(item)
            if len(matches) == 1:
                out["raw_quad"] = matches[0]["polygon"]
                out["track"] = matches[0].get("track_id")
        return out
