"""离线单窗关联。用曝光时刻的相对位姿预测已选框，只用当帧实测轮廓给出四角。"""
import numpy as np

from .guidance_boxes import _box, _contains, _iou, _pane_quad, pane_candidates, projected_match, spans_row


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
        self.box = self.quad = self.world_quad = None
        self.update_depth = False

    def bind(self, box, sensors, raw_quad=None, click_px=None):
        b = _box(box)
        if np.any(b[:2] < 0) or np.any(b[2:] > self.size):
            raise ValueError("bad_box")
        self.p, self.rot, self.origin = _pose(sensors)
        self.quad = None
        if raw_quad is not None:
            q = _pane_quad(raw_quad, self.size)
            if not np.allclose(b, np.r_[q.min(0), q.max(0)]):
                raise ValueError("box_quad_mismatch")
            self.quad = q.copy()
        self.box = b.copy()
        self.click = None if click_px is None else np.asarray(click_px, float).copy()
        if self.click is not None and (self.click.shape != (2,)
                                       or not np.all((b[:2] < self.click) & (self.click < b[2:]))):
            raise ValueError("bad_aim")
        self.prev = self.flow_box = None
        self.misses = self.without_quad = 0
        self.stamp = sensors.get("t")
        self.world_quad = self.world_stamp = None
        self.z = 8.  # 只给初始像素投影使用，不能充当双目距离。
        self.update_depth = True
        self.seed = None
        if self.quad is not None:
            self._save_rays()

    def _save_rays(self, z=None):
        # 冻结参考曝光的视点、四条射线与该视点的深度，独立于上一帧预测。
        rays = np.column_stack(((self.quad - self.pp) / self.f, np.ones(4)))
        self.seed = self.p, rays @ self.rot.T
        self.seed_z, self.seed_age = z, 0

    def _seed_depth(self, z):
        if self.seed is None:
            return
        origin, rays = self.seed
        if self.seed_z is None:
            # 首次双目深度可能晚于点击。用当前相机的等深面与原中心射线
            # 求交，保留原点选方向，不能直接拿下一帧的四角替换它。
            optical = self.rot[:, 2]
            cosine = rays.mean(0) @ optical
            if cosine > 0.:
                distance = (z + (self.p - origin) @ optical) / cosine
                if distance > 0.:
                    self.seed_z = distance
        elif (self.seed_age >= 10 and np.linalg.norm(origin - self.p) > .05
              and self._guard(self.box, self.p, self.rot, strict=True)):
            # 跨多帧移动后才更新等深近似，且新轮廓和深度须同时吻合旧参考。
            # 单次离群深度可以影响逐帧预测，不能污染长期身份参考。
            expected_z = (origin + self.seed_z * rays.mean(0) - self.p) @ self.rot[:, 2]
            if abs(z - expected_z) <= .20 * expected_z:
                self._save_rays(z)

    def depth(self, z):
        # 只配对刚保存的曝光位姿。漏角时的粗深度不能写回旧四角的坐标系。
        if self.update_depth and z is not None and np.isfinite(z) and z > 0:
            self.z = float(z)
            self._seed_depth(self.z)

    def _project_points(self, uv, p, rot):
        rays = np.column_stack(((uv - self.pp) / self.f, np.ones(len(uv))))
        xyz = (rays * self.z @ self.rot.T + self.p - p) @ rot
        if np.any(xyz[:, 2] <= 0.):
            return None
        return xyz[:, :2] / xyz[:, 2:] * self.f + self.pp

    def _world_pixels(self, corners, p, rot):
        xyz = (corners - p) @ rot
        if np.any(xyz[:, 2] <= 0.):
            return None
        return xyz[:, :2] / xyz[:, 2:] * self.f + self.pp

    def anchor(self, corners_world_m, stamp):
        """只接纳与本次同窗实测四角对得上的精解。局部补角、歧义帧不续期。"""
        if (self.box is None or self.quad is None or not self.update_depth
                or stamp is None or stamp != self.stamp or not np.isfinite(stamp)
                or self.world_stamp is not None and stamp <= self.world_stamp):
            return False
        corners = np.asarray(corners_world_m, dtype=float)
        if corners.shape != (4, 3) or not np.isfinite(corners).all():
            return False
        uv = self._world_pixels(corners, self.p, self.rot)
        if uv is None or np.linalg.norm(uv - self.quad, axis=1).max() > 12.:
            return False
        self.world_quad, self.world_stamp = corners.copy(), stamp
        if self.seed_z is None:
            self._seed_depth((corners.mean(0) - self.p) @ self.rot[:, 2])
        return True

    def _project(self, p, rot, stamp=None):
        corners = self.quad
        if corners is None:  # 仅作检索范围，永远不把外接框顶点作为四角返回。
            a, b, c, d = self.box
            corners = np.array([[a, b], [c, b], [c, d], [a, d]])
        if (self.world_quad is not None and stamp is not None
                and 0. <= stamp - self.world_stamp <= .60 + 1.e-9):
            uv = self._world_pixels(self.world_quad, p, rot)
        else:
            uv = self._project_points(corners, p, rot)
        if uv is not None and np.all(np.ptp(uv, axis=0) > 0):
            return np.r_[uv.min(0), uv.max(0)]
        return None

    def project(self, sensors):
        """当前曝光时刻的预测范围。供局部找边使用，不能作为当帧测量。"""
        if self.box is None:
            return None
        p, rot, origin = _pose(sensors)
        if origin != self.origin or self.misses > 14:
            return None
        return self._project(p, rot, sensors.get("t"))

    @staticmethod
    def _same_extent(box, predicted, minimum=.80):
        ratio = (box[2:] - box[:2]) / (predicted[2:] - predicted[:2])
        return minimum <= ratio.min() and ratio.max() <= 1. / minimum

    def _guard(self, box, p, rot, strict=False):
        if self.seed is None:
            return True
        origin, rays = self.seed
        z = self.z if self.seed_z is None else self.seed_z
        uv = self._world_pixels(origin + z * rays, p, rot)
        if uv is None:
            return False
        ref = np.r_[uv.min(0), uv.max(0)]
        if strict:
            return self._same_extent(box, ref, .90) and _iou(box, ref) >= .80
        return self._same_extent(box, ref) and _iou(box, ref) >= .65

    def _identify(self, detections, predicted, p, rot):
        # 先在预测的原窗内找当帧实测四角。即使 YOLO 同时给出整扇、半扇和
        # 多格合并框，唯一同窗轮廓也可以独立完成关联。编号只作插件提示。
        nearby, matches = False, []
        for pane in pane_candidates(detections):
            b = np.asarray(pane["box"])
            iou = _iou(b, predicted)
            nearby |= iou >= .35
            if iou >= .60 and self._same_extent(b, predicted):
                matches.append((b, pane))
        if nearby:
            if len(matches) != 1:
                return "ambiguous", None, None
            b, pane = matches[0]
            if not self._guard(b, p, rot):
                return "ambiguous", None, None
            if self.quad is None and self.click is not None:
                xy = self._project_points(self.click[None], p, rot)
                if xy is None or not _contains(pane["raw_quad"], xy[0]):
                    return "ambiguous", None, None
            return "yolo", b, pane

        # 缺角只能短时借用尺寸与位置都吻合的当帧框。始终相对上一次实测
        # 四角复核，禁止从多个逐次缩小的框链式更新到局部或漂向相邻窗。
        boxes = [_box(b) for b in detections["boxes"]]
        idx, via = projected_match(boxes, detections["scores"], predicted)
        if idx is None:
            return via, None, None
        b = boxes[idx]
        if spans_row(boxes, b[:2], b[2:]):
            return "ambiguous", None, None
        if (not self._same_extent(b, predicted, .85) or _iou(b, predicted) < .70
                or np.min(b[2:] - b[:2]) < detections.get("min_box_px", 12.)):
            return "lost", None, None
        if not self._guard(b, p, rot):
            return "ambiguous", None, None
        return "tentative", b, None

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
        t = sensors.get("t")
        predicted = self._project(p, rot, t)
        self.update_depth = False
        cur = pane = None
        if predicted is not None:
            out["via"], cur, pane = self._identify(detections, predicted, p, rot)
        self.misses = self.misses + 1 if cur is None else 0
        self.without_quad = self.without_quad + 1 if pane is None else 0
        if (out["via"] == "tentative" and self.quad is not None and self.without_quad <= 2
                and (t is None or self.stamp is not None and 0. < t - self.stamp <= .60 + 1.e-9)):
            out["via"] = "yolo"
        if (out["via"] == "lost" and predicted is not None
                and self.misses <= 3 and self.prev is not None):
            cur = _flow(self.prev, gray, self.flow_box)
            if cur is not None:
                out["via"] = "flow"
        self.prev = self.flow_box = None
        if cur is None:
            return out
        if (np.any(cur[:2] < 0) or np.any(cur[2:] > self.size)
                or np.min(cur[2:] - cur[:2]) < 12.):
            out["via"] = "lost"
            return out
        if pane is not None:
            self.box, self.p, self.rot, self.stamp = cur.copy(), p, rot, t
            self.quad = np.asarray(pane["raw_quad"])
            if self.seed is None:
                self._save_rays()
            else:
                self.seed_age += 1
            self.update_depth = True
            out["raw_quad"], out["track"] = pane["raw_quad"], pane["track"]
        if self.quad is not None:
            self.prev, self.flow_box = gray, cur.copy()
        out["box"] = cur.tolist()
        return out
