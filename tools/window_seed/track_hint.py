"""给巡检插件的单向检索提示。编号、预测框和强度都不作为定位观测。"""
import numpy as np

from vb09.perception.window.guidance_boxes import _iou, _pane_quad


def _same_pane(raw, candidates, size, previous=None):
    """外观相似的邻窗不能抢号，局部轮廓和多个相近候选不择优强绑。"""
    import cv2
    ref = np.asarray(raw, np.float32)
    area = cv2.contourArea(ref)
    extent = np.ptp(ref, axis=0)
    matches = []
    for candidate in candidates:
        if candidate.get("boundary") != "frame_outer":
            continue
        try:
            q = _pane_quad(candidate.get("polygon"), size).astype(np.float32)
        except (ValueError, TypeError):
            continue
        inter = cv2.intersectConvexConvex(ref, q)[0]
        union = area + cv2.contourArea(q) - inter
        if union <= 0 or inter < .60 * union:
            continue
        if matches:
            return None
        # 同一编号续期可容忍个别角变化，整格重合要求保持不变。
        tolerance = .15 if previous is not None and candidate.get("track_id") == previous else .12
        aligned = inter >= .88 * union and np.all(np.abs(ref - q) <= tolerance * extent)
        matches.append(candidate.get("track_id") if aligned else None)
    return matches[0] if matches else None


class TrackHint:
    def __init__(self, timeout, track, stamp):
        self.timeout = min(1., timeout)
        self.track, self.track_t = track, stamp
        self.measured_t = None

    def request(self, association, sensors):
        box = association.project(sensors)
        if box is None or np.any(box[:2] < 0) or np.any(box[2:] > association.size):
            return {}
        t = sensors["t"]
        hint = {}
        if self.track is not None and 0 < t - self.track_t < self.timeout:
            hint["selected_track_id"] = self.track
        # 不用首次点击时的假定深度，也不用弱票留下的短时光流图做投影。
        if self.measured_t is not None and self.measured_t == association.stamp:
            age = t - self.measured_t
            if 0 < age < self.timeout:
                hint.update(projected_box=box.tolist(), tracking_confidence=1. - age / self.timeout)
        return hint

    def update(self, frame, candidates, size, reviewed, stereo_verified):
        """只用当前实测刷新提示。即使漏检或短暂歧义也不能给旧编号续期。"""
        obs = frame["obs"]
        predicted = frame["plugin_hint"].get("projected_box")
        old_visible = self.track is not None and any(c.get("track_id") == self.track for c in candidates)
        if (not reviewed or frame["via"] != "yolo" or frame.get("partial_review")
                or frame.get("weak_ambiguity") or frame.get("disputed_index") is not None
                or obs.get("coarse_only") or obs.get("identity_only")
                or frame["fit_reason"] not in ("fit", "collect")):
            if old_visible and predicted is None:
                # 只有点选编号或上一拍是弱票，无法排除插件已经把编号给了邻窗。
                self.track = None
            elif old_visible:
                # 冲突帧即便不能续期，也可以否决出现在邻格的旧编号。
                x, y, u, v = predicted
                ref = [[x, y], [u, y], [u, v], [x, v]]
                if _same_pane(ref, candidates, size) != self.track:
                    self.track = None
            return
        z = obs.get("z")
        if z is not None and np.isfinite(z) and z > 0:
            self.measured_t = frame["t"]
        track = frame["track"]
        if track is None and frame.get("corner_source") == "stereo_lines" and stereo_verified:
            if (frame["fit_reason"] == "fit" and predicted is not None
                    and _iou(np.asarray(predicted), np.asarray(frame["box"])) >= .75):
                track = _same_pane(frame["raw_quad"], candidates, size,
                                   frame["plugin_hint"].get("selected_track_id"))
        if track is not None:
            if self.track != track:
                frame["hint_rebound"] = track
            self.track, self.track_t = track, frame["t"]
        elif old_visible:
            # 旧编号出现在别处或只匹配到局部，禁止下一拍继续指向它。
            self.track = None
