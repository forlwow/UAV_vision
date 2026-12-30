"""远距取景时复核侧移方向。仅可降级一个已送达的常规拟合。"""
from math import cos, radians, sin

import numpy as np

from .coarse_fit import _lower
from .guidance import _axes, _guard_plane, _number, _vec, _wrap, _yaw


def _same_cell(point, reference, ray, z):
    delta = point - reference
    depth = float(delta @ ray)
    return abs(depth) <= .10 * z and np.linalg.norm(delta - depth * ray) <= .15


class FarConsensus:
    """按曝光顺序保存最新反证。方向、拟合与单帧保护面全部来自送达包。"""

    def __init__(self, cfg, max_age_s):
        self.cfg, self.max_age = cfg, max_age_s
        self.latest = None
        self.min_alignment = cos(radians(min(10., cfg.max_normal_change_deg)))

    def observe(self, frame):
        # 同一曝光先作为画面、后作为送达包出现。后者不能覆盖新图或再算一票。
        if not isinstance(frame, dict) or type(frame.get("seq")) is not int or _number(frame.get("t")) is None:
            return
        if self.latest and (frame["t"] <= self.latest["t"] or frame["seq"] <= self.latest["seq"]):
            return
        self.latest = frame

    def _fit(self, frame, pose, reference):
        obs = frame.get("obs")
        if (frame.get("via") != "yolo" or frame.get("corner_source") != "stereo_lines"
                or frame.get("fit_reason") != "fit" or frame.get("disputed_index") is not None
                or any(frame.get(k) for k in ("stereo_only", "partial_review", "weak_ambiguity", "disputed_corners"))
                or not isinstance(obs, dict) or obs.get("t") != frame.get("t")
                or obs.get("seen") is not True or obs.get("pose_ok") is not True or obs.get("reset")
                or any(obs.get(k) != pose.get(k) for k in ("world_id", "reset_id"))
                or obs.get("identity_only") or _number(obs.get("hits"), 0.) < max(5, self.cfg.min_hits)
                or not 0. <= _number(obs.get("sigma_d"), np.inf) <= .50
                or not 0. <= _number(obs.get("sigma_a"), np.inf) <= 10.):
            return None
        pair = np.asarray([frame.get("raw_quad"), frame.get("right_quad")], float)
        disp = np.asarray(frame.get("disp"), float)
        if pair.shape != (2, 4, 2) or disp.shape != (4,) or not np.isfinite(pair).all():
            return None
        dx, dy = (pair[0] - pair[1]).T
        valid = (disp >= self.cfg.min_disp_px) & (abs(disp - dx) <= min(.8, self.cfg.max_disp_residual_px))
        if valid.sum() < 3 or np.min(dx) < self.cfg.min_disp_px or np.max(abs(dy)) > min(1., self.cfg.max_y_px):
            return None
        p, center, normal = _vec(obs.get("p")), _vec(obs.get("center")), _vec(obs.get("normal"), True)
        ray, optical = _vec(obs.get("box_ray"), True), _vec(obs.get("optical"), True)
        z, angle = _number(obs.get("z")), _number(obs.get("angle"))
        if (any(x is None for x in (p, center, normal, ray, optical, z, angle))
                or ray @ optical < .5 or not 6. < z < 30. or abs(normal[1]) > .35):
            return None
        point = p + ray * (z / (ray @ optical))
        slant = _wrap(_yaw(-normal) - _yaw(ray))
        sa = max(5., obs["sigma_a"])
        if (not 7. <= (p - center) @ normal <= 10. or not 8. <= abs(angle) < 70.
                or abs(slant - angle) > 8. or abs(slant) < max(8., sa + 2.)
                or not _same_cell(point, reference, ray, z) or not _same_cell(center, reference, ray, z)
                or not _same_cell(point, center, ray, z)
                or _lower(center - p, normal, .50, sa) <= max(6., self.cfg.safety_min_m)):
            return None
        if obs.get("coarse_only") or obs.get("far_guide"):
            # 最新弱图也有单帧保护面。它只能否决旧包，不能替旧包补一票或补保护面。
            guard, stamp = _guard_plane(obs, p), _number(obs.get("far_strict_t"))
            if (not obs.get("far_guide") or guard is None or stamp is None
                    or not 0. <= pose["t"] - stamp <= self.cfg.lost_timeout + 1.e-9
                    or guard[1] @ normal < self.min_alignment or not _same_cell(guard[0] + p, reference, ray, z)
                    or _lower(*guard, .50, sa) <= max(6., self.cfg.safety_min_m)):
                return None
        return normal, ray, z, sa

    def lateral(self, frame, pose, ready_point, confirmed):
        """当前画面只可否决。送达包须自带至少两次同格同向的独立实测，含本拍。"""
        now = _number(pose.get("t")) if isinstance(pose, dict) else None
        latest, ref = self.latest, _vec(ready_point)
        if (not isinstance(frame, dict) or not isinstance(frame.get("obs"), dict)
                or now is None or _number(confirmed) is None or ref is None
                or self.cfg.coarse_spread_m <= self.cfg.max_spread_m
                or pose.get("pose_ok") is not True or pose.get("reset")
                or latest is None or latest["t"] != now or type(frame.get("seq")) is not int
                or _number(frame.get("t")) is None or not confirmed < frame["t"] <= now
                or now - frame["t"] > self.max_age + 1.e-9 or frame["seq"] > latest["seq"]):
            return None
        source = frame["obs"]
        support = frame.get("far_support")
        if (source.get("coarse_only") or source.get("far_guide") or source.get("precise") is not False
                or not isinstance(support, (tuple, list)) or not 2 <= len(support) <= 3):
            return None
        try:
            src = self._fit(frame, pose, ref)
            veto = self._fit(latest, pose, ref)
            if src is None or veto is None:
                return None
            normal, ray, z, sa = src
            across = _axes(_yaw(ray))[1]
            direction = across if normal @ across > 0. else -across
            if veto[0] @ normal < self.min_alignment or veto[0] @ direction <= sin(radians(veto[3])):
                return None
            votes, previous = 0, -np.inf
            for stamp, center, axis in support:
                c, n = _vec(center), _vec(axis, True)
                if (_number(stamp) is None or not previous < stamp <= frame["t"] or c is None or n is None):
                    return None
                previous = stamp
                if stamp <= confirmed or frame["t"] - stamp > min(self.max_age, self.cfg.lost_timeout) + 1.e-9:
                    continue
                if (not _same_cell(c, ref, ray, z) or not _same_cell(c, source["center"], ray, z)
                        or abs(n[1]) > .35 or normal @ n < self.min_alignment or n @ direction <= sin(radians(sa))):
                    if stamp == frame["t"]:
                        return None
                    continue
                votes += 1
            if previous != frame["t"] or votes < 2:
                return None
        except (TypeError, ValueError, OverflowError):
            return None
        return dict(source, far_guide=True, far_consensus=True, coarse_only=True,
                    far_strict_t=frame["t"], guard_plane=support[-1][1:], sigma_d=.50, sigma_a=sa)
