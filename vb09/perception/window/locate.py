"""机载侧只依赖 NumPy。结果供检查，不写入可执行目标 fr.target。"""
from collections import deque
import math

import numpy as np

from .multiview import WindowPosition

REFINE_MIN_M = 3.0
REFINE_MAX_M = 5.0


def estimate(candidate, camera, cfg):
    """由矩形的两组平行边求法向，用双目角点视差确定米制尺度。"""
    if "quad" not in candidate:
        raise ValueError("no_quad")
    w, h, f, cx, cy, baseline = camera
    uv = np.asarray(candidate["quad"], dtype=float)
    if uv.shape != (4, 2) or not np.isfinite(uv).all():
        raise ValueError("bad_quad")
    if np.any(uv < 1) or np.any(uv > [w - 2, h - 2]):
        raise ValueError("clipped")
    edges = np.roll(uv, -1, axis=0) - uv
    cross = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if np.min(np.linalg.norm(edges, axis=1)) < cfg.min_edge_px or not np.all(cross > 0):
        raise ValueError("bad_quad")
    rays = np.column_stack(((uv - [cx, cy]) / f, np.ones(4)))
    # 对角线在空间中心平分。四角深度归一化为平均 1，未知实际宽高。
    A = np.vstack((rays.T * [1, -1, 1, -1], np.ones(4)))
    depths = np.linalg.solve(A, [0., 0., 0., 4.])
    if not np.all(depths > 0):
        raise ValueError("behind_camera")
    rect = depths[:, None] * rays
    u, v = rect[1] - rect[0], rect[3] - rect[0]
    n = np.cross(v, u)
    norm = np.linalg.norm(n)
    orth = math.degrees(math.atan2(abs(u @ v), norm))
    if norm < 1e-10 or orth > cfg.max_orth_error_deg:
        raise ValueError("non_rectangular")
    n /= norm
    d = np.asarray(candidate["disp"], dtype=float)
    if d.shape != (4,):
        raise ValueError("bad_disparities")
    good = np.isfinite(d) & (d >= cfg.min_disp_px) & (d <= uv[:, 0])
    indices = np.flatnonzero(good)
    if good.sum() < 3:
        raise ValueError("few_matches")
    offsets = -(rays[good] @ n) * (f * baseline / d[good])
    # 允许一个明显的误匹配。只有唯一一组三角点一致时才剔除，禁止两两分组后择优。
    if len(offsets) == 4 and np.ptp(offsets) > cfg.max_spread_m:
        ordered = np.argsort(offsets)
        groups = [s for s in (ordered[:3], ordered[1:]) if np.ptp(offsets[s]) <= cfg.max_spread_m]
        if len(groups) == 1:
            offsets, indices = offsets[groups[0]], indices[groups[0]]
    spread = float(np.ptp(offsets))
    if np.min(offsets) <= 0 or spread > cfg.max_spread_m:
        raise ValueError("disparity_conflict")
    H = float(np.median(offsets))
    rect *= -H / (n @ rect.mean(axis=0))
    center = rect.mean(axis=0)
    if not np.isfinite(center).all() or center[2] <= 0:
        raise ValueError("bad_center")
    return dict(center_rect_m=center.tolist(), normal_rect=n.tolist(), plane_distance_m=H,
                range_m=float(np.linalg.norm(center)), matches=len(offsets),
                corners_rect_m=rect.tolist(), inlier_indices=indices.tolist(),
                orth_error_deg=orth, spread_m=spread)


class WindowLocator:
    kind = "window"

    def __init__(self, cfg, f, R1, *, localize_only=False):
        if localize_only and (cfg.position_min_m < 3. or cfg.min_hits > cfg.fit_frames):
            raise ValueError("定位要求垂距至少 3 m，缓存帧数须覆盖最少观测帧数")
        self.position = WindowPosition(cfg) if localize_only else None
        self.cfg, self.f, self.R1 = cfg, f, np.asarray(R1, float)
        self.last_t = None
        self.hits = 0
        self.reference = None
        self.camera = None
        self.track_key = None
        self.recent = deque(maxlen=cfg.min_hits)
        self.band_hits = 0

    def same_rig(self, f, R1):
        return abs(f - self.f) < 1e-6 and np.allclose(self.R1, R1, atol=1e-7, rtol=0)

    def update(self, fr, T_WC, t):
        state = dict(count=len(fr.cands), hits=0, consistent=False, approach_allowed=False,
                     track_key=fr.track_key)
        fr.dbg["window"] = state
        try:
            if fr.stage in ("invalid_packet", "provider_error", "expired", "version_mismatch"):
                raise ValueError(fr.stage)
            if not math.isfinite(t) or fr.t != t or (self.last_t is not None and t <= self.last_t):
                raise ValueError("stale")
            if (self.last_t is None or t - self.last_t > self.cfg.lost_timeout
                    or self.camera != tuple(fr.camera) or self.track_key != fr.track_key):
                self.hits = 0
            self.last_t, self.camera, self.track_key = t, tuple(fr.camera), fr.track_key
            if not fr.cands:
                raise ValueError("search")
            if len(fr.cands) != 1:
                raise ValueError("ambiguous")
            if self.position is not None and not fr.track_key:
                raise ValueError("unselected")
            c = fr.cands[0]
            state.update(boundary=c["boundary"], score=c.get("score"))
            state.update(estimate(c, fr.camera, self.cfg))
            if self.position is not None and state["plane_distance_m"] < self.cfg.position_min_m - 1e-9:
                raise ValueError("below_position_min")
            try:
                T_WC = np.asarray(T_WC, dtype=float)
            except (ValueError, TypeError):
                raise ValueError("no_pose") from None
            if (T_WC.shape != (4, 4) or not np.isfinite(T_WC).all()
                    or not np.allclose(T_WC[3], [0., 0., 0., 1.])):
                raise ValueError("no_pose")
            # T_WC 使用原始左目坐标。法向只旋转，中心还要加相机平移。
            rotation = T_WC[:3, :3] @ self.R1.T
            if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                    or np.linalg.det(rotation) < 0):
                raise ValueError("bad_rotation")
            p = rotation @ state["center_rect_m"] + T_WC[:3, 3]
            n = rotation @ state["normal_rect"]
            state.update(center_world_m=p.tolist(), normal_world=n.tolist())
            if self.hits:
                p0, n0, boundary = self.reference
                if (boundary != c["boundary"] or np.linalg.norm(p - p0) > self.cfg.max_jump_m
                        or n @ n0 < math.cos(math.radians(self.cfg.max_normal_change_deg))):
                    raise ValueError("geometry_changed")
            else:
                self.reference = (p, n, c["boundary"])
                self.recent.clear()
                if self.position is not None:
                    self.position.reset()
                self.band_hits = 0
            self.hits += 1
            state.update(hits=self.hits, consistent=self.hits >= self.cfg.min_hits)
            if fr.track_key:
                # 在采集时刻变换到同一世界系后再滤波。飞机在移动，不能平均历帧相机距离。
                self.recent.append((p, n))
                ps, ns = (np.asarray(a) for a in zip(*self.recent))
                center = np.median(ps, axis=0)
                normal = np.mean(ns, axis=0)
                length = np.linalg.norm(normal)
                if length < 1e-6:
                    raise ValueError("normal_conflict")
                normal /= length
                delta = T_WC[:3, 3] - center
                distance = float(delta @ normal)
                if distance <= 0:
                    raise ValueError("wrong_side")
                spread = float(np.max(np.linalg.norm(ps - center, axis=1)))
                angle = float(np.degrees(np.arccos(np.clip(np.min(ns @ normal), -1., 1.))))
                in_band = (REFINE_MIN_M <= distance <= REFINE_MAX_M
                           and REFINE_MIN_M <= state["plane_distance_m"] <= REFINE_MAX_M)
                self.band_hits = self.band_hits + 1 if in_band else 0
                state.update(filtered_center_world_m=center.tolist(), filtered_normal_world=normal.tolist(),
                             filtered_plane_distance_m=distance, filtered_range_m=float(np.linalg.norm(delta)),
                             center_spread_m=spread, normal_spread_deg=angle, band_hits=self.band_hits)
                if self.position is not None:
                    if distance < self.cfg.position_min_m - 1e-9:
                        raise ValueError("below_position_min")
                    state["position"] = self.position.add(fr.camera, c, rotation, T_WC[:3, 3], t, state)
            fr.stage = "consistent" if state["consistent"] else "verify"
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.hits = 0
            self.band_hits = 0
            state.update(hits=0, consistent=False, band_hits=0)
            if self.position is not None:
                self.position.reset()
            for field in list(state):
                if field.endswith(("_world_m", "_world")) or field.startswith("filtered_"):
                    state.pop(field, None)
            fr.stage = "degenerate" if isinstance(exc, np.linalg.LinAlgError) else str(exc)
            fr.rejected.append(fr.stage)
        state["stage"] = fr.stage

    def extra(self, fr, T_WC, warn=None):
        return dict(kind=self.kind, sim=True, published=False, window=fr.dbg.get("window", {}))
