"""上方短格的同框外沿复核。只为已选内格补充法向，不能改变窗心和身份。"""
import numpy as np

from .guidance_fit import GuidanceFit, slant_gap_deg
from .stereo import match_window
from .tracker import _check_quad


def _rim(gray, quad, cfg):
    """沿本格两根竖框和下横框找另一条实体边。上沿须在原交线处重测。"""
    import cv2
    q = np.asarray(quad, float)
    w, h = np.ptp(q, axis=0)
    if not 0. < h < .8*w:
        return None
    x, y = np.maximum(0, np.floor(q.min(0) - [.3*w, .5*h]).astype(int))
    r, b = np.ceil(q.max(0) + [.3*w, .5*h]).astype(int)
    found = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray[y:b, x:r])[0]
    if found is None:
        return None
    points = found.reshape(-1, 2, 2) + [x, y]
    sides = np.roll(q, -1, axis=0) - q
    length = np.linalg.norm(sides, axis=1)
    lines, widths = [], []
    for i, (u, v) in enumerate(sides / length[:, None]):
        along, across = np.moveaxis((points - q[i]) @ [[u, -v], [v, u]], 2, 0)
        span = np.ptp(along, axis=1)
        slope = ((across[:, 1] - across[:, 0]) * np.sign(along[:, 1] - along[:, 0])
                 / np.maximum(span, 1.e-6))
        mid = across.mean(1) - slope * (along.mean(1) - length[i]/2.)
        covered = np.minimum(along.max(1), length[i]) - np.maximum(along.min(1), 0.)
        good = (covered > .70*length[i]) & (np.abs(slope) < .055)
        if i:
            candidates = np.flatnonzero(good & (mid < -max(3., .04*w)) & (mid > -.125*w))
            if not len(candidates):
                return None
            best = candidates[np.argmin(abs(mid[candidates]))]
            widths.append(-mid[best])
        else:
            candidates = np.flatnonzero(good & (abs(mid) < 1.8))
            if not len(candidates):
                return None
            best = candidates[span[candidates].argmax()]
        lines.append(np.cross(*np.column_stack((points[best], [1., 1.]))))
    # 两根竖框和横框应为相近宽度。只有一根长反光线不能提供外沿。
    if max(widths) > 1.5*min(widths):
        return None
    vertices = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.min(np.abs(vertices[:, 2])) < 1.e-6:
        return None
    out = vertices[:, :2] / vertices[:, 2:]
    _check_quad(out, gray.shape, cfg.min_edge_px)
    return out


class RimReview:
    """原格和外沿的观测分开积累，两者都必须有本拍的双目实测。"""

    def __init__(self, camera, cfg):
        self.fit = GuidanceFit(camera, cfg)

    def add(self, image, peer, gray, other, uv, right_uv, obs, p, rot, fit, views):
        cfg = self.fit.cfg
        if (obs.get("angle") is None or "center" not in fit or len(views) < cfg.min_hits
                or views[-1].stamp - views[0].stamp + 1.e-9 < cfg.min_fit_span_s):
            return
        q = _rim(gray, uv, cfg)
        if q is None:
            return
        r = _rim(other, right_uv, cfg)
        if r is None:
            return
        dx, dy = (q-r).T
        if np.min(dx) < cfg.min_disp_px or np.max(abs(dy)) > min(1., cfg.max_y_px):
            return
        ds = match_window(image, peer, q, cfg, self.fit.camera)
        ds = [d if d is not None and abs(d-x) <= cfg.max_disp_residual_px else None
              for d, x in zip(ds, dx)]
        before = self.fit.views
        alt = self.fit.add(obs["t"], p, rot, q, ds, review_slant_deg=obs["angle"], review_peer=r)
        if "center" not in alt:
            return
        center, normal = np.asarray(fit["center"]), np.asarray(alt["normal"])
        gap = slant_gap_deg(rot.T @ (center-p), rot.T @ normal, obs["angle"])
        # 内外沿中心有半根横框的偏移。独立平面应同深，方向还需通过上下边复核。
        if (gap > 4. or abs((center - alt["center"]) @ normal) > cfg.max_center_sigma_m
                or (p-center) @ normal < cfg.position_min_m):
            self.fit.views = before
            return
        # 开扇可能离开固定外框。三维法向需与原格独立自由解一致，不能只检查左右斜角。
        agreement = np.dot(normal, fit["normal"])
        if (views[-1].peer_y is None or agreement < np.cos(np.radians(min(3., cfg.max_anchor_angle_deg)))
                or not alt["precise"] or fit["sigma_a"] <= cfg.max_normal_sigma_deg
                or fit["sigma_d"] > cfg.max_center_sigma_m or fit["parallax"] < cfg.min_parallax_deg):
            return
        # 只校正原内格四角沿面外的分量，原窗心、内格尺寸与原视差均不借用外框。
        corners = np.asarray(fit["corners_world_m"])
        correction = (corners - center) @ normal
        if np.max(abs(correction)) > cfg.max_center_sigma_m:
            return
        corrected = corners - correction[:, None]*normal
        # 外沿也须解释本拍内格左右图。原内格有精确方向时始终保留原解。
        _, _, f, cx, cy, baseline = self.fit.camera
        xyz = (corrected - p) @ rot
        if np.min(xyz[:, 2]) <= 0.:
            return
        reproj = xyz[:, :2] * f / xyz[:, 2:] + [cx, cy]
        disparity = f * baseline / xyz[:, 2]
        observed = (uv - right_uv)[:, 0]
        verified = np.isfinite(views[-1].peer_y) & (abs(disparity - observed) <= cfg.max_disp_residual_px)
        if (verified.sum() < 3 or np.max(np.linalg.norm(reproj - uv, axis=1)) > cfg.max_reprojection_px
                or np.nanmax(np.abs(disparity - views[-1].disp)) > cfg.max_disp_residual_px):
            return
        fit.update(normal=normal.tolist(), sigma_a=alt["sigma_a"], precise=True,
                   corners_world_m=corrected.tolist(),
                   hits=min(fit["hits"], alt["hits"]), parallax=min(fit["parallax"], alt["parallax"]))
        return dict(mode="frame_rim", status="accepted", frames=alt["hits"],
                    slant_gap_deg=gap, max_correction_m=float(np.max(abs(correction))))
