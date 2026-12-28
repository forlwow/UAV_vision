"""选定单格的窗棂方向及短格的同框外沿复核。不能改变窗心和身份。"""
import numpy as np

from .guidance_fit import GuidanceFit, _DOWN, _stereo_review, slant_gap_deg
from .rim_edges import bar_candidates, measure_bars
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


def _opposite_disparities(views, camera, cfg, edge, original, revised):
    """仅看没有改向的对边。被复核的棂上，两目交点可能同时偏到倒角。"""
    a, b = dict(left=(1, 2), right=(0, 3), top=(3, 2), bottom=(0, 1))[edge]
    paired = [v for v in views if v.peer_dx is not None and np.isfinite(v.peer_dx[[a, b]]).all()]
    if len(paired) < cfg.min_hits or paired[-1].stamp-paired[0].stamp + 1.e-9 < cfg.min_fit_span_s:
        return False
    measured = np.array([[v.disp[b]-v.disp[a], v.peer_dx[b]-v.peer_dx[a]] for v in paired])

    def error(corners):
        z = np.array([(corners[[a, b]]-v.origin) @ v.rotation[:, 2] for v in paired])
        disp = camera[2]*camera[5]/z
        return abs(measured - (disp[:, 1:]-disp[:, :1]))

    gain = error(original)-error(revised)
    # 真实倾斜、开扇等反证不能被重力抵消。横棂还要有独立的水平视差梯度支持。
    if edge in ("top", "bottom"):
        return np.min(np.mean(gain > 0., axis=0)) >= 2./3.
    return np.max(np.mean(gain < 0., axis=0)) < 2./3.


def _bar_review(views, camera, cfg, fit, slant, p, rot):
    """原法向偏弱时按主要不确定方向复算。只给粗引导，原窗位仍可否决制动。"""
    if (fit.get("coarse_only") or fit.get("precise") or fit["sigma_a"] <= cfg.max_normal_sigma_deg
            or not views[-1].bar_edges or "sigma_pitch" not in fit):
        return None
    center, normal = np.asarray(fit["center"]), np.asarray(fit["normal"])
    gap = slant_gap_deg((center-p) @ rot, normal @ rot, slant)
    vertical = fit["sigma_pitch"] >= fit["sigma_yaw"]
    pitch = abs(np.degrees(np.arcsin(np.clip(normal[1], -1., 1.))))
    if ((p-center) @ normal <= cfg.safety_min_m or abs(normal[1]) > .35 or not gap <= 8.
            or (vertical and pitch <= max(3., 2.*fit["sigma_pitch"])) or (not vertical and gap < 2.)):
        return None
    choices = list(bar_candidates(views, cfg, vertical=vertical))
    if len(choices) != 1:
        return None
    revised, evidence = choices[0]
    alt, review = _stereo_review(revised, camera, cfg, slant, views[-1].peer_dx, False)
    direction = _DOWN @ alt["normal_world"]
    angle = float(np.degrees(np.arccos(np.clip(direction @ normal, -1., 1.))))
    new_gap = slant_gap_deg((center-p) @ rot, direction @ rot, slant)
    if (angle > min(15., 5.*fit["sigma_a"]) or (p-center) @ direction <= cfg.safety_min_m
            or np.linalg.norm(_DOWN @ alt["center_world_m"]-center) > min(cfg.max_center_sigma_m, cfg.max_anchor_shift_m)
            or new_gap > 4. or (not vertical and new_gap > gap-1.)
            or (vertical and abs(direction[1]) > .5*abs(normal[1]))
            or not _opposite_disparities(views, camera, cfg, evidence["edge"],
                                         np.asarray(fit["corners_world_m"]) @ _DOWN,
                                         np.asarray(alt["corners_world_m"]))):
        return None
    review.update(evidence, mode="bar_direction", free_normal=normal.tolist(),
                  free_angle_deg=angle, free_slant_gap_deg=gap, slant_gap_deg=new_gap,
                  free_sigma_deg=fit["sigma_a"], candidate_sigma_deg=alt["normal_sigma_deg"])
    # 历史、窗心、原始四角及视差都不动，不能用同一棂的相关样本增加精锁权重。
    fit.update(normal=direction.tolist(), guard_plane=[center.tolist(), normal.tolist()],
               coarse_only=True, precise=False, parallax=min(fit["parallax"], alt["parallax_deg"]),
               sigma_d=max(fit["sigma_d"], alt["center_sigma_m"]),
               sigma_a=max(fit["sigma_a"], alt["normal_sigma_deg"]),
               sigma_yaw=max(fit["sigma_yaw"], alt["yaw_sigma_deg"]),
               sigma_pitch=max(fit["sigma_pitch"], alt["pitch_sigma_deg"]))
    fit.pop("recheck_eligible", None)
    return review


class RimReview:
    """原格和外沿的观测分开积累，两者都必须有本拍的双目实测。"""

    def __init__(self, camera, cfg):
        self.fit = GuidanceFit(camera, cfg)

    def add(self, image, peer, gray, other, uv, right_uv, obs, p, rot, fit, views):
        cfg = self.fit.cfg
        if (views and views[-1].stamp == obs["t"] and not fit.get("precise")
                and obs.get("angle") is not None):
            views[-1].bar_edges = measure_bars(views[-1], right_uv, gray, other, self.fit.camera, cfg)
        if (obs.get("angle") is None or "center" not in fit or len(views) < cfg.min_hits
                or views[-1].stamp != obs["t"]
                or views[-1].stamp - views[0].stamp + 1.e-9 < cfg.min_fit_span_s):
            return
        try:
            review = _bar_review(views, self.fit.camera, cfg, fit, obs["angle"], p, rot)
        except (ValueError, np.linalg.LinAlgError):
            review = None
        if review is not None:
            return review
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
        if (fit.get("coarse_only") or views[-1].peer_y is None
                or agreement < np.cos(np.radians(min(3., cfg.max_anchor_angle_deg)))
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
                   sigma_pitch=alt["sigma_pitch"], sigma_yaw=alt["sigma_yaw"],
                   corners_world_m=corrected.tolist(),
                   hits=min(fit["hits"], alt["hits"]), parallax=min(fit["parallax"], alt["parallax"]))
        return dict(mode="frame_rim", status="accepted", frames=alt["hits"],
                    slant_gap_deg=gap, max_correction_m=float(np.max(abs(correction))))
