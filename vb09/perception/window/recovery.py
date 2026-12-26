"""纯定位的短时复核与同窗重建。旧锚仅用于拒绝冲突，永不补作新观测。"""
from copy import deepcopy

import numpy as np

from .tracker import _patches


class WindowRecovery:
    def __init__(self, cfg):
        self.cfg = cfg
        self.serial = 0  # 同一会话内跨人工重选递增。
        self.reset()

    def reset(self):
        self.anchor = self.image = None
        self.verified_t = self.verified_wall = None
        self.misses = 0
        self.rebuilding = False
        self.event, self.elapsed = None, 0.
        self.min_ncc = None

    def snapshot(self, positioned):
        return dict(anchor_id=self.serial if positioned else None,
                    missed_frames=self.misses, elapsed_s=self.elapsed,
                    rebuilding=self.rebuilding, event=self.event, min_ncc=self.min_ncc)

    def check_time(self, t):
        """等待与重建共用一个期限，连续缺测或重新开始积累都不续期。"""
        if self.misses:
            self.elapsed = t - self.verified_t
            if self.elapsed > self.cfg.reacquire_s + 1e-9:
                raise ValueError("reacquire_timeout")

    def miss(self, t):
        self.event = self.min_ncc = None
        self.misses += 1
        self.check_time(t)

    def check_measurement(self, camera, R1, pose, q, disparities):
        """少于三个角时也不能忽略已知冲突。重建时先独立核验原窗，再另起联合求解。"""
        cfg, a = self.cfg, self.anchor
        _, _, f, cx, cy, baseline = camera
        xyz = (np.asarray(a["corners_world_m"]) - pose[:3, 3]) @ (pose[:3, :3] @ R1.T)
        if np.any(xyz[:, 2] <= 0):
            raise ValueError("wrong_side")
        uv = xyz[:, :2] * (f / xyz[:, 2:]) + [cx, cy]
        if np.linalg.norm(uv - q, axis=1).max() > cfg.max_reprojection_px:
            raise ValueError("anchor_projection_changed")
        for d, z in zip(disparities, xyz[:, 2]):
            if d is not None and not abs(d - f * baseline / z) <= cfg.max_disp_residual_px:
                raise ValueError("anchor_disparity_changed")

    def check_appearance(self, current):
        """新旧角点均来自图像。纹理太弱时等下一张，显著冲突时要求人工重选。"""
        previous = _patches(*self.image)
        try:
            observed = _patches(*current)
        except ValueError:  # 当前角点缺乏对比度，不得计入新轨迹。
            self.min_ncc = None
            return False
        self.min_ncc = float(np.sum(previous * observed, axis=1).min())
        if not self.min_ncc >= self.cfg.reacquire_min_ncc:
            raise ValueError("appearance_changed")
        return True

    def record(self, position, image, wall):
        """只更新通过复核的参考图。短暂缺测沿用原编号，独立重建产生新编号。"""
        self.event = None
        if not position["ready"]:
            return
        a = position["anchor"]
        if self.rebuilding:
            shift = np.linalg.norm(np.subtract(a["center_world_m"], self.anchor["center_world_m"]))
            dot = np.dot(a["normal_world"], self.anchor["normal_world"])
            if (shift > self.cfg.max_anchor_shift_m
                    or dot < np.cos(np.radians(self.cfg.max_anchor_angle_deg))):
                raise ValueError("reacquire_conflict")
            self.event = "rebuilt"
        elif self.misses:
            self.event = "reconfirmed"
        else:
            self.elapsed, self.min_ncc = 0., None
        if self.anchor is None or self.rebuilding:
            self.serial += 1
            self.anchor = deepcopy(a)
        position["anchor_id"] = self.serial
        self.image = image
        self.verified_t, self.verified_wall = position["t_cap"], wall
        self.misses, self.rebuilding = 0, False
