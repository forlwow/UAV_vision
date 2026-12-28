"""单格测量中断时的停车等待。与运动锁、传输时限和几何缓存独立。"""
from math import radians

import numpy as np

from .pose import _rotation_step


class ReviewWait:
    def __init__(self, cfg):
        self.cfg = cfg
        self.anchor = None
        self.enabled = False

    def observe(self, pose, distance):
        """只由同格双目实测更新，不能靠当前图预测、缺测或复核首票滚动续期。"""
        if not np.isfinite(distance) or distance <= self.cfg.safety_min_m:
            return
        self.anchor = (pose["t"], np.array(pose["p"]), np.array(pose["R"]), distance)
        self.enabled = True
        self.check(pose)

    def check(self, pose):
        """累计位移、姿态变化或低质量越界时撤掉额外等待，返回原处也不自行恢复。"""
        if not self.enabled:
            return
        stamp, position, rotation, distance = self.anchor
        self.enabled = bool(
            pose.get("pose_ok") and not pose.get("reset") and .75 <= pose.get("quality", 1.) <= 1.
            and stamp <= pose["t"] and np.linalg.norm(np.asarray(pose["p"]) - position) <= min(.30, .04 * distance)
            and _rotation_step(rotation, np.asarray(pose["R"])) <= radians(5.))

    def budget(self, stage, last_seen):
        cfg = self.cfg
        if stage == "DOCKED":
            return cfg.hover_recovery_s
        if not self.enabled or stage not in ("APPROACH", "PENDING"):
            return cfg.lost_timeout
        stamp, _, _, distance = self.anchor
        # 以最近可信双目为固定起点。附带身份包可以恢复常规时限，不能重置额外等待。
        extra = (cfg.far_review_s if distance >= 7. else
                 cfg.mid_review_s if distance >= 5. else cfg.near_review_s)
        return max(cfg.lost_timeout, min(extra, stamp + extra - last_seen))
