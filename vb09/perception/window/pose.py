"""离线单窗用的曝光时刻配对。所有时间均为同一采集时钟上的秒。"""
from bisect import bisect_left
import math

import numpy as np


def checked_pose(value):
    """T_AB 将 B 系坐标变到 A 系。不对坏矩阵做正交化或悄悄补零。"""
    try:
        pose = np.asarray(value, dtype=float)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("no_pose") from None
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0., 0., 0., 1.], atol=1e-8, rtol=0)):
        raise ValueError("no_pose")
    r = pose[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-5, rtol=0) or np.linalg.det(r) < 0:
        raise ValueError("bad_rotation")
    return pose


def _stamp(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("bad_timestamp")
    return value


def _rotation_step(first, second):
    diff = first.T @ second
    return math.acos(np.clip((np.trace(diff) - 1.) * .5, -1., 1.))


def _interpolate(a, b, alpha):
    # 短弧等角速插值。相邻样本的大转角由上游跳变检查拒绝。
    out = np.eye(4)
    r, s = a[:3, :3], b[:3, :3]
    theta = _rotation_step(r, s)
    rel = r.T @ s
    if math.pi - theta < 1e-5:
        raise ValueError("pose_jump")
    if theta > 1e-8:
        axis = (rel - rel.T) / (2. * math.sin(theta))
        phi = theta * alpha
        out[:3, :3] = r @ (np.eye(3) + math.sin(phi) * axis + (1. - math.cos(phi)) * axis @ axis)
    else:
        out[:3, :3] = r
    out[:3, 3] = (1. - alpha) * a[:3, 3] + alpha * b[:3, 3]
    return out


class ExposurePoses:
    """按顺序消费同一段已录制机体位姿。只可插值，不做最近邻、外推或跨重置拼接。"""

    def __init__(self, samples, T_BC, cfg):
        if not isinstance(samples, list) or not samples or not all(isinstance(s, dict) for s in samples):
            raise ValueError("missing_pose_samples")
        self.cfg, self.samples = cfg, samples
        self.T_BC = checked_pose(T_BC).copy()
        if np.linalg.norm(self.T_BC[:3, 3]) > cfg.max_lever_arm_m:
            raise ValueError("bad_camera_offset")
        self.T_BC.setflags(write=False)
        self.times = [_stamp(s.get("t")) for s in samples]
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("non_monotonic_pose")
        self.world = samples[0].get("world_id")
        if not isinstance(self.world, str) or not self.world.strip():
            raise ValueError("missing_world_id")
        self.px4 = any({"px4_m", "px4_reset_id", "px4_valid"}.intersection(s) for s in samples)
        self.reference = None
        self.index = -1
        self.last_right = self.last_left = self.last_process = None

    def _consume(self, i):
        cfg, row = self.cfg, self.samples[i]
        if row.get("valid") is not True:
            raise ValueError("pose_invalid")
        if row.get("world_id") != self.world:
            raise ValueError("world_changed")
        for key in (("reset_id", "px4_reset_id") if self.px4 else ("reset_id",)):
            value = row.get(key)
            if type(value) is not int or value < 0 or value != self.samples[0][key]:
                raise ValueError("pose_reset")
        pose = checked_pose(row.get("T_WB"))
        position = pose[:3, 3]
        if i:
            dt = self.times[i] - self.times[i-1]
            if dt > cfg.max_pose_gap_s + 1e-9:
                raise ValueError("pose_gap")
            speed = float(np.linalg.norm(position - self.previous[:3, 3])) / dt
            turn = math.degrees(_rotation_step(self.previous[:3, :3], pose[:3, :3])) / dt
            if speed > cfg.max_pose_speed_mps or turn > cfg.max_pose_rate_dps:
                raise ValueError("pose_jump")
        else:
            speed = None
        diff = None
        if self.px4:
            local = np.asarray(row.get("px4_m"), float)
            if row.get("px4_valid") is not True or local.shape != (3,) or not np.isfinite(local).all():
                raise ValueError("px4_invalid")
            # 两路同轴、同采样时刻，允许初始原点不同，比较从首样本起的累计位移。
            if self.reference is None:
                self.reference = position - local
            diff = float(np.linalg.norm(position - local - self.reference))
            if diff > cfg.max_odom_delta_m:
                raise ValueError("odometry_disagreement")
        self.previous = pose.copy()
        self.speed, self.diff = speed, diff
        self.index = i

    def at(self, t_cap, *, t_right, t_process=None):
        """返回原始左目 T_WC 及配对诊断。无同钟处理时间时数据年龄保持未知。"""
        t = _stamp(t_cap)
        right = _stamp(t_right)
        cfg = self.cfg
        if abs(right-t) > cfg.max_sync_s + 1e-9:
            raise ValueError("stereo_unsynced")
        if self.last_right is not None and right <= self.last_right:
            raise ValueError("non_monotonic_right")
        if self.last_left is not None and t <= self.last_left:
            raise ValueError("non_monotonic_capture")
        hi = bisect_left(self.times, t)
        end = bisect_left(self.times, max(t, right))
        if end == len(self.times) or min(t, right) < self.times[0]:
            raise ValueError("pose_unbracketed")
        lo = hi if self.times[hi] == t else hi - 1
        # 连续检查两次曝光之间的所有传感器样本，包括没有与图像直接配对的重置。
        # 左右曝光之间的一次重置同样使整对失效。不能拿右目的位姿代替左目位姿。
        r_hi = bisect_left(self.times, right)
        r_lo = r_hi if self.times[r_hi] == right else r_hi - 1
        start = min(lo, r_lo, self.index + 1)
        for i in range(self.index+1, end+1):
            self._consume(i)
        gap = self.times[hi] - self.times[lo]
        nearest = min(t - self.times[lo], self.times[hi] - t)
        if nearest > cfg.max_sync_s + 1e-9:
            raise ValueError("pose_unsynced")
        queue = None
        if t_process is not None:
            if (_stamp(t_process) + 1e-9 < self.times[end]
                    or (self.last_process is not None and t_process < self.last_process)):
                raise ValueError("clock_mismatch")
            queue = max(0., t_process-t)
            if queue > cfg.lost_timeout:
                raise ValueError("queued_too_long")
            self.last_process = t_process
        self.last_left, self.last_right = t, right
        pose = checked_pose(self.samples[hi]["T_WB"])
        if hi != lo:
            pose = _interpolate(checked_pose(self.samples[lo]["T_WB"]), pose, (t-self.times[lo])/gap)
        heights = [self.samples[i].get("height_valid") for i in range(start, end+1)]
        return pose @ self.T_BC, dict(
            world_id=self.world, reset_id=self.samples[hi]["reset_id"],
            stereo_skew_ms=(right-t)*1000., nearest_pose_ms=nearest*1000., bracket_ms=gap*1000.,
            queue_ms=queue*1000. if queue is not None else None,
            height_valid=None if all(h is None for h in heights) else all(h is True for h in heights),
            odom_delta_m=self.diff, speed_mps=self.speed)
