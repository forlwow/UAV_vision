"""单窗近距盲段的离线试算，独立于默认 4 m 引导，不连接或控制设备。

只用于已知净空的竖直窗模拟。沿用 guidance 的左目光心、局部世界坐标和
偏航符号。进入盲段后不再接受目标观测，arrived 仅代表里程计估计到位。
无法靠同一套里程计排除共同漂移，也无法检测新增障碍物或真实玻璃面。
"""
from collections import deque
from dataclasses import dataclass
from math import cos, radians, sqrt

import numpy as np

from .guidance import _axes, _limit, _number, _vec, _wrap, _yaw


@dataclass
class _Pose:
    t: float
    dt: float
    stamp: float
    p: np.ndarray
    v: np.ndarray
    yaw: float
    source: tuple
    visual: object
    baro: object


def _pose(row):
    """仅提取本地位姿。visual 是下视里程计位置，可选，仅供一致性核对。"""
    if not isinstance(row, dict) or row.get("pose_ok") is not True:
        raise ValueError("invalid_pose")
    if row.get("reset"):
        raise ValueError("pose_reset")
    t, dt = _number(row.get("t")), _number(row.get("dt"))
    stamp = _number(row.get("pose_t", t))
    if (t is None or dt is None or stamp is None or not 0. < dt <= .25
            or not -.000001 <= t - stamp <= .12):
        raise ValueError("stale_pose")
    p, v = _vec(row.get("p")), _vec(row.get("v"))
    yaw = _number(row.get("yaw"))
    if p is None or v is None or yaw is None:
        raise ValueError("invalid_pose")
    quality = _number(row.get("quality", 1.))
    if quality is None or not .65 <= quality <= 1.:
        raise ValueError("low_quality")
    visual, baro = _vec(row.get("visual")), _number(row.get("baro"))
    if ("visual" in row and visual is None) or ("baro" in row and baro is None):
        raise ValueError("invalid_crosscheck")
    source = (row.get("world_id"), row.get("reset_id"))
    return _Pose(t, dt, stamp, p.copy(), v.copy(), yaw, source,
                 None if visual is None else visual.copy(), baro)


def _errors(center, normal, pose):
    delta = center - pose.p
    heading = _yaw(-normal)
    _, right = _axes(heading)
    return float(-delta @ normal), float(delta @ right), _wrap(heading - pose.yaw)


class BlindTerminal:
    """一条轨迹一个实例，必须显式指定仿真和目标距离。

    视觉阶段在有新观测时调用 observe(obs, cmd)。首次返回 True 后冻结
    窗位，只从下一帧起调用 step(pose)。一旦中止，后续调用始终返回零速。
    """

    def __init__(self, *, target_m, dry_run=False, switch_m=4.):
        if dry_run is not True:
            raise ValueError("dry_run_required")
        target, switch = _number(target_m), _number(switch_m)
        if (target is None or not 1. <= target <= 3. or switch is None
                or not 3.25 <= switch <= 4.5 or switch - target < .35):
            raise ValueError("invalid_distances")
        self.target, self.switch = target, switch
        self.max_time = 5. + 2.5 * (switch - target)
        self.active = self.aborted = False
        self.reason = "waiting_for_lock"
        self._last_capture = self._last_stamp = None
        self._samples = deque()
        self._start = self._prev = None
        self._path = 0.
        self._integral = np.zeros(3)
        self._settled = None

    @property
    def anchor(self):
        """返回 JSON 可记录的副本，外部不能借此修改冻结窗位。"""
        if not self.active:
            return None
        return dict(t=self._start.t, capture_t=self._last_capture, center=self._c.tolist(),
                    normal=self._n.tolist(), p=self._start.p.tolist(),
                    target_m=self.target, switch_m=self.switch, samples=len(self._samples))

    def _wait(self, reason, clear=True):
        self.reason = reason
        if clear:
            self._samples.clear()
        return False

    def observe(self, obs, cmd):
        """只积累 4 m 引导器当前帧新拟合。短暂 maintain 不能独立放行。

        obs 的 t、p、v、yaw 已补偿到当前时刻，capture_t 标记原图曝光。
        允许使用当前低视差拟合复核，前提是上游仍处于已锁定的精定位阶段。
        """
        if self.active:
            return False
        try:
            pose = _pose(obs)
        except ValueError as exc:
            return self._wait(str(exc))
        cap = _number(obs.get("capture_t", pose.t))
        if (cap is None or not -1.e-6 <= pose.t - cap <= .4 + 1.e-6
                or (self._last_capture is not None and cap <= self._last_capture)
                or (self._last_stamp is not None and pose.stamp <= self._last_stamp)):
            return self._wait("stale_observation")
        self._last_capture, self._last_stamp = cap, pose.stamp
        stage = cmd.get("stage") if isinstance(cmd, dict) else None
        if stage == "maintain":
            return self._wait("need_new_fit", clear=False)
        if stage not in ("refine", "arrived") or obs.get("seen") is not True:
            return self._wait("not_refining")
        c, n = _vec(obs.get("center")), _vec(obs.get("normal"), True)
        sd, sa = _number(obs.get("sigma_d"), -1.), _number(obs.get("sigma_a"), -1.)
        if (c is None or n is None or abs(n[1]) > .05 or _number(obs.get("hits"), 0) < 5
                or not 0. <= sd <= .05 or not 0. <= sa <= .9):
            return self._wait("weak_fit")
        distance, side, turn = _errors(c, n, pose)
        if (abs(distance - self.switch) > .09 or abs(side) > .10
                or abs(c[1] - pose.p[1]) > .10 or abs(turn) > 1.35
                or np.linalg.norm(pose.v) > .18):
            return self._wait("not_settled")
        if self._samples:
            prev, old_cap, old_c, old_n, _ = self._samples[-1]
            if (pose.source != prev.source or cap - old_cap > .65 or pose.t - prev.t > .85
                    or np.linalg.norm(c - old_c) > .10 or n @ old_n < cos(radians(1.5))):
                self._samples.clear()
        while self._samples and cap - self._samples[0][1] > 1.6:
            self._samples.popleft()
        verified = stage == "arrived" and cmd.get("arrived") is True
        # 既要有首次自报后的新证据，也要在一段时间内位置姿态都稳定。
        prior = any(sample[4] for sample in self._samples)
        self._samples.append((pose, cap, c.copy(), n.copy(), verified))
        if len(self._samples) < 4 or cap - self._samples[0][1] < .60 - 1.e-6 or not prior:
            return self._wait("confirming", clear=False)
        centers = np.array([s[2] for s in self._samples])
        normals = np.array([s[3] for s in self._samples])
        center = np.median(centers, axis=0)
        normal = _vec(normals.mean(axis=0), True)
        if (normal is None or np.max(np.linalg.norm(centers - center, axis=1)) > .065
                or np.min(normals @ normal) < cos(radians(1.))):
            return self._wait("unstable_anchor", clear=False)
        self._c, self._n = center, normal
        self._start = self._prev = pose
        self._required = tuple(k for k in ("quality", "pose_t", "visual", "baro") if k in obs)
        self.active = True
        self.reason = "locked"
        return True

    def _stop(self, reason):
        self.reason = reason
        self.aborted = self.active
        return dict(stage="blind_abort" if self.aborted else "blind_wait", reason=reason,
                    v=[0., 0., 0.], yaw_rate=0., arrived=False, estimate_only=True, d_m=None)

    def _check_motion(self, pose):
        prev, start = self._prev, self._start
        if pose.source != start.source:
            return "pose_reset"
        dt = pose.stamp - prev.stamp
        if (not 0. < dt <= .35 or not 0. < pose.t - prev.t <= .35
                or abs(pose.t - prev.t - pose.dt) > .08):
            return "pose_gap"
        if pose.t - start.t > self.max_time:
            return "timeout"
        if np.linalg.norm(pose.v) > .80:
            return "overspeed"
        dp = pose.p - prev.p
        step = (prev.v + pose.v) * (.5 * dt)
        if (np.linalg.norm(dp - step) > .06
                or abs(_wrap(pose.yaw - prev.yaw)) > 1. + 12.*dt):
            return "pose_jump"
        self._integral += step
        self._path += np.linalg.norm(dp)
        shift = pose.p - start.p
        if np.linalg.norm(shift - self._integral) > .14:
            return "velocity_conflict"
        if (np.linalg.norm(shift) > self.switch - self.target + .20
                or self._path > self.switch - self.target + .85):
            return "travel_limit"
        if (start.visual is not None
                and np.linalg.norm(pose.visual - start.visual - shift) > .14):
            return "odometry_conflict"
        if (start.baro is not None and abs(pose.baro - start.baro - shift[1]) > .30):
            return "barometer_conflict"
        return None

    def step(self, pose):
        """盲段只消费位姿。t 为仿真时钟，pose_t 可单独标记里程计样本时间。

        可选 quality 采用 0–1，world_id/reset_id 标记坐标原点和重置。
        每周期都应调用，断流时传 None 触发锁存停车，恢复需要新会话。
        """
        if not self.active or self.aborted:
            return self._stop(self.reason)
        try:
            now = _pose(pose)
        except ValueError as exc:
            return self._stop(str(exc))
        if any(k not in pose for k in self._required):
            return self._stop("missing_health")
        failure = self._check_motion(now)
        if failure:
            return self._stop(failure)
        self._prev = now
        d, side, turn = _errors(self._c, self._n, now)
        delta = self._c + self._n * self.target - now.p
        if abs(side) > .25 or abs(delta[1]) > .25 or abs(turn) > 6.:
            return self._stop("off_axis")
        # 预留测量和漂移余量，扣除更新周期、执行器响应与保守制动距离。
        # 这是模拟光心相对冻结面的边界，不覆盖未知窗框凸出和机身外廓。
        lag = now.dt + .26 + now.t - now.stamp
        brake = 1.2
        closing = max(0., float(-now.v @ self._n))
        margin = .11 + .005 * (now.t - self._start.t)
        room = d - (self.target - .30) - margin
        if room <= closing * lag + closing**2 / (2.*brake):
            return self._stop("braking_margin")
        speed_limit = brake * (sqrt(lag**2 + 2.*room / brake) - lag)
        err = d - self.target
        # 对逼近速度增加阻尼，避免执行器延迟使末段触发制动停车。
        approach = 1.25 * err + .32 * float(now.v @ self._n)
        forward = float(np.clip(approach, -.12, min(.48, speed_limit)))
        lateral = _limit(1.25 * (delta + self._n * err), .16)
        goal = _limit(lateral - self._n * forward, .48)
        velocity = _limit(now.v + _limit(goal - now.v, .95 * now.dt), .48)
        stable = (abs(err) <= .05 and abs(side) <= .08 and abs(delta[1]) <= .08
                  and abs(turn) <= .85 and np.linalg.norm(now.v) <= .16)
        if not stable:
            self._settled = None
        elif self._settled is None:
            self._settled = now.t
        arrived = self._settled is not None and now.t - self._settled >= .4 - 1.e-6
        self.reason = "odometry_only" if arrived else "tracking_anchor"
        return dict(stage="blind_hold" if arrived else "blind", reason=self.reason,
                    v=velocity.tolist(), yaw_rate=float(np.clip(1.6 * turn, -5., 5.)),
                    arrived=arrived, estimate_only=True, d_m=d)
