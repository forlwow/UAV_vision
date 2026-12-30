# -*- coding: utf-8 -*-
"""
vb09/flight/devices.py —— 飞机的输入输出: 遥测汇聚 (Telemetry) / 设定点 (SetpointState) / 终端键盘 (KeyReader)
===============================================================================
2026-11-01 由 telemetry.py / setpoint.py / keys.py 合并 (代码原样; 这三个都在 2026-10-30 从 stage12_gate.py 原样搬出)。
共享状态是 F.名字 (vb09/flight/ctx.py), 参数是 C.名字。
  Telemetry      mavros / 外部视觉 回调的数据 (位姿、速度、状态、电池 …) + 四元数小函数 yaw_from_quat / rpy_deg_from_quat / tilt_deg_from_quat
  SetpointState  三种发布模式 (速度 / 定高 / 轨迹) 和 PositionTarget 组包
  KeyReader      cbreak 读键盘, EOF = SSH 断连; _flush_stdin
"""
from collections import deque
import errno
import math
import os
import sys
import threading
import time

import rospy
from mavros_msgs.msg import PositionTarget

from vb09.common import geom
from vb09.flight import config as C
from vb09.flight.ctx import F
from vb09.flight.height_policy import Estimate, VisualHeight
from vb09.flight.localization import VinsProvider


# =============================================================================

# ==============================   Telemetry   ================================
# =============================================================================
class _HeightWindow:
    """仅在同一连续段内按测距时间插值。由 Telemetry 的锁保护。"""

    def __init__(self):
        self.samples = deque(maxlen=64)
        self.epoch = 0

    def add(self, stamp, z, received, *, vision=False):
        valid = (z is not None and math.isfinite(z) and 0. < stamp < math.inf
                 and -.05 <= received - stamp <= .35)
        if self.samples:
            last, height, recv = self.samples[-1]
            dt = stamp - last
            continuous = valid and 0. < dt <= .35 and 0. <= received - recv <= .35
            if continuous and vision:
                # 低频视觉源 在持续爬升时相邻位移本来就大。用前两帧速度预测，
                # 保留原有残差窗口，不用当前可疑跳变本身估计速度。
                predicted = 0.
                if len(self.samples) >= 2:
                    before, previous_z, _ = self.samples[-2]
                    predicted = (height - previous_z) * dt / (last - before)
                continuous = min(abs(z - height), abs(z - height - predicted)) <= .10 + .8 * dt
            if not continuous:
                self.samples.clear()
                self.epoch += 1
        if valid:
            self.samples.append((stamp, z, received))

    def at(self, stamp):
        if not self.samples or stamp is None or not self.samples[0][0] <= stamp <= self.samples[-1][0]:
            return None
        right_t, right_z, _ = self.samples[-1]
        for t, z, _ in reversed(self.samples):
            if t == stamp:
                return z
            if t < stamp:
                return z + (right_z - z) * (stamp - t) / (right_t - t)
            right_t, right_z = t, z
        return None


def _ekf_flags(status):
    return (status.attitude_status_flag, status.velocity_horiz_status_flag,
            status.velocity_vert_status_flag, status.pos_vert_abs_status_flag,
            status.pos_horiz_rel_status_flag or status.pos_horiz_abs_status_flag,
            not status.const_pos_mode_status_flag)


class Telemetry:
    """mavros/外部视觉 遥测汇聚。所有 setter 由 ROS 回调线程调用，必须极快。"""

    def __init__(self):
        self.state = None
        self._state_received = None
        self._connected_since = None
        self.pose = None
        self.pose_time = None
        self.pose_stamp_prev = None
        self._safety_attitude = None
        self._local_heights = _HeightWindow()
        self._vision_heights = _HeightWindow()
        self.velocity = None
        self.velocity_time = None
        self.battery = None
        self.actuator = None
        self.target_local = None

        # 诊断
        self.localization = VinsProvider()
        self._visual_source_epoch = None
        self.visual_odom = None
        self.visual_odom_time = None
        self._visual_height = None
        self._visual_epoch = 0
        self.estimator_status = None
        self.estimator_time = None
        self.extended_state = None
        self._extended_state_received = None

        self._z_filt = None
        self._yaw = 0.0
        self._lock = threading.Lock()

        # 跳变锁存"自上次读取以来的最大值": monitor 20Hz 采样 30Hz 的 pose,
        # 覆盖式写入会漏掉三分之一的帧。
        self._jump_max = 0.0
        self.last_jump = 0.0          # 兼容字段: 最近一帧的瞬时值
        self.stamp_backward_count = 0
        self.height_reset_count = 0

    def set_state(self, m):
        with self._lock:
            now = time.monotonic()
            if m.connected and self._connected_since is None:
                self._connected_since = now
            elif not m.connected:
                self._connected_since = None
                self._extended_state_received = None
            if self.localization.strict:
                self.localization.guard.ground_status("mode", m, (m.connected, m.mode, m.armed))
            self.state = m
            self._state_received = now

    def set_pose(self, m):
        with self._lock:
            prev = self.pose
            prev_stamp = self.pose_stamp_prev
            now = rospy.Time.now()
            if self.localization.strict:
                p, q = m.pose.position, m.pose.orientation
                values = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
                q_valid = .98 <= math.hypot(*values[3:]) <= 1.02
                stamp = m.header.stamp
                # 位置跳变会锁存降落，但不能扣住上一帧倾角或阻止新姿态触发保护。
                if (q_valid and stamp.to_sec() > 0 and -.05 <= (now - stamp).to_sec() <= .35
                        and (prev is None or m.header.frame_id == prev.header.frame_id)
                        and (self._safety_attitude is None or stamp > self._safety_attitude[0])):
                    self._safety_attitude = (stamp, tilt_deg_from_quat(q), time.monotonic())
                valid = q_valid and all(map(math.isfinite, values[:3]))
                if not self.localization.guard.feed("位姿", m, now, values, valid, self.localization.checked):
                    return
            self.pose = m
            self.pose_time = now

            if prev_stamp is not None and m.header.stamp < prev_stamp:
                self.stamp_backward_count += 1
                self.height_reset_count += 1
            self.pose_stamp_prev = m.header.stamp

            z = m.pose.position.z
            self._local_heights.add(m.header.stamp.to_sec(), z, self.pose_time.to_sec())
            if self._z_filt is None:
                self._z_filt = z
            else:
                self._z_filt = (C.Z_FILTER_ALPHA * z
                                + (1.0 - C.Z_FILTER_ALPHA) * self._z_filt)

            self._yaw = yaw_from_quat(m.pose.orientation)

            if prev is not None:
                dx = m.pose.position.x - prev.pose.position.x
                dy = m.pose.position.y - prev.pose.position.y
                dz = z - prev.pose.position.z
                j = math.sqrt(dx * dx + dy * dy + dz * dz)
                dt = (m.header.stamp - prev_stamp).to_sec()
                vel = self.velocity
                if (0 <= dt <= 0.4 and vel is not None
                        and abs((m.header.stamp - vel.header.stamp).to_sec()) <= 0.35):
                    v = vel.twist.linear
                    if (abs(dz - v.z * dt) > 0.18 + 0.5 * dt or
                            math.hypot(dx - v.x * dt, dy - v.y * dt) > 0.35 + dt):
                        self.height_reset_count += 1
                        if self.localization.strict and self.localization.checked:
                            guard = self.localization.guard
                            guard.fault = guard.fault or "PX4 位移与速度不符，疑似局部坐标重置"
            else:
                j = 0.0
            self.last_jump = j
            if j > self._jump_max:
                self._jump_max = j

    def safety_samples(self, now, pose):
        """倾角独立取新鲜姿态。围栏仅采纳同时通过定位检查的坐标。"""
        with self._lock:
            sample = self._safety_attitude
            if sample is not None:
                stamp, tilt, received = sample
                if (time.monotonic() - received <= C.POSE_STALE_SEC
                        and -.05 <= (now - stamp).to_sec() <= .35):
                    return tilt, stamp, stamp if pose.header.stamp == stamp else None
            return None, None, None

    def take_jump_max(self):
        """读取并清零。monitor 用，保证不漏帧。"""
        with self._lock:
            j = self._jump_max
            self._jump_max = 0.0
            return j

    def set_velocity(self, m):
        with self._lock:
            now = rospy.Time.now()
            if self.localization.strict:
                v = m.twist.linear
                values = (v.x, v.y, v.z)
                if not self.localization.guard.feed("速度", m, now, values, all(map(math.isfinite, values)),
                                                    self.localization.checked):
                    return
            self.velocity = m
            self.velocity_time = now

    def set_battery(self, m):
        with self._lock:
            self.battery = m

    def set_actuator(self, m):
        with self._lock:
            self.actuator = m

    def set_target_local(self, m):
        with self._lock:
            self.target_local = m

    def takeoff_sample(self, stamp):
        with self._lock:
            visual = (self._vision_heights.at(stamp)
                      if self.localization.raw_required and not self.localization.fault else None)
            return (self._local_heights.at(stamp), visual,
                    (self._local_heights.epoch, self._vision_heights.epoch))

    def set_visual_odom(self, m, epoch=0):
        """仅由所选源投递原始观测。高度统一向上，严禁用融合位姿续心跳。"""
        if not self.localization.raw_required:
            return
        now = rospy.Time.now()
        received = now.to_sec()
        z = None
        if (getattr(m.header, "frame_id", "").lstrip("/") == self.localization.frame and hasattr(m, "pose")
                and not self.localization.sample_issue(m, now, C.VISION_LOST_LAND_S)):
            z = m.pose.pose.position.z
        with self._lock:
            if self._visual_source_epoch is not None and epoch != self._visual_source_epoch:
                self._vision_heights.samples.clear()
                self._vision_heights.epoch += 1
                self._visual_epoch += 1
                self._visual_height = None
            self._visual_source_epoch = epoch
            self._vision_heights.add(m.header.stamp.to_sec(), z, received, vision=True)
            self.visual_odom = m
            self._record_visual_height(m.header.stamp.to_sec(), z, now)
            self.visual_odom_time = now

    # 旧离线回放仍用这个入口。实飞只订阅所选源。
    set_vins_odom = set_visual_odom

    def _record_visual_height(self, stamp, z, now):
        # 复核用的原始 Z 必须来自连续的视觉世界系。异常只撤销这份证据，
        # 不修改原有的导航新鲜度、PX4 估计状态和坐标重置计数。
        previous = self._visual_height
        age = C.LaserRecovery.VISUAL_AGE_S
        if (z is None or not math.isfinite(z) or not 0 < stamp < math.inf
                or not -.05 <= now.to_sec() - stamp <= age):
            self._visual_height = None
            self._visual_epoch += 1
            return
        if previous is not None:
            dt = stamp - previous.stamp_s
            if (not 0 < dt <= age or not 0 <= (now - self.visual_odom_time).to_sec() <= age
                    or abs(z - previous.z) > .10 + .8 * dt):
                self._visual_epoch += 1
        self._visual_height = VisualHeight(stamp, z, self._visual_epoch)

    def set_estimator_status(self, m):
        with self._lock:
            now = rospy.Time.now()
            if self.localization.strict:
                flags = _ekf_flags(m) + (not getattr(m, "accel_error_status_flag", False),)
                if not self.localization.guard.feed("EKF", m, now, flags, all(flags), self.localization.checked):
                    return
            self.estimator_status = m
            self.estimator_time = now

    def _height_estimate_locked(self, now):
        pose, vel, status = self.pose, self.velocity, self.estimator_status
        p = pose.pose.position if pose is not None else None
        v = vel.twist.linear if vel is not None else None
        position = (p.x, p.y, p.z) if p is not None else (0.0,) * 3
        velocity = (v.x, v.y, v.z) if v is not None else (0.0,) * 3
        q = pose.pose.orientation if pose is not None else None
        tilt = tilt_deg_from_quat(q) if q is not None else 180.0
        fresh = (self.pose_time, self.velocity_time, self.estimator_time,
                 pose.header.stamp if pose is not None else None,
                 vel.header.stamp if vel is not None else None)
        valid = (
            all(t is not None and t.to_sec() > 0 and -0.05 <= (now - t).to_sec() <= max_age
                for t, max_age in zip(fresh, (0.35, 0.35, 2.0, 0.35, 0.35)))
            and bool(status and all(_ekf_flags(status)))
            and all(math.isfinite(n) for n in (*position, *velocity, self._yaw, tilt))
        )
        if self.localization.strict and self.localization.checked and self.localization.guard.issue():
            valid = False
        visual = self._visual_height if self.localization.raw_required and not self.localization.fault else None
        if visual is not None and not (
                -.05 <= now.to_sec() - visual.stamp_s <= C.LaserRecovery.VISUAL_AGE_S
                and -.05 <= (now - self.visual_odom_time).to_sec() <= C.LaserRecovery.VISUAL_AGE_S):
            visual = None
        return Estimate(position, velocity, self._yaw, tilt, valid, self.height_reset_count, visual)

    def height_estimate(self, now):
        """汇合 MAVROS 估计状态、局部位姿与 ENU 速度。"""
        with self._lock:
            return self._height_estimate_locked(now)

    def _visual_issue_locked(self, now, max_age):
        provider = self.localization
        if provider.fault:
            return provider.fault
        if not provider.raw_required:
            return ""
        if self.visual_odom_time is None or self.visual_odom_time.to_sec() <= 0:
            return provider.reason
        age = (now - self.visual_odom_time).to_sec()
        if not -.05 <= age <= max_age:
            return f"{provider.label} 里程计接收时间异常（年龄 {age:.2f} s，上限 {max_age:g} s）"
        return provider.sample_issue(self.visual_odom, now, max_age)

    def navigation_estimate(self, now, max_visual_age=None, *, max_vins_age=None):
        """同锁汇合 PX4 控制估计与原始视觉状态。兼容旧回放的 max_vins_age 参数。"""
        if max_visual_age is None:
            max_visual_age = C.VISION_LOST_LAND_S if max_vins_age is None else max_vins_age
        with self._lock:
            est = self._height_estimate_locked(now)
            if not est.valid or self._visual_issue_locked(now, max_visual_age):
                return None
            return est

    def localization_status(self, now):
        """网页和日志只读快照。缺测年龄、缺失的视觉高度证据不填默认值。"""
        with self._lock:
            est = self._height_estimate_locked(now)
            issue = self._visual_issue_locked(now, C.VISION_LOST_LAND_S)
            provider = self.localization
            raw = provider.raw_required
            received = self.visual_odom_time if raw else None
            stamp = self.visual_odom.header.stamp if raw and self.visual_odom is not None else None
            fault = provider.fault or (provider.guard.fault if provider.strict else "")
            return dict(source=provider.name, label=provider.label,
                        mav_odom_lp=provider.lp, preflight_checked=provider.checked,
                        valid=est.valid and not issue, px4_valid=est.valid, visual_valid=raw and not issue,
                        age_s=(now - received).to_sec() if received is not None else None,
                        stamp_age_s=(now - stamp).to_sec() if stamp is not None and stamp.to_sec() > 0 else None,
                        epoch=est.visual.epoch if est.visual is not None else None,
                        reset_count=est.reset_count, fault=fault,
                        reason=fault or issue or ("" if est.valid else "PX4 局部位姿、速度或 EKF 状态无效"))

    def diagnose_estimate(self, now, max_visual_age=None, *, max_vins_age=None):
        """返回定位/高度估计当前失效的具体条目列表，便于终端与预检定位根因。"""
        issues = []
        with self._lock:
            pose, vel, status = self.pose, self.velocity, self.estimator_status
            checks = (
                ("局部位姿接收时间", self.pose_time, 0.35),
                ("局部速度接收时间", self.velocity_time, 0.35),
                ("EKF 状态接收时间", self.estimator_time, 2.0),
                ("局部位姿时间戳", pose.header.stamp if pose is not None else None, 0.35),
                ("局部速度时间戳", vel.header.stamp if vel is not None else None, 0.35),
            )
            for label, stamp, max_age in checks:
                if stamp is None or stamp.to_sec() <= 0:
                    issues.append(f"{label}缺失")
                else:
                    age = (now - stamp).to_sec()
                    if age > max_age:
                        issues.append(f"{label}已老化 {age:.2f} s（上限 {max_age:g} s）")
                    elif age < -0.05:
                        issues.append(f"{label}超前当前时钟 {-age:.2f} s")
            if self.localization.strict and self.localization.checked:
                fault = self.localization.guard.issue()
                if fault:
                    issues.append(fault)
            if status is None:
                issues.append("未收到 /mavros/estimator_status")
            else:
                bad_flags = []
                if not status.attitude_status_flag:
                    bad_flags.append("attitude=False")
                if not status.velocity_horiz_status_flag:
                    bad_flags.append("vel_horiz=False")
                if not status.velocity_vert_status_flag:
                    bad_flags.append("vel_vert=False")
                if not status.pos_vert_abs_status_flag:
                    bad_flags.append("pos_vert_abs=False")
                if not (status.pos_horiz_rel_status_flag or status.pos_horiz_abs_status_flag):
                    bad_flags.append("pos_horiz=False")
                if status.const_pos_mode_status_flag:
                    bad_flags.append("const_pos_mode=True")
                if bad_flags:
                    issues.append("EKF 标志位异常（" + ", ".join(bad_flags) + "）")
            if max_visual_age is None:
                max_visual_age = max_vins_age
            if max_visual_age is not None:
                issue = self._visual_issue_locked(now, max_visual_age)
                if issue:
                    issues.append(issue)
        return issues

    def set_extended_state(self, m):
        with self._lock:
            if self.localization.strict:
                self.localization.guard.ground_status("landed", m, m.landed_state)
            self.extended_state = m
            self._extended_state_received = time.monotonic()

    def fcu_status(self, *, after=None, preflight=False):
        """返回当前链接上的新鲜模式与着陆状态，过期或未收到时返回未知。"""
        with self._lock:
            now = time.monotonic()
            if (preflight and self.localization.strict
                    and not self.localization.guard.ground_fresh(rospy.Time.now().to_sec())):
                return None, None
            if (self._connected_since is None or now - self._state_received > 3.0
                    or (after is not None and (self._state_received <= after
                                               or self._connected_since > after))):
                return None, None
            t = self._extended_state_received
            landed = (self.extended_state.landed_state if t is not None
                      and t >= self._connected_since and now - t <= 3.0
                      and (after is None or t > after) else None)
            return self.state, landed

    def z_filtered(self):
        with self._lock:
            return self._z_filt

    def yaw_measured(self):
        with self._lock:
            return self._yaw

    def xy(self):
        """当前 xy，没有 pose 时回落到 origin。"""
        with self._lock:
            if self.pose is None:
                return F.INITIAL_X, F.INITIAL_Y
            p = self.pose.pose.position
            return p.x, p.y

    def snap(self):
        with self._lock:
            return (self.state, self.pose, self.pose_time, self.velocity,
                    self.battery, self.actuator, self.target_local,
                    self._z_filt)

    def snap_visual(self):
        with self._lock:
            if not self.localization.raw_required:
                return None, None
            return self.visual_odom, self.visual_odom_time

    snap_vins = snap_visual

    def snap_ekf(self):
        with self._lock:
            return self.estimator_status, self.extended_state


# =============================================================================
# ===============================   Helpers   =================================
# =============================================================================
# 四元数 / 角度小函数: 2026-10-30 起公式在 vb09/common/geom.py (和监控、地面共用), 这里只是按 msg 取分量
def yaw_from_quat(q):
    return geom.yaw_from_quat(q.x, q.y, q.z, q.w)


wrap_pi = geom.wrap_pi
clamp = geom.clamp


def rpy_deg_from_quat(q):
    r, p, y = geom.rpy_from_quat(q.x, q.y, q.z, q.w, eps=1e-6)
    return math.degrees(r), math.degrees(p), math.degrees(y)


def tilt_deg_from_quat(q):
    return math.degrees(geom.tilt_from_quat(q.x, q.y, q.z, q.w, eps=1e-6))


# =============================================================================
# ==============================   Setpoint   =================================
# =============================================================================
class SetpointState:
    """
    三种发布模式:
      MODE_VELOCITY  vx/vy/vz + yaw_rate       (仅 prime 阶段用)
      MODE_ZHOLD     (px, py, pz) 位置目标 + (vx, vy) 速度前馈 + 绝对 yaw
      MODE_TRAJ      冲刺轨迹: 每次发布时按 (现在 − t0) 采样 位置 + 速度 + 加速度 (xyz)
                     —— 采样在发布线程里做 (SP_PUB_HZ), 不受状态机循环节奏影响

    ZHOLD 的 z 通道由 vz_ff 决定:
      vz_ff is None → 置 IGNORE_VZ, 纯位置 z
      vz_ff 是数    → 下发垂直速度前馈 (摆位时用)
    """
    MODE_VELOCITY = 0
    MODE_ZHOLD = 1
    MODE_TRAJ = 2
    MODE_NAMES = {MODE_VELOCITY: "VEL", MODE_ZHOLD: "ZHOLD", MODE_TRAJ: "TRAJ"}

    def __init__(self):
        self._lock = threading.Lock()
        self.mode = self.MODE_VELOCITY
        self.vx = self.vy = self.vz = 0.0
        self.px = self.py = self.pz = 0.0
        self.ax = self.ay = self.az = 0.0
        self.yaw = 0.0
        self.yaw_rate = 0.0
        self.vz_ff = None
        self.laser_ref = None
        self.sampler = None           # MODE_TRAJ: f(t) → ((px,py,pz), (vx,vy,vz), (ax,ay,az))
        self.t0 = 0.0
        self.acc_ff = True

    def set_traj_mode(self, sampler, t0, yaw, acc_ff=True):
        with self._lock:
            self.mode = self.MODE_TRAJ
            self.sampler, self.t0, self.yaw, self.acc_ff = sampler, t0, yaw, bool(acc_ff)
            self._sample(rospy.Time.now().to_sec())

    def _sample(self, now):
        (self.px, self.py, self.pz), (self.vx, self.vy, self.vz), (self.ax, self.ay, self.az) = \
            self.sampler(now - self.t0)

    def mode_name(self):
        with self._lock:
            return self.MODE_NAMES.get(self.mode, "?")

    def snapshot(self):
        """(mode, p, v, a, yaw) —— 日志/遥测用。MODE_TRAJ 时是最近一次发布时采的样。"""
        with self._lock:
            return (self.mode, (self.px, self.py, self.pz), (self.vx, self.vy, self.vz),
                    (self.ax, self.ay, self.az), self.yaw)

    def set_velocity_mode(self, vx, vy, vz, yaw_rate=0.0):
        with self._lock:
            self.mode = self.MODE_VELOCITY
            self.vx, self.vy, self.vz = vx, vy, vz
            self.yaw_rate = yaw_rate

    def set_zhold_mode(self, x_target, y_target, z_target, yaw,
                       vx_ff=0.0, vy_ff=0.0, vz_ff=None, *, laser_ref=None):
        with self._lock:
            self.mode = self.MODE_ZHOLD
            self.px, self.py, self.pz = x_target, y_target, z_target
            self.vx, self.vy = vx_ff, vy_ff
            self.vz = vz_ff if vz_ff is not None else 0.0
            self.ax = self.ay = self.az = 0.0
            self.vz_ff = vz_ff
            self.laser_ref = laser_ref
            self.yaw = yaw
            self.sampler = None

    def z_setpoint(self):
        """给 z 残差突降检测器用。MODE_VELOCITY 期间返回 None。"""
        with self._lock:
            return self.pz if self.mode in (self.MODE_ZHOLD, self.MODE_TRAJ) else None

    def build_msg(self, with_mode=False, *, with_reference=False):
        with self._lock:
            msg = PositionTarget()
            msg.header.stamp = rospy.Time.now()
            msg.header.frame_id = "map"
            msg.coordinate_frame = PositionTarget.FRAME_LOCAL_NED
            if self.mode == self.MODE_VELOCITY:
                msg.type_mask = (
                    PositionTarget.IGNORE_PX
                    | PositionTarget.IGNORE_PY
                    | PositionTarget.IGNORE_PZ
                    | PositionTarget.IGNORE_AFX
                    | PositionTarget.IGNORE_AFY
                    | PositionTarget.IGNORE_AFZ
                    | PositionTarget.IGNORE_YAW
                )
                msg.velocity.x = self.vx
                msg.velocity.y = self.vy
                msg.velocity.z = self.vz
                msg.yaw_rate = self.yaw_rate
            elif self.mode == self.MODE_TRAJ:
                self._sample(msg.header.stamp.to_sec())
                msg.type_mask = PositionTarget.IGNORE_YAW_RATE
                if not self.acc_ff:
                    msg.type_mask |= (PositionTarget.IGNORE_AFX | PositionTarget.IGNORE_AFY
                                      | PositionTarget.IGNORE_AFZ)
                msg.position.x, msg.position.y, msg.position.z = self.px, self.py, self.pz
                msg.velocity.x, msg.velocity.y, msg.velocity.z = self.vx, self.vy, self.vz
                msg.acceleration_or_force.x = self.ax
                msg.acceleration_or_force.y = self.ay
                msg.acceleration_or_force.z = self.az
                msg.yaw = self.yaw
            else:
                msg.type_mask = (
                    PositionTarget.IGNORE_AFX
                    | PositionTarget.IGNORE_AFY
                    | PositionTarget.IGNORE_AFZ
                    | PositionTarget.IGNORE_YAW_RATE
                )
                if self.vz_ff is None:
                    msg.type_mask |= PositionTarget.IGNORE_VZ        # 纯位置 (默认)
                else:
                    msg.velocity.z = self.vz_ff                      # 垂直速度前馈
                msg.position.x = self.px
                msg.position.y = self.py
                msg.position.z = self.pz
                msg.velocity.x = self.vx
                msg.velocity.y = self.vy
                msg.yaw = self.yaw
            if with_reference:
                ref = self.laser_ref if self.mode == self.MODE_ZHOLD and self.vz_ff is None else None
                return msg, self.MODE_NAMES.get(self.mode, "?"), ref
            return (msg, self.MODE_NAMES.get(self.mode, "?")) if with_mode else msg


def height_velocity_msg(requested, anchor, vz):
    """固定 XY 和 yaw，仅用 ENU Z 速度。PX4 接收前由 MAVROS 转 NED。"""
    msg = PositionTarget()
    msg.header = requested.header
    msg.coordinate_frame = requested.coordinate_frame
    msg.type_mask = (PositionTarget.IGNORE_PZ | PositionTarget.IGNORE_VX | PositionTarget.IGNORE_VY |
                     PositionTarget.IGNORE_AFX | PositionTarget.IGNORE_AFY | PositionTarget.IGNORE_AFZ |
                     PositionTarget.IGNORE_YAW_RATE)
    msg.position.x, msg.position.y, msg.yaw = anchor
    msg.velocity.z = vz
    return msg


# =============================================================================
# ============================   键盘输入处理   ===============================
# =============================================================================
class KeyReader:
    """
    cbreak 模式读键盘。两条要点:

    1) 每轮读空缓冲区, 方向键只保留最后一个。终端按键重复约 30-40 字符/秒,
       和 30Hz 控制环基本持平; 每轮只读 1 字节的话一次调度打嗝就开始积压,
       松开 W 之后飞机还会按 W 飞几秒, dead-man 也永远不触发。

    2) SSH 断连后 read(1) 返回**空串**而不是抛异常 → 识别为 EOF，调用方请求降落。
    """

    MOVE_KEYS = ('w', 's', 'a', 'd', 'r', 'f', 'q', 'e', ' ')
    REVIEW_LINE_MAX = 16

    def __init__(self, *, preserve_pending=False):
        import termios
        import tty
        import select
        self._termios = termios
        self._tty = tty
        self._select = select
        self._preserve_pending = preserve_pending
        self.fd = sys.stdin.fileno()
        self._old = None
        self._review_line = None
        self._esc_state = 0
        self._pending_controls = set()

    def __enter__(self):
        self._old = self._termios.tcgetattr(self.fd)
        if self._preserve_pending:
            # 飞行中换阶段时保留刚到达的 L / X，丢弃旧的移动和授权键。
            self._tty.setcbreak(self.fd, self._termios.TCSANOW)
        else:
            self._tty.setcbreak(self.fd)
        self.drain()
        F.keyboard_active = True
        return self

    def __exit__(self, *exc):
        F.keyboard_active = False
        try:
            self._termios.tcsetattr(self.fd, self._termios.TCSADRAIN, self._old)
        except Exception as e:
            rospy.logwarn(f"[key] 恢复 tty 失败: {e}")
        return False

    def drain(self):
        # 手动恢复也会清空旧的授权和移动键，不能同时丢掉紧急请求。
        while True:
            _, flags, _, n = self.poll()
            self._pending_controls = flags & {"x", "l"} if self._preserve_pending else set()
            if n <= 256:
                break

    def begin_review(self):
        # 提示前积压的整行和半行都不能授权。安全键留到下一次任务轮询处理。
        self._review_line = ""
        self._esc_state = 0
        while True:
            _, flags, _, n = self.poll()
            self._pending_controls = flags & {"x", "l", "m"}
            if n <= 256:
                break
        self._review_line = ""
        self._esc_state = 0

    def end_review(self):
        self._review_line = None
        self._esc_state = 0

    def _review_key(self, key, flags):
        # 吞掉方向键等 ANSI 转义序列 (\x1b[A 等)，避免污染确认输入缓冲
        if self._esc_state == 1:
            self._esc_state = 2 if key in ("[", "o") else 0
            return
        if self._esc_state == 2:
            if key.isalpha() or key == "~":
                self._esc_state = 0
            return
        if key == "\x1b":
            self._esc_state = 1
            return
        if key in ("x", "l", "m"):
            flags.add(key)
            self._review_line = ""
        elif key in ("\r", "\n"):
            # 超长行不能把截断后的前缀（例如 y 加空格）当成有效确认。
            line = ("输入过长" if len(self._review_line) > self.REVIEW_LINE_MAX
                    else " ".join(self._review_line.split()))
            if line:
                # 同一轮读到多条非空回复时，集合会吞掉 y + yes 之类的重复确认。
                if any(flag.startswith("review_") for flag in flags):
                    flags.add("review_conflict")
                word, _, tail = line.partition(" ")
                if line in ("y", "yes"):
                    flags.add("review_yes")
                elif line in ("n", "no"):
                    flags.add("review_no")
                elif word in ("y", "yes") and tail.isdigit():
                    flags.add(f"review_yes:{int(tail)}")
                else:
                    flags.add(f"review_invalid:{line}")
            self._review_line = ""
        elif len(self._review_line) > self.REVIEW_LINE_MAX:
            return  # 已超长，丢弃至回车，仍响应上面的控制键
        elif key in ("\x7f", "\b"):
            self._review_line = self._review_line[:-1]
        elif " " <= key <= "~":
            self._review_line += key

    def poll(self):
        """
        读空缓冲区。返回 (move_key, flags, eof, n_read)
          move_key: 本批里最后一个方向/悬停键，没有则 None
          flags:    集合，含本批出现过的 'x' / 'l' / 'j' / 't' / 'g' / 'm' / 'y' / 'n' / 'c' / 'v' / '1'–'5' (选点)
          eof:      stdin 已关闭 (SSH 断连)
        """
        move = None
        flags, self._pending_controls = self._pending_controls, set()
        eof = False
        n = 0
        while self._select.select([self.fd], [], [], 0.0)[0]:
            try:
                ch = os.read(self.fd, 1)
            except OSError as exc:
                # 伪终端挂断也可能报告 EIO，此时与读到空串一样处理。
                eof = exc.errno in (errno.EIO, errno.EBADF)
                break
            if not ch:
                eof = True
                break
            n += 1
            k = ch.decode("latin-1").lower()
            if self._review_line is not None:
                self._review_key(k, flags)
            elif k in self.MOVE_KEYS:
                move = k
            elif F.window and k in "p,./":
                # 独立于 move，自动重复键不能覆盖同批人工接管，也不能触发近端移动。
                if k != "p":
                    flags.difference_update(",./")  # 同批切向只保留最后一个，避免逐个回放
                flags.add(k)
            elif F.window and k in ("k", "\r", "\n"):
                if k == "k" and "enter" in flags:
                    flags.add("invalid_order")
                flags.add("k" if k == "k" else "enter")
            elif k in ('x', 'l', 'j', 't', 'g', 'm', 'y', 'n', 'c', 'v', '1', '2', '3', '4', '5'):    # 数字 = 选点 (2026-11-08)
                flags.add(k)
            if n > 256:          # 极端积压，别把这一轮卡死
                break
        return move, flags, eof, n


def _flush_stdin():
    """丢掉终端里积压的按键, 免得之前误按的回车直接把确认提示答掉。"""
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass
