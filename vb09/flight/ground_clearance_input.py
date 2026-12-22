# -*- coding: utf-8 -*-
"""将 ROS 测距和 MAVROS 姿态消息接到离地观测。"""

import math
import time
from dataclasses import dataclass, replace
from typing import Callable, Optional, Tuple

from vb09.flight import tfmini_diag
from vb09.flight.height_config import TakeoffBootstrap
from vb09.perception.ground_clearance import GroundClearance, GroundClearanceConfig, range_in_window_m
from vb09.perception.tfmini_plus import HARDWARE_MIN_DISTANCE_CM


@dataclass(frozen=True)
class BootstrapInput:
    config: TakeoffBootstrap
    snapshot: Callable
    primary_ready: Callable


@dataclass(frozen=True)
class GroundClearanceInput:
    snapshot: Callable
    control_limits: Optional[Tuple[float, float]]
    ground_slant_limits: Optional[Tuple[float, float]] = None
    reliable_slant_min: float = HARDWARE_MIN_DISTANCE_CM / 100
    bootstrap: Optional[BootstrapInput] = None

    def __call__(self):
        return self.snapshot()


def _limits(value, name):
    if value is None:
        return None
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not all(type(v) in (int, float) for v in value)
            or not 0 <= value[0] < value[1] < float('inf')):
        raise ValueError(f'{name} 须为装机实测的 [最低, 最高] 米')
    return tuple(value)


def _name(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'ground_clearance.{field} 须为非空字符串')
    return value


def ground_clearance_control_limits(params):
    """从启用的装机配置中读取可信净空范围。"""
    if not isinstance(params, dict):
        raise ValueError('~ground_clearance 必须是参数字典')
    enabled = params.get('enabled', False)
    if type(enabled) is not bool:
        raise ValueError('ground_clearance.enabled 必须是布尔值')
    if enabled:
        return _limits(params.get('control_limits_m'), 'ground_clearance.control_limits_m')
    return None


def ground_clearance_envelope(params):
    """解析装机净空完整包络（控制量程、静置斜距范围、近端可靠下限），供网页与预检共用。"""
    control_limits = ground_clearance_control_limits(params)
    enabled = bool(params.get('enabled', False))
    ground_slant = None
    reliable_slant = HARDWARE_MIN_DISTANCE_CM / 100
    if enabled:
        ground_slant = _limits(params.get('ground_slant_limits_m'), 'ground_clearance.ground_slant_limits_m')
        raw_min = params.get('reliable_slant_min_m', reliable_slant)
        if type(raw_min) not in (int, float) or not reliable_slant <= raw_min < float('inf'):
            raise ValueError(f'ground_clearance.reliable_slant_min_m 须至少为 TFmini Plus 近端下限 ({reliable_slant:.2f} m)')
        reliable_slant = float(raw_min)
    return {
        'enabled': enabled,
        'control_limits': control_limits,
        'ground_slant_limits': ground_slant,
        'reliable_slant_min': reliable_slant,
    }


def start_ground_clearance(ros):
    """按任务节点的私有配置订阅消息，返回只读快照函数。"""
    params = ros.get_param('~ground_clearance', {})
    control_limits = ground_clearance_control_limits(params)
    settings = dict(params)
    enabled = settings.pop('enabled', False)
    if not enabled:
        return None

    range_topic = _name(settings.pop('range_topic', '/vb09/tfmini_plus/range'), 'range_topic')
    attitude_topic = _name(settings.pop('attitude_topic', '/mavros/imu/data'), 'attitude_topic')
    range_frame_id = _name(settings.pop('range_frame_id', 'tfmini_plus_down'), 'range_frame_id')
    # TFmini 诊断（节点 1 Hz 发布）→ flight 目录 tfmini_diag.jsonl（2026-12-21，issue #39）
    diagnostics_topic = _name(settings.pop('diagnostics_topic', '/diagnostics'), 'diagnostics_topic')
    tfmini_node = _name(settings.pop('tfmini_node', '/tfmini_plus'), 'tfmini_node')
    settings.pop('control_limits_m', None)
    ground_slant = _limits(settings.pop('ground_slant_limits_m', None), 'ground_clearance.ground_slant_limits_m')
    minimum = HARDWARE_MIN_DISTANCE_CM / 100
    reliable_slant = settings.pop('reliable_slant_min_m', minimum)
    if type(reliable_slant) not in (int, float) or not minimum <= reliable_slant < float('inf'):
        raise ValueError(f'ground_clearance.reliable_slant_min_m 须至少为 TFmini Plus 近端下限 ({minimum:.2f} m)')
    bootstrap_settings = settings.pop('bootstrap', None)
    observer = GroundClearance(GroundClearanceConfig(**settings))

    from sensor_msgs.msg import Imu, Range
    from diagnostic_msgs.msg import DiagnosticArray

    def on_tfmini_diagnostics(msg):
        """TFmini 节点的 /diagnostics（1 Hz）→ tfmini_diag.jsonl；解析/写日志失败都不影响飞行。"""
        try:
            now = ros.Time.now().to_sec()
        except Exception:
            now = time.time()
        stamp = None
        try:
            stamp = msg.header.stamp.to_sec()
        except Exception:
            pass
        try:
            for status in getattr(msg, 'status', None) or ():
                if getattr(status, 'name', None) != tfmini_node:
                    continue
                values = {}
                for pair in getattr(status, 'values', None) or ():
                    key = getattr(pair, 'key', None)
                    if key is not None:
                        values[key] = getattr(pair, 'value', None)

                def _num(name, cast):
                    try:
                        return cast(values[name])
                    except Exception:
                        return None

                def _opt(name, cast):
                    # 节点侧可选字段（新节点才有：逐帧 weak_signal/saturated/out_of_range 计数）。
                    # 旧节点没有这个 key → 记 None，**不记 0**（缺 = 不知道）。
                    if name not in values:
                        return None
                    return _num(name, cast)

                tfmini_diag.diag({
                    't': round(float(now), 4),
                    'stamp': round(float(stamp), 4) if stamp is not None else None,
                    'status': getattr(status, 'message', None),
                    'raw_distance_cm': _num('raw_distance_cm', int),
                    'strength': _num('strength', int),
                    'age_s': _num('age_s', float),
                    'frames': _num('frames', int),
                    'valid_frames': _num('valid_frames', int),
                    'checksum_errors': _num('checksum_errors', int),
                    'discarded_backlogs': _num('discarded_backlogs', int),
                    'mode': values.get('mode'),
                    # 可选字段（节点侧 PR 才有）：缺失 → None
                    'weak_signal_frames': _opt('weak_signal_frames', int),
                    'saturated_frames': _opt('saturated_frames', int),
                    'out_of_range_frames': _opt('out_of_range_frames', int),
                })
                break
        except Exception:
            pass                       # 诊断记录失败不影响控制

    def range_callback(target, frame):
        def on_range(msg):
            reason = None
            if msg.header.frame_id != frame:
                reason = 'range_frame_mismatch'
            elif (not 0 <= msg.min_range <= msg.max_range < float('inf')
                  or not range_in_window_m(msg.range, msg.min_range, msg.max_range)):
                reason = 'invalid_range'
            target.add_range(msg.header.stamp.to_sec(), msg.range, reason)
        return on_range

    ref = bootstrap = None
    subscribers = [(range_topic, Range, range_callback(observer, range_frame_id)),
                   (diagnostics_topic, DiagnosticArray, on_tfmini_diagnostics)]
    if bootstrap_settings is not None:
        if not isinstance(bootstrap_settings, dict):
            raise ValueError('ground_clearance.bootstrap 须为参数字典')
        ref_settings = dict(bootstrap_settings)
        boot = TakeoffBootstrap(**ref_settings.pop('envelope', {}))
        ref_topic = _name(ref_settings.pop('range_topic', None), 'bootstrap.range_topic')
        ref_frame = _name(ref_settings.pop('range_frame_id', None), 'bootstrap.range_frame_id')
        if ros.resolve_name(ref_topic) == ros.resolve_name(range_topic) or ref_frame == range_frame_id:
            raise ValueError('起飞近距参考须使用独立测距话题及传感器坐标系')
        ref_limits = _limits(ref_settings.pop('control_limits_m', None), 'bootstrap.control_limits_m')
        if ref_limits is None or not ref_limits[0] < boot.max_clearance_m < ref_limits[1]:
            raise ValueError('近距参考的可靠量程须覆盖起飞接入包络')
        diagnostics_topic = _name(ref_settings.pop('diagnostics_topic', '/diagnostics'), 'bootstrap.diagnostics_topic')
        diagnostic_name = _name(ref_settings.pop('tfmini_node', '/tfmini_plus'), 'bootstrap.tfmini_node')
        ref = GroundClearance(GroundClearanceConfig(**ref_settings))

        # 诊断只证明主测距串口仍有帧，不能证明处在近端或已经离开盲区。
        from diagnostic_msgs.msg import DiagnosticArray
        last_frame = [None]

        def on_diagnostics(msg):
            for status in msg.status:
                if status.name != diagnostic_name:
                    continue
                values = {pair.key: pair.value for pair in status.values}
                try:
                    age = float(values['age_s'])
                    stamp = msg.header.stamp.to_sec()
                    fresh = 0 <= age <= 0.2 and stamp > 0
                    valid = (fresh and values.get('mode') == 'observe' and status.message in
                             ('ok', 'out_of_range', 'weak_signal', 'saturated'))
                except (KeyError, TypeError, ValueError):
                    valid = False
                last_frame[0] = (stamp, time.monotonic()) if valid else None

        def primary_ready():
            sample = last_frame[0]
            return (sample is not None and time.monotonic() - sample[1] <= 2.0
                    and -0.05 <= ros.Time.now().to_sec() - sample[0] <= 2.0)

        def reference():
            obs = ref.snapshot(ros.Time.now().to_sec())
            if obs.valid and not ref_limits[0] <= obs.clearance_m <= ref_limits[1]:
                return replace(obs, valid=False, reason='outside_calibrated_range')
            return obs

        bootstrap = BootstrapInput(boot, reference, primary_ready)
        subscribers.extend(((ref_topic, Range, range_callback(ref, ref_frame)),
                            (diagnostics_topic, DiagnosticArray, on_diagnostics)))

    def on_attitude(msg):
        q = msg.orientation
        orientation = None if msg.orientation_covariance[0] == -1 else (q.x, q.y, q.z, q.w)
        stamp = msg.header.stamp.to_sec()
        observer.add_attitude(stamp, orientation)
        if ref is not None:
            ref.add_attitude(stamp, orientation)

    registered = [ros.Subscriber(attitude_topic, Imu, on_attitude, queue_size=1)]
    try:
        for topic, message, callback in subscribers:
            registered.append(ros.Subscriber(topic, message, callback, queue_size=1))
    except Exception:
        for subscriber in registered:
            subscriber.unregister()
        raise

    ros.loginfo(f'离地观测已启用，测距 {range_topic}，姿态 {attitude_topic}')

    def snapshot():
        now = ros.Time.now().to_sec()
        obs = observer.snapshot(now)
        tfmini_diag.observe(now, obs)   # valid/reason 变化（20 Hz 采样，补 1 Hz 诊断的间隙）
        return obs

    return GroundClearanceInput(snapshot, control_limits, ground_slant, reliable_slant, bootstrap)
