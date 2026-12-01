# -*- coding: utf-8 -*-
"""将 ROS 测距和 MAVROS 姿态消息接到离地观测。"""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from vb09.perception.ground_clearance import GroundClearance, GroundClearanceConfig


@dataclass(frozen=True)
class GroundClearanceInput:
    snapshot: Callable
    control_limits: Optional[Tuple[float, float]]

    def __call__(self):
        return self.snapshot()


def start_ground_clearance(ros):
    """按任务节点的私有配置订阅消息，返回只读快照函数。"""
    params = ros.get_param('~ground_clearance', {})
    if not isinstance(params, dict):
        raise ValueError('~ground_clearance 必须是参数字典')
    settings = dict(params)
    enabled = settings.pop('enabled', False)
    if type(enabled) is not bool:
        raise ValueError('ground_clearance.enabled 必须是布尔值')
    if not enabled:
        return None

    range_topic = settings.pop('range_topic', '/vb09/tfmini_plus/range')
    attitude_topic = settings.pop('attitude_topic', '/mavros/imu/data')
    range_frame_id = settings.pop('range_frame_id', 'tfmini_plus_down')
    control_limits = settings.pop('control_limits_m', None)
    if control_limits is not None:
        if (not isinstance(control_limits, (list, tuple)) or len(control_limits) != 2
                or not all(type(v) in (int, float) for v in control_limits)
                or not 0 <= control_limits[0] < control_limits[1] < float('inf')):
            raise ValueError('ground_clearance.control_limits_m 必须是装机验证过的 [最低, 最高] 净空')
        control_limits = tuple(control_limits)
    for name, value in (('range_topic', range_topic), ('attitude_topic', attitude_topic),
                        ('range_frame_id', range_frame_id)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'ground_clearance.{name} 必须是非空字符串')
    observer = GroundClearance(GroundClearanceConfig(**settings))

    from sensor_msgs.msg import Imu, Range

    def on_range(msg):
        reason = None
        if msg.header.frame_id != range_frame_id:
            reason = 'range_frame_mismatch'
        elif not 0 <= msg.min_range <= msg.range <= msg.max_range < float('inf'):
            reason = 'invalid_range'
        observer.add_range(msg.header.stamp.to_sec(), msg.range, reason)

    def on_attitude(msg):
        q = msg.orientation
        orientation = None if msg.orientation_covariance[0] == -1 else (q.x, q.y, q.z, q.w)
        observer.add_attitude(msg.header.stamp.to_sec(), orientation)

    attitude_sub = ros.Subscriber(attitude_topic, Imu, on_attitude, queue_size=1)
    try:
        ros.Subscriber(range_topic, Range, on_range, queue_size=1)
    except Exception:
        attitude_sub.unregister()
        raise

    ros.loginfo(f'离地观测已启用，测距 {range_topic}，姿态 {attitude_topic}')

    def snapshot():
        return observer.snapshot(ros.Time.now().to_sec())

    return GroundClearanceInput(snapshot, control_limits)
