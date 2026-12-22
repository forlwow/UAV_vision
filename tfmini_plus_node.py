# -*- coding: utf-8 -*-
"""在 ROS 中发布 TFmini Plus 测距与诊断。"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from vb09.perception.tfmini_plus import DEFAULT_BAUD, DEFAULT_LIMITS, TFminiPlusLimits
from vb09.perception.tfmini_plus_reader import TFminiPlusReader


@dataclass(frozen=True)
class NodeConfig:
    serial_device: str
    mode: str = 'observe'
    baud: int = DEFAULT_BAUD
    min_distance_cm: int = DEFAULT_LIMITS.min_distance_cm
    max_distance_cm: int = DEFAULT_LIMITS.max_distance_cm
    min_strength: int = DEFAULT_LIMITS.min_strength
    poll_hz: float = 100.0
    publish_hz: float = 30.0
    diagnostics_hz: float = 1.0
    max_sample_age_s: float = 0.15
    reconnect_interval_s: float = 1.0
    range_topic: str = '/vb09/tfmini_plus/range'
    diagnostics_topic: str = '/diagnostics'
    mavros_topic: str = '/mavros/distance_sensor/tfmini_plus_sub'
    frame_id: str = 'tfmini_plus_down'
    field_of_view_rad: float = math.radians(3.6)

    def __post_init__(self):
        if self.mode not in ('observe', 'forward'):
            raise ValueError('mode 必须是 observe 或 forward')
        for name in ('serial_device', 'range_topic', 'diagnostics_topic', 'mavros_topic', 'frame_id'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} 必须是非空字符串')
        if type(self.baud) is not int or self.baud <= 0:
            raise ValueError('baud 必须是正整数')
        for name in ('poll_hz', 'publish_hz', 'diagnostics_hz', 'max_sample_age_s',
                     'reconnect_interval_s', 'field_of_view_rad'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value < float('inf'):
                raise ValueError(f'{name} 必须是大于 0 的有限数值')
        if self.publish_hz > self.poll_hz or self.diagnostics_hz > self.poll_hz:
            raise ValueError('发布和诊断频率不得高于轮询频率')
        if self.max_sample_age_s <= 1 / self.poll_hz:
            raise ValueError('max_sample_age_s 必须大于一个轮询周期')
        if self.field_of_view_rad > math.pi:
            raise ValueError('field_of_view_rad 不得大于 π')
        for name in ('min_distance_cm', 'max_distance_cm', 'min_strength'):
            if type(getattr(self, name)) is not int:
                raise ValueError(f'{name} 必须是整数')
        TFminiPlusLimits(self.min_distance_cm, self.max_distance_cm, self.min_strength)

    @property
    def limits(self):
        return TFminiPlusLimits(self.min_distance_cm, self.max_distance_cm, self.min_strength)

    @classmethod
    def load(cls, path):
        with path.open(encoding='utf-8') as source:
            values = json.load(source)
        if not isinstance(values, dict):
            raise ValueError('配置文件根节点必须是 JSON 对象')
        return cls(**values)


def open_serial(config, serial):
    return serial.Serial(config.serial_device, config.baud, bytesize=serial.EIGHTBITS,
                         parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE, timeout=0,
                         exclusive=True if os.name == 'posix' else None)


class RangeNode:
    def __init__(self, ros, config, reader, *, clock=time.monotonic):
        from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
        from sensor_msgs.msg import Range

        self._ros = ros
        self._config = config
        self._reader = reader
        self._clock = clock
        self._range_type = Range
        self._diagnostic_type = DiagnosticArray
        self._status_type = DiagnosticStatus
        self._key_value = KeyValue
        self._levels = {'ok': DiagnosticStatus.OK, 'disconnected': DiagnosticStatus.ERROR,
                        'stale': DiagnosticStatus.STALE, 'waiting': DiagnosticStatus.STALE}
        topics = [ros.resolve_name(topic) for topic in
                  (config.range_topic, config.diagnostics_topic, config.mavros_topic)]
        if len(set(topics)) != len(topics):
            raise ValueError('测距、诊断和 MAVROS 转发话题必须各不相同')

        self._range = ros.Publisher(config.range_topic, Range, queue_size=1, tcp_nodelay=True)
        self._diagnostics = ros.Publisher(config.diagnostics_topic, DiagnosticArray, queue_size=1)
        self._forward = None
        if config.mode == 'forward':
            self._forward = ros.Publisher(config.mavros_topic, Range, queue_size=1, tcp_nodelay=True)
        self._sample_stamp = None
        self._next_output = self._next_diagnostic = clock()

    def step(self):
        if self._reader.poll() is not None:
            self._sample_stamp = self._ros.Time.now()
        now = self._clock()
        if now >= self._next_output:
            period = 1 / self._config.publish_hz
            self._next_output += period
            if self._next_output <= now:
                self._next_output = now + period
            reading = self._reader.take_latest()
            if reading is not None:
                self._publish_range(reading)
        if now >= self._next_diagnostic:
            self._next_diagnostic = now + 1 / self._config.diagnostics_hz
            self._publish_diagnostics(self._reader.health())

    def _publish_range(self, reading):
        config = self._config
        msg = self._range_type()
        msg.header.stamp = self._sample_stamp
        msg.header.frame_id = config.frame_id
        msg.radiation_type = self._range_type.INFRARED
        msg.field_of_view = config.field_of_view_rad
        msg.min_range = config.min_distance_cm / 100.0
        msg.max_range = config.max_distance_cm / 100.0
        msg.range = reading.sample.distance_m
        self._range.publish(msg)
        if self._forward is not None:
            self._forward.publish(msg)

    def _publish_diagnostics(self, health):
        values = {'mode': self._config.mode, 'frames': health.frames,
                  'valid_frames': health.valid_frames, 'checksum_errors': health.checksum_errors,
                  'discarded_backlogs': health.discarded_backlogs}
        # 可选字段（2026-12-22，issue #39）：逐帧累计的 weak_signal / saturated / out_of_range。
        # 只在这份 health 带这些计数时才写；旧的 health / 旧节点没有这几项，读的人应按「可选」处理
        # （缺 = 不知道，不是 0）。
        for name in ('weak_signal_frames', 'saturated_frames', 'out_of_range_frames'):
            value = getattr(health, name, None)
            if value is not None:
                values[name] = value
        if health.latest is not None:
            sample = health.latest.sample
            values.update(raw_distance_cm=sample.distance_cm, strength=sample.strength,
                          temperature_c=sample.temperature_c, age_s=f'{health.age_s:.3f}')
        if health.last_error:
            values['serial_error'] = health.last_error

        status = self._status_type()
        status.name = self._ros.get_name()
        status.hardware_id = self._config.serial_device
        status.level = self._levels.get(health.state, self._status_type.WARN)
        status.message = health.state
        status.values = [self._key_value(key=key, value=str(value)) for key, value in values.items()]
        msg = self._diagnostic_type()
        msg.header.stamp = self._ros.Time.now()
        msg.status = [status]
        self._diagnostics.publish(msg)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--config', required=True, type=Path, help='TFmini Plus 节点 JSON 配置')
    cli.add_argument('--check-config', action='store_true', help='检查 JSON 配置并退出')
    args, remaps = cli.parse_known_args()
    try:
        config = NodeConfig.load(args.config)
        if args.check_config:
            if remaps:
                cli.error('无法识别的参数 ' + ' '.join(remaps))
            print(json.dumps(asdict(config), ensure_ascii=False, indent=2))
            return 0
        import rospy
        import serial  # 提前检查依赖，串口连接故障由 reader 处理

        unknown = rospy.myargv(argv=[sys.argv[0]] + remaps)[1:]
        if unknown:
            cli.error('无法识别的参数 ' + ' '.join(unknown))
        rospy.init_node('tfmini_plus')
        reader = TFminiPlusReader(lambda: open_serial(config, serial), limits=config.limits,
                                 max_sample_age_s=config.max_sample_age_s,
                                 reconnect_interval_s=config.reconnect_interval_s)
        try:
            node = RangeNode(rospy, config, reader)
            rospy.loginfo('TFmini Plus %s', json.dumps(asdict(config), ensure_ascii=False))
            period = 1 / config.poll_hz
            while not rospy.is_shutdown():
                next_poll = time.monotonic() + period
                node.step()
                time.sleep(max(0.0, next_poll - time.monotonic()))
        finally:
            reader.close()
    except (ImportError, OSError, TypeError, ValueError) as exc:
        cli.exit(2, f'TFmini Plus 启动失败 | {exc}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
