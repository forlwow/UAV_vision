# TFmini Plus 机载接入

测距节点复用台架的 UART 解析器，通过 ROS 话题提供数据。项目内置默认配置 [`config/tfmini_plus.json`](../config/tfmini_plus.json)（8 cm ~ 12 m）与离地观测配置 [`config/ground_clearance.yaml`](../config/ground_clearance.yaml)，一键启动 `scripts/start_all.sh` 默认拉起独立的 `tfmini_plus` 窗口并自动加载 `/flight_ctrl/ground_clearance`（可用 `--no-tfmini` 跳过）。默认使用 `observe` 模式。

## 配置和启动

机载机使用 ROS Noetic、`sensor_msgs`、`diagnostic_msgs` 和 Python 3 的 `pyserial`。将 TFmini Plus 配置为 UART 标准厘米帧，建议用一次已知距离的台架测量确认单位。直接按实机核对 [`config/tfmini_plus.json`](../config/tfmini_plus.json)（或复制 [示例配置](../config/tfmini_plus.example.json)），填写实际的 `serial_device`，Linux 上优先使用 `/dev/serial/by-id/` 下的稳定设备路径。`baud` 要与模块一致。配置文件在启动时读取，修改后重启节点生效。

```bash
# 检查项目内置配置
python3 tfmini_plus_node.py --config config/tfmini_plus.json --check-config

# 单独启动（默认读取 config/tfmini_plus.json 并加载 config/ground_clearance.yaml）；
# 或直接运行 bash scripts/start_all.sh 一键拉起全部服务（可用 --tfmini-config / --ground-clearance-config 覆盖）
bash scripts/start_tfmini_plus.sh

# 查询本地距离与诊断
rostopic hz /vb09/tfmini_plus/range
rostopic echo -n 1 /vb09/tfmini_plus/range
rostopic echo /diagnostics
rosparam get /flight_ctrl/ground_clearance
```

| 配置项 | 含义 |
| --- | --- |
| `mode` | `observe` 发布本地测距和诊断，`forward` 另外发布到 `mavros_topic`。 |
| `serial_device`, `baud` | 串口设备与波特率。节点以非阻塞 8N1 接收。 |
| `min_distance_cm`, `max_distance_cm`, `min_strength` | 有效距离窗口和置信门限。默认按设备规格，可按实测条件收紧。 |
| `poll_hz`, `publish_hz`, `diagnostics_hz` | 串口轮询、测距输出上限、诊断输出频率。 |
| `max_sample_age_s`, `reconnect_interval_s` | 主机收样后的最大有效期和串口故障后再次连接的间隔，单位为秒。 |
| `range_topic`, `diagnostics_topic`, `mavros_topic` | 本地测距、诊断与转发目的话题。 |
| `frame_id`, `field_of_view_rad` | `Range` 消息的传感器坐标系和光束视场，视场单位为弧度。 |

## 主程序订阅

- `/vb09/tfmini_plus/range` 的类型为 `sensor_msgs/Range`，`range` 是沿光束测到的斜距，单位为米。`header.stamp` 是节点收帧时的 ROS 时间。任务代码可以订阅该话题用于监控和记录，按自身需求检查时间戳和持续断流。
- `/diagnostics` 的类型为 `diagnostic_msgs/DiagnosticArray`，状态项名称为节点的 ROS 名称。记录最新通过校验帧的原始距离、强度、芯片温度、样本年龄和累计收帧统计。无设备或串口故障时提供错误信息。
  - **可选字段（2026-12-22，issue #39）**：`weak_signal_frames`、`saturated_frames`、`out_of_range_frames` —— 在串口读帧处按**每批里的每一帧**的 `status` 累计（末帧恢复正常时，同一批里前面的弱信号 / 饱和 / 越界帧仍然计数），与 `frames` / `valid_frames` 同域、不重置。旧节点没有这三个 key → 读的人按「可选」处理：缺 = 不知道，**不是 0**。
- 节点每次发布取最新有效帧，按单调时钟丢弃过期数据。串口故障或有效期内出现过量积压后清空数据，从新帧恢复。校验失败计数，最近的完整测距帧若为弱信号、过曝或超出有效范围，会撤销待发样本。

## MAVROS 转发台架验收

先在 `observe` 下核对已知距离、断流和拔插恢复。启用 `forward` 前，确认实际 ROS1 MAVROS 启用了 `distance_sensor` 插件，并在该实例的插件配置中加入对应订阅项。以下 `id` 为示例，应选同机未使用的编号，`PITCH_270` 对应正下视。 [MAVROS ROS1 配置示例](https://github.com/mavlink/mavros/blob/1.20.0/mavros/launch/px4_config.yaml#L126-L158)

```yaml
distance_sensor:
  tfmini_plus_sub:
    subscriber: true
    id: 30
    orientation: PITCH_270
```

确认 `mavros_topic` 与订阅项对应。飞控未解锁时先导出参数并核对当前高度源、测距辅助与已有测距实例。PX4 v1.12.3 上游的 `EKF2_RNG_AID` 默认值为 `1`，测试纯转发链路时要明确当前配置。通过飞控的 `listener distance_sensor` 检查方向、距离、更新与中断。读取到 MAVLink 测距只完成了传输验证，高度融合另做对照测试。 [PX4 v1.12.3 Range Aid 参数](https://github.com/PX4/PX4-Autopilot/blob/v1.12.3/src/modules/ekf2/ekf2_params.c#L997-L1015)

## 离线回归

```bash
python3 tools/tfmini_plus_test.py -v
```

离线测试覆盖帧解析、校验错误后重同步、有效性门限、过期与缓存清理、打开失败重试、断线重连、配置校验以及观测和转发模式。
