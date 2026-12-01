# TFmini Plus 和 M9N 接入设计

对应 [Issue #7](https://github.com/forlwow/UAV_vision/issues/7)。当前已实现 Windows 串口台架工具、可配置的有效性门限和离线回归。下文的 ROS 节点、机载启动项以及飞控验收属于后续实现。

## 接入主程序

```mermaid
flowchart LR
    TF[TFmini Plus] -->|USB 转 TTL| Node[Khadas 独立测距节点]
    Node -->|测距与健康状态| Log[任务与监控日志]
    Node -->|显式开启转发| MAV[MAVROS distance_sensor]
    MAV -->|DISTANCE_SENSOR| EKF[PX4 EKF2]
    GPS[M9N] -->|飞控 GPS UART| EKF
    VINS[VINS] -->|现有外部视觉链路| EKF
    EKF -->|MAVROS 局部位姿| Task[任务与安全逻辑]
    Task -->|Offboard 位置设定值| FCU[PX4 位置控制]
```

- `vb09/perception/tfmini_plus.py` 保留为纯 Python 协议层，由现有台架工具和未来机载节点共用。计划新增 `tfmini_plus_node.py` 和 `scripts/start_tfmini_plus.sh`，由 `scripts/start_all.sh` 在 ROS master 可用后按配置启动。串口读取及重连在独立进程中执行。
- 节点计划发布 `/vb09/tfmini_plus/range`（`sensor_msgs/Range`，米，红外，沿光束距离）和 `/diagnostics`（原始距离、信号强度、温度、帧率、校验失败、样本年龄和连接状态）。`vb09/flight/runner.py` 或 `vb09/monitor/ros.py` 可以订阅诊断并由 `vb09/flight/log.py` 附加独立测距日志。`stage14_mission.py`、`phases.py` 和 `vision_bridge.py` 的相机位姿链路继续使用 `/mavros/local_position/pose`。
- 只有在转发模式且样本有效、新鲜、此前未转发时，才发布到配置指定的 MAVROS 订阅话题。发布周期内有多帧时使用最新帧。坏校验帧只计数，语义无效的最新帧立即撤销候选样本，串口超时或断开后停止输出并清空缓存，重连用新的解析器和新帧恢复。样本年龄用主机单调时钟计量，ROS 话题用收帧时的 ROS 时间。没有新帧就没有新测距输出。
- 任务目前以 `preflight.py` 记录的 `INITIAL_Z` 为起飞参考，实际相对高度为 PX4 的 ENU `z - INITIAL_Z`。台阶会改变离地距离，斜坡还会改变光束落点。保持同一局部高度飞过地面抬升 0.3 m 时，水平机身的下视读数约减少 0.3 m。记录 PX4 的 `z_reset_counter` 和 `delta_z` 可识别参考系跳变。任何后续重定位处理都要同时检查任务原点、目标和安全围栏使用的参考系。

## 配置归属

按机型或部署地点保存配置，参数名带单位。节点启动时校验配置、记录生效值，ROS 话题的发布端和订阅端通过同一部署配置或 remap 对齐。标记为候选的数值用于开始台架验证，机载实测后再定。

| 归属 | 参数及约定 |
| --- | --- |
| 传感器设置记录 | `UART 8N1`、9 字节 `cm` 二进制帧。记录模块波特率和实际输出帧率，当前已测 `115200`、约 `100 Hz`。`cm` 与 `mm` 共用二进制帧结构，改过输出模式的模块用已知距离核对单位。帧头、校验和算法、饱和值及温度换算由协议层定义。 |
| 已实现的台架配置 | `--port`、`--baud`、`--read-timeout-s`、`--min-distance-cm`、`--max-distance-cm`、`--min-strength`，另有 `--seconds` 和 `--csv`。默认有效距离 `10–1200 cm`、强度下限 `100`、读取超时 `0.1 s`。按实测地面反射条件收紧，单独保留模块规格作为配置校验边界。 |
| 计划的 ROS 私有参数 | `mode`（`off` / `observe` / `forward`，一键启动默认 `off`，首次上机用 `observe`）、`serial_device`（Linux 优先 `/dev/serial/by-id/…`，无稳定 ID 时用实测确认的固定端口映射）、`baud`、`read_timeout_s`、`reconnect_interval_s`、`publish_hz`（候选 `30`）、`max_sample_age_s`（候选 `0.15`）、`diagnostics_hz`、`min_distance_cm`、`max_distance_cm`、`min_strength`、`range_topic`、`mavros_topic`、`frame_id`、`field_of_view_rad`（标称约 `0.063`，按手册与安装记录）。 |
| MAVROS 部署配置 | `distance_sensor` 插件启用，专用 `subscriber: true` 条目，`id` 在同机唯一，正下视 `orientation: PITCH_270`，按需维护 `covariance` 与视场倍率。以 `/mavros/distance_sensor/tfmini_plus_sub` 作为候选话题。仓库只调用自定义的 `px4_visquad.launch`，接入前从机载机确认插件版本、启用列表、加载的 YAML 及 ROS 命名空间。 |
| PX4 测距配置清单 | 导出原机参数并记录固件版本。检查 `EKF2_HGT_MODE`、`EKF2_RNG_AID`、`EKF2_RNG_A_HMAX`、`EKF2_RNG_A_VMAX`、`EKF2_RNG_A_IGATE`、`EKF2_RNG_DELAY`、`EKF2_RNG_NOISE`、`EKF2_RNG_SFE`、`EKF2_RNG_GATE`、`EKF2_MIN_RNG`、`EKF2_RNG_PITCH`、`EKF2_RNG_POS_X/Y/Z`、`EKF2_RNG_QLTY_T`、`EKF2_GND_EFF_DZ`、`EKF2_GND_MAX_HGT`、`MPC_ALT_MODE`、`SENS_TFMINI_CFG` 和其他测距实例。安装位置用实际轴向和参考点填写，PX4 使用前右下。驱动发布原始斜距，PX4 侧处理飞控估计所需的安装偏移和倾角。 |
| 任务导航配置 | GNSS 阶段设计显式导航配置和对应健康条件，保留现有 VINS 模式为默认。起飞前检查与飞行中保护共用同一套来源和健康判定，超时、精度、允许的辅助来源由该配置管理。把测距观测的健康与定位健康分别记录。 |

参考 [北醒手册](https://www.benewake.com/uploadfiles/2024/04/20240426101221381.pdf) 和 [MAVROS 1.20.0 官方示例](https://github.com/mavlink/mavros/blob/1.20.0/mavros/launch/px4_config.yaml#L126-L158)。该版 MAVROS 把 ROS 米转换为 MAVLink 厘米，`sensor_msgs/Range` 无 TFmini 信号强度字段。PX4 v1.12.3 以飞控收包时间标记数据，刚选择传感器时接受最近的首个下视实例。转发开关、健康信息、延时和冲突实例因此都要实测。 [MAVROS 转发源码](https://github.com/mavlink/mavros/blob/1.20.0/mavros_extras/src/plugins/distance_sensor.cpp#L272-L303) · [PX4 接收源码](https://github.com/PX4/PX4-Autopilot/blob/v1.12.3/src/modules/mavlink/mavlink_receiver.cpp#L741-L772) · [PX4 测距实例选择](https://github.com/PX4/PX4-Autopilot/blob/v1.12.3/src/modules/ekf2/EKF2.cpp#L1474-L1529)

## 测试与启用顺序

| 阶段 | 通过依据 |
| --- | --- |
| Windows 已有采样 | 台架 `COM4 / 115200`，CSV 共 1509 条、有效 1509 条，14.990 s 内约 100.60 Hz。中位 2.82 m，最小 1.97 m，最大 2.96 m。本次没有标定真值，终端另记录校验失败 0 次。 |
| 本地离线回归 | `python tools/tfmini_plus_test.py -v`。覆盖 8 个分包边界、字节流重同步、坏校验、有效性边界、错误配置和自定义门限下的 CSV。 |
| Khadas 只观测 | 先在平地正对已知距离测 `0.3 / 0.5 / 1.0 / 2.0 m`，再测实际起飞停放高度、倾斜、台阶、小坡、草地、阳光和弱反射表面。记录真值偏差、有效率、最长断流和重连。保持机体不动更换下方靶面，再固定靶面移动机体，以区分地形与真实升降。 |
| PX4 转发台架 | 保持未解锁。导出参数，核对 `EKF2_HGT_MODE` 不是 Range、为隔离高度辅助的试验确认 `EKF2_RNG_AID=0`，检查测距实例和其他地形相关功能。启动转发后用飞控 `listener distance_sensor` 核对方向、数量级、实例和更新，断流时检查停止刷新。记录 `vehicle_local_position.dist_bottom`、`dist_bottom_valid` 和 `dist_bottom_sensor_bitfield` 确认地形估计情况。已有 VINS 和图传负载下测实际频率、接收间隔、丢帧和 Offboard 数据间隔。 |
| EKF 高度 A/B | 对齐 VINS 原始 z、`flight_log.csv` 的 `pz`/`sp_pz`、气压高度、原始测距、`dist_bottom_valid`、`z_reset_counter`、`delta_z` 和 EKF 创新量，先定位高度跳变来源。如果当前主高度源是 Vision 且证据指向 VINS 高度，先单独评估气压作为主高度源。如果仍需改善低空起降，再单独测试 `EKF2_RNG_AID`，从平坦、低速条件开始。按相同场景统计 z 跳变、重置、相对已知高度误差和有效率，保留参数快照用于回退。 |

PX4 1.12 的文档默认 `EKF2_RNG_AID=1`，必须读实际飞机参数。`dist_bottom` 是地形估计量，部分落地条件还会用 `EKF2_MIN_RNG`；收到 `distance_sensor` 或看见 `dist_bottom` 都不足以证明测距主导本地高度。台阶和小坡适合保持相对起飞点的高度参考并独立观察离地净空。`EKF2_HGT_MODE=2` 适用于近似平地，`MPC_ALT_MODE` 的地形跟随用于 PX4 Position/Altitude 模式。 [PX4 1.12 参数](https://docs.px4.io/v1.12/en/advanced_config/parameter_reference) · [地形跟随与 Range Aid](https://docs.px4.io/v1.12/en/flying/terrain_following_holding) · [PX4 的地形估计输出及重置字段](https://github.com/PX4/PX4-Autopilot/blob/v1.12.3/src/modules/ekf2/EKF2.cpp#L752-L781)

## M9N 接入

1. M9N 优先用飞控的 `GPS` 口接原生 UART，TFmini Plus 走 Khadas USB，两者独立。按飞控板型号或导通核实供电、地、TX/RX、插头系列与引脚方向。需要使用模块内置磁力计时另确认 SDA/SCL、校准和优先级。Holybro 有 6 针和 10 针版本；按模块和飞控两侧针脚定义选择线束。现有飞控照片只支持识别丝印，针脚顺序和接口电压待查。 [Holybro 产品版本](https://holybro.com/products/m9n-gps) · [Holybro 针脚图](https://docs.holybro.com/gps-and-rtk-system/m8n-m9n-m10-gps/standard-m10-m9n-m8n-gps/pinout)
2. 按实际飞控端口确认 `GPS_1_CONFIG` 与对应 `SER_*_BAUD`（GPS1 对应 `SER_GPS1_BAUD`），读取驱动状态后再改 EKF 配置。上游 v1.12.3 启动脚本按串口启动 GPS 驱动，默认先尝试 u-blox；如实机确实提供 `GPS_1_PROTOCOL`，按该固件定义核对。配置清单另记录 `EKF2_AID_MASK`、`EKF2_GPS_CHECK`、`EKF2_REQ_*`、`EKF2_GPS_DELAY`、`EKF2_GPS_POS_X/Y/Z` 与磁力计校准结果。GNSS 水平融合和高度主源调整分别验收。 [PX4 1.12.3 GPS 启动配置](https://github.com/PX4/PX4-Autopilot/blob/v1.12.3/src/drivers/gps/module.yaml) · [GPS 驱动](https://github.com/PX4/PX4-Autopilot/blob/v1.12.3/src/drivers/gps/gps.cpp#L698-L712)
3. 开阔地先验证 GPS 驱动收到数据，再验证 EKF 接受融合、局部水平位置有效以及航向正常。用 `gps status`、接收机数据、EKF 融合和 GPS 检查状态区分 3D 定位、EKF 已融合和任务可用。完成后为项目增加经验证的 GNSS 导航配置。当前 `preflight.py` 会等待 VINS，`safety.py` 按 VINS 超时请求降落；两处都要按显式选择的导航配置检查健康。回归覆盖 VINS 断流、GNSS 劣化、两者均失效以及水平原点/航向重置。任务从同一个 MAVROS 局部位姿入口读取 PX4 的结果。 [PX4 GPS 与罗盘](https://docs.px4.io/v1.12/en/gps_compass/) · [PX4 起飞前估计器检查](https://docs.px4.io/v1.12/en/flying/pre_flight_checks)
