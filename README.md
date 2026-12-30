# UAV_vision (VB09 / OWL2)

OWL2 / VB09 自主视觉识别与飞行控制代码（PX4 v1.12.3 + ROS Noetic + 双目视觉，支持 `ring` 穿环与 `reddot` 无环红点，任务模式 `冲刺 / 影子 / 停靠`）。

红点停靠默认定点悬停。网页「起飞配置 → 红点 → 停靠 → 停靠后动作」可选实验性的「跟随红点」。先静止锁定再缓慢移动，详见[适用范围、丢失处理和三维仿真](docs/validation/2026-12-16-dock-follow.md)。

> 机载环境为 Python 3.8（Khadas `visbot`，`192.168.2.20`），地面站 Python ≥ 3.8（标定工具需 OpenCV ≥ 4.7）。**飞机与地面站的 `vb09/` 和 `stereo_calib.yaml` 必须同步更新**，否则版本检查会强制进入 SIM 模式。
>
> **详细开发文档**：项目结构、调用链与接入指南见 [`docs/DEV_GUIDE.md`](./docs/DEV_GUIDE.md)；ROS 话题、ZMQ 协议、`/gate/status` 与 HTTP API 契约见 [`docs/INTERFACE.md`](./docs/INTERFACE.md)。

---

## 单窗定位与抵近

**[手持测试](docs/validation/2026-12-30-window-handheld.md)** 可用 `--full` 从约 50 m 开始远距跟踪，交给 7–15 m 双目复核后继续试算到 4 m。50 m 实际检出能力待现场验证。机载只读相机与位姿，全程不发控制指令。

**实验性实机入口见[单窗 4 m、MicoVIO 预检与接管](docs/validation/2026-12-30-window-live.md)。** 目前仅完成离线验证。网页「起飞配置」选择目标与定位源，生成自动加载 ROS 的 `~/fly.sh`。MicoVIO 仅飞前读取控制台，MAV_ODOM_LP=0 时空中无法独立判定原始视觉断流。[笔记本依赖与插件离线自检](docs/validation/2026-12-30-window-live.md#笔记本端准备)。笔记本一端运行 `gcs_gate.py`，另一端用普通 SSH 转发 8080、5568 并执行脚本。窗户先做拆桨 check，只有重新选择 drive 并确认 FLY 才进入飞行流程。VINS 仍为默认，MicoVIO 要求 UART2 已可用，启动流程不改飞控参数。用 `git worktree list` 找到 `feat/window-localization` 所在目录，再从该目录运行。巡检组插件独立加载，飞行比赛仍走红点或圆环流程。

| 任务 | 入口与配置 |
| --- | --- |
| 验证 4 m 抵近 | [检测窗点选与终端 K 交接](tools/window_seed/README.md#第一人称选窗和-4-m-抵近) · [E 版参数](docs/validation/2026-12-29-window-e.json) · [巡检插件接口](tools/window_seed/README.md#巡检组提供一个-python-文件) |
| 查看定位结果 | [纯定位观察台](tools/window_seed/README.md#先跑纯定位)使用 [window_params.json](tools/window_seed/window_params.json)，默认观测下限 2 m、安全距离 3 m、首次定窗最小视差角 0.75° |
| 测试与回放 | [分组运行测试](tools/window_seed/tests/README.md) · [拆分后九组逐帧核对](docs/validation/2026-12-29-window-refactor.md) |
| 对照实验 | [E 版源码与核验](docs/validation/2026-12-29-window-restore-e.md) · [九组结果与失败原因](docs/validation/2026-12-29-window-rollback.md) · [历史实验索引](docs/WINDOW_HISTORY.md) |

在仓库根目录运行 4.5 m 合成定位演示。去掉 `--auto-demo` 可在本机观察台选窗。纯定位不发运动指令。

```bash
python tools/window_seed/run_session.py --dry-run --localize-only --auto-demo
```

排查时从首次异常所在环节开始，按同一帧的 `seq` 和复核所用的 `source_seq` 对照[日志说明](tools/window_seed/README.md)。

| 环节 | 代码 |
| --- | --- |
| 插件输出与选窗 | [插件进程](tools/window_seed/inspection_worker.py) · [第一人称联调](tools/window_seed/fpv.py) |
| 同一窗格与边界 | [关联入口](vb09/perception/window/association.py) · [投影与参考更新](vb09/perception/window/association_reference.py) · [连排窗判断](vb09/perception/window/association_rows.py) · [边线跟踪](vb09/perception/window/pane_follow.py) · [多候选](vb09/perception/window/pane_hypotheses.py) |
| 双目测距与法向 | [图像测量](vb09/perception/window/guidance_image.py) · [边线视差](vb09/perception/window/edge_alignment.py) · [拟合复核](vb09/perception/window/fit_evidence.py) |
| 交接、停车与恢复 | [阶段调度](vb09/perception/window/mission.py) · [任务状态与观测证据](vb09/perception/window/mission_state.py) · [复核时限与投票](vb09/perception/window/mission_review.py) |
| 运动与悬停 | [世界窗位](vb09/perception/window/landmark.py) · [引导](vb09/perception/window/guidance.py) · [配置](vb09/perception/window/settings.py) |

## TFmini Plus 下视测距台架测试（Windows）

使用 USB 转 TTL 串口适配器。断电时按适配器型号、引脚标识或说明书确认接线，转接线颜色以实物定义为准。TFmini Plus 需要 **5 V 供电**（峰值 140 mA），UART 信号为 **3.3 V LVTTL**。[北醒 TFmini Plus 用户手册](https://www.benewake.com/uploadfiles/2024/04/20240426101221381.pdf)

| TFmini Plus 原厂线 | USB 转 TTL 适配器 |
| --- | --- |
| 红色 `+5V` | `5V` 电源输出，确认可提供至少 140 mA |
| 黑色 `GND` | `GND` |
| 绿色 `TXD` | `RXD`，3.3 V TTL |
| 白色 `RXD` | 本次只读可悬空，双向通信时接 3.3 V TTL `TXD` |

将 USB 插入电脑后，在 `UAV_vision` 根目录的 PowerShell 中运行。把 `COM5` 换成实际端口。

```powershell
python -m pip install pyserial
python tools/tfmini_plus_check.py --list-ports
python tools/tfmini_plus_check.py --port COM5 --seconds 15 --csv tfmini_test.csv
```

默认按 `115200 8N1` 和标准 9 字节 **cm** 帧解码。终端约每秒显示最新读数、信号强度、芯片温度和收帧率，出厂帧率约为 100 Hz。CSV 记录所有通过校验的帧，含相对于采集开始的电脑收包时间。`weak_signal`、`saturated`、`out_of_range` 的 `distance_m` 为空，原始数据保留供排查。已有 CSV 不会被覆盖。若模块曾改为 mm 输出，标准帧本身无法区分距离单位，测试前请核对设置。[北醒 TFmini Plus 用户手册](https://www.benewake.com/uploadfiles/2024/04/20240426101221381.pdf)

- 让模块正对哑光白板，依次用卷尺核对 0.3、0.5、1.0、2.0 m，确认读数随距离变化并记录有效帧数。测得的是沿光束到目标的距离。
- 插拔后没有新增 COM 时，先检查适配器是否是 USB 转 TTL 及其驱动。有 COM 但一直收不到帧时，核对红黑线供电、共地及绿线到 `RXD`。有字节但持续校验失败时，核对波特率和模块输出格式。
- 台架工具通过 UART 只读采集，直接在 Windows 上运行即可。
- 台架可以通过 `--read-timeout-s`、`--min-distance-cm`、`--max-distance-cm`、`--min-strength` 调整读超时和有效范围。运行 `python tools/tfmini_plus_test.py` 可做离线回归。机载部署和接口见 [TFmini Plus 机载接入](./docs/TFMINI_PLUS.md)。

---

## 一、快速启动

### 0. 机载后台服务一键启动（推荐，`scripts/`）

```bash
# 在机上本版本项目根目录启动或复用后台。先确认 MANUAL、静止落地、未解锁
# 默认同时启动 TFmini Plus（config/tfmini_plus.json）并加载 config/ground_clearance.yaml；可用 --no-tfmini 跳过
# 交互提示直接回车采用默认值（上位机 192.168.2.67、本脚本所在仓库、MicoVIO、gate_gcs + reddot）
./scripts/start_all.sh

# 也可跳过询问直接用默认，或传参覆盖；也可单独启动某一个窗口：
./scripts/start_all.sh -y
./scripts/start_bridge.sh --gcs 192.168.2.179 --target reddot
tmux attach -t uav   # 仅查看后台，Ctrl+b d 退出。切换定位须用项目启动入口
```

### 1. 选择定位源

默认红点与 [MicoVIO 视觉主高度](docs/validation/2026-12-30-micovio-z.md)。脚本只核对已保存的 921600 与实际视觉融合。切回原生 VINS 前须先恢复飞控 57600 和气压主高，重启确认单源后加 `--localization vins`。窗户另加 `--target window`，详见[双终端步骤](docs/validation/2026-12-30-window-live.md#3-网页与两个笔记本终端)。不要再手动重跑 VINS 或重复打开 MAVROS 串口。定位源只能在落地上锁后切换。网页选择须与后台一致。

### 2. 视觉识别链路

**推荐：地面检测模式（`gate_gcs`）**

```bash
# 默认连接 192.168.2.20，目标 reddot。--mode 必填，0 只看画面，1 仅观察/SIM，2 允许实机使用检测结果
python gcs_gate.py --mode 1
# 修改地址或目标时，显式加 --drone <飞机IP> 或 --target ring，目标需与飞机桥一致
# 回放也要指定模式，例如 python gcs_gate.py --mode 1 --replay rec/

# 仅在未启动图传桥时单独运行（--gcs 填地面站 IP，--target 必须与地面一致）
python3 run_vision.py gate_gcs --gcs 192.168.2.67 --target reddot
```

旧命令中的 `--real` 已移除，需明确指定 `--mode 2`。红点地面检测默认使用小屏显示。黄色方框标记本帧候选，蓝色 `TRACK #编号` 表示机载融合回传的轨迹，编号不绑定在本帧的像素框上。真正的任务锁定看飞机 SSH 终端。地面画面沿用 OpenCV 英文标注，本地 PowerShell 输出中文摘要。加 `--hud full` 可恢复完整诊断。环模式、探针、掩膜和第二意见叠加保留原界面。

**备选：机上检测模式（`gate`）**

```bash
# 飞机 tmux（默认 SIM，真飞加 --drive）
python3 run_vision.py gate --target reddot --drive

# 地面站只看画面 / 录屏（可选）
python gcs_view.py --drone 192.168.2.20 --record rec_view/
```

### 3. 网页监控（可选，飞机 tmux + 笔记本端口转发）

```bash
# 只在后台未启动网页时单独运行
python3 flight_monitor.py

# 普通控制 SSH 同时转发网页和窗户图传，浏览器打开 http://localhost:8080
ssh -o ExitOnForwardFailure=yes -L 8080:127.0.0.1:8080 -L 5568:127.0.0.1:5568 visbot@192.168.2.20
```

### 4. 启动飞行脚本（⚠️ 必须在普通 SSH 终端里，不能套 tmux / VSCode 内置终端）

```bash
# 先做离线预检（任意终端可跑，不依赖 ROS）
python3 stage14_mission.py --site <档案名> --dry-run

# 真飞（普通 SSH 窗口，保证断连时 stdin EOF 触发自动降落）
python3 stage14_mission.py --site <档案名>
# 推荐运行本次网页生成的 ~/fly.sh（超过 1 分钟会再次要求确认）
```

飞行时保留两个独立 PowerShell。一个 SSH 连飞机，保持键盘焦点。另一个运行地面检测，可用它打开的第一人称窗口覆盖本地输出。检测窗口里的 `q` 会退出检测，SSH 手动段的 `Q` 是左转。无需飞行时查看网页。

普通 SSH 终端支持 ANSI 且至少 36 列、10 行时，底部显示当前操作、倒计时、电压、相对起飞点的 Z 和有效激光净空。巡逻确认用 `y` 或 `n` 加回车。冲刺确认按当次提示短按 `G` 或 `Y`。绿色锁定仅表示任务完成锁定且同轨观测仍有效，起跑前另有复核。告警和事件正常输出，原始进度保留在 `events.log`。小于上述尺寸精简显示并提示放大，`UAV_TERMINAL_VERBOSE=1 ~/fly.sh` 恢复逐条输出。见[双窗口操作和离线验证](docs/validation/2026-12-16-console.md)。

**常用键盘**：
- 手动段：`WASD` 平移 / `RF` 升降 / `QE` 转向 / `空格` 悬停 / `1–5` 选红点候选 / **`T` 开始任务**
- 巡逻飞行、扫视、抵近、停靠和等待冲刺确认时，按 `M`、`WASD`、`R/F`、`Q/E` 或空格可回手动。等红点 `y/n` 回复时，回手动只用 `M`。实际冲刺、制动和高度保护阻断期间不能这样回手动。
- **不要按物理方向键 ↑↓←→**。它们会发送终端转义序列，普通输入下部分尾字母可能被当作移动或取消键。只想暂停时单按 `M`，长按移动键会在回手动后继续移动。
- 冲刺前用 `G` 确认冲刺（降速时按 `Y`）。
  - **[已知问题 #31](https://github.com/forlwow/UAV_vision/issues/31)** 提前输入或长按可能在首次提示、复核失败或重规划后触发确认。请等本次提示出现，核对计划后短按并松开。程序目前无法识别物理松键。
- 正常降落用 **`J`**，仅在手动段生效。按本次档案选择局部 Z 或激光辅助，接近地面后交给 PX4。
- 在「起飞配置 → 离地高度保护」分别设置起飞、键盘手动、巡逻、定点停靠和正常下降。留空沿用「激光主高度预设」，单独选择的值优先。核对预览后重新生成启动脚本，下次启动生效。视觉抵近、移动跟随、冲刺和制动保留原控制。
- 手动、巡逻和定点停靠使用激光定高时，断流默认暂停任务并保持局部位置。默认 3 秒内须完成回波复核，含 0.5 秒稳定时间。若预检确认气压主高度，激光与局部 Z 增量相差 0.5 m 时可以用连续的原始视觉高度增量复核。通过后原地缓慢恢复原净空，停稳后再续飞，旧确认作废。超时默认请求 PX4 降落。起降、定位故障和独立保护另行处理。见[配置、交接与离线验证](docs/validation/2026-12-20-laser-recovery.md)。
- 紧急降落用 **`L`**，跳过或中断任务侧下降，请求 PX4 `AUTO.LAND`。连按不会来回切换。**冲刺和制动期间只记下请求，结束后才交接**。遇到碰撞危险优先由飞手接管，L 不能保证立即刹停。
- **`X` 立即停桨**，空中执行会坠落。

---

## 二、摄像头标定（调焦 → 内参 → 测距验收 → 外参 → 同步）

> 严格按顺序操作：**调焦锁死后绝不再拧镜头**，否则内参全部作废。相机同时只能被一个进程打开，操作前先 `Ctrl+C` 停掉 `run_vision.py`。

### 1. 手动调焦距

```bash
# 飞机上启动全分辨率预览，用手机/电脑打开 http://<飞机IP>:8092/
python3 tools/rec_stereo.py --no-ros --name focus_test
```

对准目标工作距离（5–10 m 标定板/清晰文字，或 10 m+ 远处高对比边缘），分别微调左右镜头至最锐利并点胶/锁紧固定。

### 2. 双目内参标定（`tools/stereo_calib.py`，需 OpenCV ≥ 4.7）

1. **打印标定板**（9×6 ChArUco，`DICT_4X4_50`，28 mm 方格；100% 原尺寸打印后用钢尺核对 100 mm 刻度）：
   ```bash
   python tools/stereo_calib.py board --square 28.0 --out charuco_A4.pdf
   ```
2. **采集 + 标定**（推荐相机插笔记本跑实时窗口，或机上用 `rec_stereo.py` 采图后离线标定）：
   ```bash
   python tools/stereo_calib.py --cam 1 --square 28.0 --calib stereo_calib.yaml
   ```
   - 窗口按键：`s` 保存（绿字 `READY` 时存，覆盖九宫格各位置及 20°–40° 倾斜，拍 30–40 对） / `d` 删上一对 / `w` 换左右眼 / **`c` 开始标定** / `v` 切换校正绿线核对 / `q` 退出。
   - 对已保存图片重新标定：`python tools/stereo_calib.py calib --dir calib_imgs --square 28.0 --calib stereo_calib.yaml`。
   - 合格标准：`rms_stereo < 1.0 px`、`T[0] ≈ -60 mm`、校正行差均值 `< 0.5 px`、`image_width=1920`、`image_height=1080`、`swap_halves=0`、`flip_180=0`。

### 3. 双目测距验收（`tools/stereo_range.py`）

```bash
python tools/stereo_range.py --cam 1 --calib stereo_calib.yaml --marker-mm 160
```

在 2 m / 4 m 处放 ArUco 码（`DICT_4X4_50`），按 `r` 输入卷尺实测距离，确认误差在 1–5 cm 内（退出时自动输出 `ranging_log.csv` 及视差偏置建议）。

### 4. 相机-飞控外参标定（`pitch / roll / yaw` + 杠杆臂）

1. **杠杆臂（卷尺实测）**：左目相对飞控中心，FLU 系（前 `x` / 左 `y` / 上 `z`），当前值 `0.080 / 0.030 / -0.115` m。
2. **机上采外参数据**（先启 MAVROS + VINS，停掉 `run_vision.py`；A4 ArUco ID `30` 固定在墙上）：
   ```bash
   python3 tools/rec_stereo.py --name extcal --burst 3 --aruco 30 --marker-mm 160
   ```
   打开 `http://<飞机IP>:8092/`，手持飞机在 1.5–4 m 覆盖九宫格与多姿态，看到 `左✓ 右✓ 静止` 按回车拍 20–35 组（输出在 `~/rec/<时间>_extcal/`）。
3. **离线解算并写入**：用外参手眼脚本算出 `pitch / roll / yaw` 后，**同步更新以下两处**：
   - `run_vision.py` 顶部 `CAM = {...}`
   - `vision_bridge.py` 中 `cam_pitch_deg / cam_roll_deg / cam_yaw_deg / cam_x / cam_y / cam_z` 默认值

### 5. 双端同步与自检

1. 把新 `stereo_calib.yaml` **同时覆盖到飞机和地面站**。
2. 导出校正图核对行对齐：
   ```bash
   python3 tools/rec_read.py <rec目录> --export /tmp/rect_check --both --calib stereo_calib.yaml
   ```
3. 运行自检：
   ```bash
   python3 tools/calib_check.py           # 标定尺寸与标志位检查
   python3 tools/mode_isolation_check.py  # 模式分区隔离自检
   python3 tools/wiring_check.py          # 感知插件接线检查
   python3 tools/py38_check.py            # Python 3.8 语法检查
   ```

---

## 三、目录速查

| 路径 | 作用 |
| --- | --- |
| `stage14_mission.py` | 实飞主入口（档案 `mode = 冲刺 / 影子 / 停靠`，`target = 环 / 红点`） |
| `run_vision.py` / `vision_bridge.py` | 机上视觉桥：采图、位姿插值、世界系融合、`/gate/status` 与 `/gate/select` |
| `gcs_gate.py` / `gcs_view.py` | 地面站检测（`gate_gcs`）/ 机上检测观看录屏（`gate`） |
| `flight_monitor.py` / `vb09/web/` | 机载监控网页后端与前端（含红点候选列表与画面点选） |
| `gate_plan.py` / `flight_profile.py` | 冲刺规划（纯函数）/ 现场档案解析与安全校验 |
| `vb09/` | 核心包：`common/`、`perception/{ring,reddot}/`、`flight/`、`profile/`、`monitor/`、`web/` |
| `tools/` | 标定（`stereo_calib.py`、`stereo_range.py`、`rec_stereo.py`、`rec_read.py`、`calib_check.py`）与回归测试 |
| `stereo_calib.yaml` | 当前生效的双目标定文件（飞机与地面站需保持一致） |
