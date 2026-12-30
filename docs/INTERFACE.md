# UAV_vision (VB09) 数据与通信接口约定 v3 — 2026-11-26

> 覆盖 ROS 话题、机地 ZMQ 协议、`/gate/status`（`ring` + `reddot`）、选点通道 `/gate/select`、遥测、日志与 `flight_monitor` HTTP API。
> 架构与文件地图见 [`docs/DEV_GUIDE.md`](./DEV_GUIDE.md)。
>
> **演进原则**：**只增字段，不改旧字段语义**。缺字段时飞行判定与网页按降级逻辑处理，不崩溃。

---

## 0. 坐标、外参与时间约定

| 项 | 约定 |
| --- | --- |
| `world` | 飞控局部坐标系（ENU，米），与 `/mavros/local_position/pose` 一致 |
| `body` | 机体 FLU 系（`x` 前、`y` 左、`z` 上），原点 = 飞控中心 |
| `cam`（raw / rect） | OpenCV 相机光学系（`x` 右、`y` 下、`z` 前）；**校正左目转世界系必须乘 `R1ᵀ`**：`R_WR = R_WC @ R1.T` |
| 相机外参 `T_BC` | `cam_x/y/z` = 左目在机体 FLU 中的位置（m）；`cam_pitch_deg` 正 = 镜头低头、`cam_roll_deg` 正 = 右滚、`cam_yaw_deg` 正 = 左偏 |
| 时间 `t_cap` | ROS 秒（飞机时钟），由飞机采图时打戳、地面原样回传，**不要求机地时钟同步** |
| 法向 `n` | 目标平面单位法向，**指向进近侧（相机一侧）**，即 `(p_cam − c)·n > 0` |
| 靶面坐标 | 站在进近侧面向目标：`d = −n`，`right = normalize(d × [0,0,1])`，`up = right × d`；`h = (p − c)·right`（右正），`v = (p − c)·up`（上正），`along = (p − c)·n`（穿面为 0，过面为负） |

靶面几何唯一实现：Python `vb09/common/geom.py` 与 JS `vb09/web/kinds/ring.js`，由 `tools/geom_check.py` 数值对拍（容差 `< 1e-12`）。

---

## 1. `/gate/status`（`vision_bridge.py` 每帧发布 JSON）

`gate`（机上检测）与 `gate_gcs`（地面检测 + 机上融合）都发布这一个话题。`gate` / `gate_gcs` 模式下不再发布 `/track/target` 与 `/gate/target`。

### 1.1 公共头（每帧都有）

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `t` | float | 拍摄时刻 `t_cap`（ROS 秒） |
| `kind` | str | 目标插件类型：`"ring"` 或 `"reddot"`（由 `Locator.extra` / `Detector.extra` 注入） |
| `stage` | str | 状态阶段：`search / far / mid / near / terminal / blind / coast / lost` |
| `pose` | str | 位姿插值结果：`"ok"` 或失败原因（如 `pose_gap(120ms)`） |
| `ms` / `det_ms{}` | float / dict | 本帧总耗时与分段耗时（ms） |
| `used` / `rejected` | list[str] | 本帧采用的观测来源 / 被拒原因计数（如 `mono_weak×2`） |
| `diag{}` | dict | 检测与定位诊断标量（视差、候选数、角速度、立体比例等） |
| `sim` | bool | **`true` = 飞行脚本禁止用其驱动实飞**（影子模式或 `GATE_ALLOW_SIM_DRIVE` 除外） |

### 1.2 估计器有效时（`target` 非空）

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `target` | `[3]` | 估计器当前目标位置（world，m） |
| `dist` / `src` / `age_ms` | float / str / float | 相机到目标距离（m）、来源（`ring_* / dot_stereo / dot_fused / dot_size / dot_size_prior`）、估计年龄（ms） |
| `sd_cm` | `[3]` | 世界系 xyz 标准差（cm） |
| `cov` | `[9]` | 世界系 3×3 协方差（m²，行主序） |
| `published` | bool | 是否在发布有效期内（`age <= lost_timeout` 且非 `lost/search`） |

### 1.3 `kind == "ring"` 专用附加字段（`vb09/perception/ring/locate.py`）

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `ring` | dict | `{ok, src, partial, corners, side}` 本帧 2D/3D 环检测摘要 |
| `ring_w` / `ring_cov` | `[3]` / `[9]` | **本帧**环心观测（world）及其协方差 |
| `ring_src` / `ring_partial` | str / bool | `stereo`（角点平面）或 `mono`（椭圆）；是否部分出画 |
| `ring_c` | `[3]` | 估计器累积环心（world，显示用） |
| `n` | `[3]` | 估计器环法向（world，指向进近侧；≥3 次可信法向才发） |
| `aim` | `[3]` | 红点瞄点（world，仅来源 `dot_*` 时存在） |

### 1.4 `kind == "reddot"` 专用附加字段（`vb09/perception/reddot/locate.py` `DotLocator.extra`）

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `sel` | dict | **始终存在**。桥当前选点回显：`{seq: int\|null, mode: "none"\|"track"\|"ray", state: "none"\|"pending"\|"bound"\|"lost", trk_id: int\|null}` |
| `cands` | list[dict] | **始终存在**（最多前 5 条轨迹，按分降序）。每项：`{id, aim[3], score, D, D_trk, Z_st, Z_sz, d_px, uv[2], sd_cm, hits, n_st, age}` |
| `aim` / `aim_sd_cm` | `[3]` / `[3]` | 当前发布轨迹的世界系中心（m）与 xyz 标准差（cm） |
| `D_est` / `D_trk` / `D_n` | float / float\|null / int | 本帧反推直径 / 轨迹自估真直径（m，`D_eff` 为兼容别名）/ 直径样本数 |
| `score` / `trk_id` / `n_hit` / `n_cand` | float / int | 轨迹综合分、编号、命中数、达标候选总数 |
| `st_scale` / `st_scale_sd` | float | 联合估计的立体比例 `k = 1/m` 及其 1σ 不确定度 |
| `n_bins` / `n_dir` / `n_vbins` | int | 位置桶数 / 独立视线方向数 / 法向视角桶数 |
| `n` / `n_sd_deg` / `n_k` / `n_span_deg` | `[3]` / float / int / float | 多视角共识法向（指向相机侧）、不确定度（°）、一致桶数、视线跨度（°） |
| `n_state` / `n_why` | str / str | 法向状态：`ok` / `frontal`（近正对，按视线进入）/ `ambig`（镜像双解难分）/ `span`（跨度不够）/ `few`（桶数不够）；诊断说明 |

### 1.5 `gate_gcs` 专用字段与版本校验

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `ground_sim` / `ground_stage` | bool / str | 地面 `gcs_gate --mode != 2`（或 `--probe`）；地面检测阶段 |
| `ver_bad` | list[str] | 机地不一致原因（`kind` / `v` / `lib` / `cfg`）；非空时 `sim` 被**强制置 `true`** |

**ZMQ 下行包（`:5556`，msgpack 单帧，兼容 `ZMQ_CONFLATE`）**：
`{t_cap, found, gate: codec(kind).frame_to_msg(fr), rig: rig_to_msg(rig, cfg, kind), sim}`
- `rig` = `{f, cx, cy, B, R1[9], size[2], lib, cfg, kind}`。
- `lib` = `COMMON_LIB_FILES`（`common/wire.py`、`stereo_rig.py`）+ `codec(kind).LIB_FILES` 统一 LF 后的 sha256 前 12 位。
- `cfg` = `asdict(cfg)` JSON 的 sha256 前 12 位。

---

## 2. 选点协议：`/flight_ctrl/select` 与 `/gate/select`（`reddot` 跟踪类目标）

两跳通道（决策权归飞行脚本，网页不直连桥）：
1. **网页 → 飞行脚本**：`POST /api/select` → `flight_monitor` 发布 `/flight_ctrl/select`（`std_msgs/String` JSON）→ `GateInput.on_web_select` 排队。
2. **飞行脚本 → 桥**：手动段（`MissionCtx.manual_select`）或 `Detect` 步骤调用 `GateInput.send_select(cmd)`，分配基于时间戳递增的 `seq`，发布到 `/gate/select`（`std_msgs/String` JSON）→ `vision_bridge.SelectInbox` → `DotLocator.select(cmd, T_WC)`。

### 消息格式（`/gate/select`）

| `mode` | 必填字段 | 含义 |
| --- | --- | --- |
| `"track"` | `seq`, `trk_id` | 选定已有轨迹 ID（自动选点 / 键盘 `1–5` / 网页「选」按钮） |
| `"ray"` | `seq`, `xn`, `yn`, `t_cap` | 按校正左目归一化视线选点（网页画面点击；桥按 `t_cap` 插值 `T_WC` 转世界视线，容差 `sel_ang_deg / sel_lat`，弱候选放行） |
| `"none"` | `seq` | 取消选点（飞行脚本启动时 `init_select()` 会先发一条清空桥上一次运行残留的选点） |
| `"follow"` | `seq`, `from_seq`, `trk_id` | 仅由停靠步骤发出，须匹配原绑定序号和轨迹。匹配后按当前双目观测更新，不重挂。网页选点不接受该指令 |

**可靠性机制**：
- 桥在每帧 `/gate/status.sel` 回显 `seq` 与 `state`；
- `Detect` 只认本次运行发过的 `sent_seqs`；超过 1 s 未回显则按**原 `seq`** 重发（最多 4 次）；
- 常规选点后，桥只发布该轨迹，丢失后按方位角尝试重挂。停靠跟随期间仅接受 `sel.mode=follow`、新序号、原轨迹 ID、`stage=follow` 且 `age_ms=0` 的双目命中。无效时定点等待，退出时清除选点。详见[跟随回归](validation/2026-12-16-dock-follow.md)。

---

## 3. 预览元数据 `X-Det`（`preview_server` HTTP 响应头）

地面 `gcs_gate.py`（`:8091`）与 `gcs_view.py` 在 `/snapshot.jpg` 响应头 `X-Det` 中附带 JSON 元数据：
- **`reddot` 画面点选字段**（`gcs_gate.py` 注入，`vb09/web/kinds/reddot.js` 消费）：
  - `pick`: `{f, cx, cy, w, h, img_w, t_cap}` —— 将浏览器点击像素换算为校正左目归一化坐标 `(xn, yn)` 及拍摄时刻 `t_cap`；
  - `dot_sel`: 当前选点状态；
  - `dot_cands`: 候选列表（含 `uv` 像素坐标，用于画面叠画编号 `1..5`）。
- **`proj` 字段**（3D 环投影叠加）：仅 `flight_monitor --fake` 发送，真机链路未启用。

---

## 4. `/flight_ctrl/*`（飞行脚本发布）

### 4.1 `/flight_ctrl/telemetry`（5 Hz；提交 / 冲刺 / 制动段 20 Hz）
顶层：`task = "gate"`、`schema = 2`、`mode`（`dash / shadow / dock`）、`phase`、`pose`、`vel`、`safety`、`gate`。

`gate` 段核心字段：

| 字段 | 含义 |
| --- | --- |
| `seg` | 当前段名：`manual / wait / align / commit / dash / brake / hold / abort` |
| `mode` | 同顶层 `mode` |
| `gate_used` | 当前生效目标：`c [3]`、`n [3]`、`aim [3]`、`sd_hva_cm [3]`、`n_sd_deg`、`locked`、`t_lock` |
| `along` / `off [h,v]` / `pred_cross [h,v]` / `ttc` | 靶面实时投影与预计穿越点 |
| `plan` / `brake` / `commit` | 冲刺计划路径点、降速说明、刹停点与提交状态 |
| `dock` | 停靠模式状态：`S [3]`、`aim [3]`、`d`、`dir [3]`、`dir_src`、`err_cm`、`err_max_cm`、`aim_sd_cm [h,v,n]`、`done`、`ok` |
| `track` | 跟踪类目标步骤状态，含 `step`（`detect / approach / refine / locked / follow`）、`sel`、`cands`、`d_stop`、`dist_cmd`、`S [3]`、`sd_along_cm`、`dir_src`、`rounds`、`sig [3]`、`n_state`、`relock`、`normal_skip`、`why` |

当 `dock.follow=true` 时，`following` 表示正在跟随，`S` 为当前指令，`distance` 为估计水平距离（米），`err_cm` 为相对理想停靠点的瞬时三维误差（厘米）。暂停时两项测量为空。跟随时 `gate_used.n_src=dock_dir` 表示锁定方向，移动期间不再估计纸面法向。

### 4.2 `/flight_ctrl/config`（latched）与 `/flight_ctrl/status`（2 Hz）
- `/flight_ctrl/config`：包含 `task`、`params` 与 `derived`（`mode`、`target`、`support`、`gate`、`dock`、`phase_envelope`、`speed_chain`），结构与 `--dry-run --json` 一致。
- `/flight_ctrl/status`：供 `vision_bridge` 转发给地面 HUD（包含 `task`、飞控模式、阶段等）。

### 4.3 离地观测

在任务节点的私有参数 `~ground_clearance` 中启用。默认关闭，在下次启动任务时读取。以下为示例安装值，偏移和安装旋转按实机填写。旋转将测距传感器坐标转换到机体 FLU 坐标，示例将传感器 `+X` 光束指向机体下方。

```yaml
enabled: true
sensor_offset_flu_m: [0.0, 0.0, -0.10]
sensor_to_body_quat_xyzw: [0.0, 0.70710678, 0.0, 0.70710678]
```

将配置保存为 [`config/ground_clearance.yaml`](../config/ground_clearance.yaml)，启动 `scripts/start_all.sh` 或 `scripts/start_tfmini_plus.sh` 时会自动执行 `rosparam load config/ground_clearance.yaml /flight_ctrl/ground_clearance` 加载。`range_topic`、`attitude_topic`、`range_frame_id` 默认为 `/vb09/tfmini_plus/range`、`/mavros/imu/data`、`tfmini_plus_down`。匹配容差 `max_attitude_skew_s` 默认 `0.05` 秒，样本有效期 `max_sample_age_s` 默认 `0.2` 秒，光束距竖直向下的倾角上限 `max_beam_tilt_deg` 默认 `35` 度。

启用后 `/flight_ctrl/telemetry` 带有 `ground_clearance` 快照。`stamp_s` 是测距消息的 ROS 时间戳，`slant_m` 是斜距，`clearance_m` 是机体参考点到测距落点的垂直距离，`age_s` 是斜距样本的年龄，`attitude_skew_s` 是最近姿态与测距的时间差绝对值。两侧有相邻有效姿态且间隔不超过匹配容差时，在测距时刻插值机体系中的竖直方向，再投影光束和安装偏移。插值两端竖直方向相差超过 12° 时拒绝。只有单侧样本时沿用有效的最近帧，不外推。`valid` 为 `false` 时，`reason` 给出原因，未取得的数值为 `null`。快照读取异常时只报告 `valid` 和 `reason`，原有任务遥测照常发布。

主动高度保护在同一字典中读取 `control_limits_m`、`ground_slant_limits_m` 和可选的 `reliable_slant_min_m`。前两项分别是装机验证过的机体净空范围与独立量得的地面静置原始斜距范围。可靠斜距近端默认取 0.08 m（对应 8 cm ~ 12 m 可信区间），现场按实测收紧。静置范围以实际起落架、传感器位置和起飞面测量为准。预检和起飞首帧用同一套斜距范围校验，用姿态修正后的稳定净空建立起飞基准，基准无需额外预留 3 cm。静置时若机体净空因投影或安装偏移稍低于控制下限，只有原始斜距处于可靠静置范围、且控制下限未高于可靠斜距下限时才接受。

静置斜距范围触及盲区时，主动模式需要配置 `~ground_clearance.bootstrap`。它接入另一个已装机标定的近距测距器，使用独立的 `range_topic`、`range_frame_id`、`sensor_offset_flu_m`、`sensor_to_body_quat_xyzw` 和 `control_limits_m`，共用 MAVROS 姿态。子字典 `envelope` 的 `max_vz_mps`、`timeout_s`、`max_clearance_m`、`agreement_m` 分别给出接入段的限速、超时、净空上限和两路净空计入安装及测量误差后的允许差值。这些量来自装机台架标定。主 TFmini Plus 使用 `observe`，其节点名和诊断话题可通过 `tfmini_node` 与 `diagnostics_topic` 指定，默认 `/tfmini_plus` 与 `/diagnostics`。诊断只核对串口仍有近期测距帧。

接入阶段由独立参考建立地面基准，与主测距的时间配对及净空误差同时用于判定何时恢复可靠斜距。对应遥测为 `height_protection.latest.bootstrap_reference`。独立近距参考缺失或无效时，盲区内的主动起飞会在预检被拦截。使用关闭或只记录的档案时可单独观测 TFmini Plus 数据。

---

## 5. 飞行日志目录（`~/uav_logs/flight_NNNN/`）

因飞机重启时钟会重置，日志目录按递增序号编号（`.flight_seq`），每秒后台 `fsync` 防断电丢数据：

| 文件 | 频率 / 内容 |
| --- | --- |
| `run_info.txt` | 飞行编号、脚本名、本地时钟、ROS 时间、`uptime_s` |
| `site_config.txt` | 生效现场档案、全部参数、预检读到的 PX4 参数 |
| `events.log` | 完整 rosout 文本日志与异常堆栈 |
| `flight_log.csv` | 10 Hz：`t, phase, px/py/pz/pz_filt, vx/vy/vz, roll/pitch/yaw, sp_p/v/yaw, act_*, thrust, batt_v, mode, armed, pose_age_ms` |
| `vins_raw.csv` | 30 Hz（按 stamp 去重）：`vins_x/y/z, vins_vx/vy/vz, vins_q*, mavros_z, diff_z` |
| `ekf2_health.csv` | 5 Hz：EKF2 各项状态标志位 + `landed_state` |
| `timing.csv` | 每帧 pose：`delay_ms, interval_ms, stamp_backward_count_total, last_jump_cm` |
| `z_drop_events.log` | `z_filt - z_setpoint` 突降快照（慢降 ≥10cm/3s、快降 ≥5cm/0.5s） |
| `gate.csv` | `GATE_LOOP_HZ`（30 Hz）：穿环/停靠/红点每拍状态、目标、σ 与检测 `diag`（列见 `vb09/flight/log.py` `GATE_CSV_COLS`） |

---

## 6. `flight_monitor.py` HTTP API（默认 `:8080`）

| 方法与路由 | 用途 |
| --- | --- |
| `GET /` 及 `WEB_FILES` 白名单 | 静态网页资源（其余路径 404） |
| `GET /api/state` | 当前快照：`pose`（含度制 `roll/pitch_up`）、`gate`（含 `age`）、`px4`、`stream_seq` 等 |
| `GET /api/stream?since=N` | 增量遥测与状态流（不丢冲刺高速点） |
| `GET /api/config` / `/api/events` / `/api/checks` / `/api/paths` | 配置、事件、机况检查（含 `ver_bad` / `sim` 判定）、文件路径 |
| `GET /api/schema` | 档案旋钮表 + `mode_spec.schema()`（模式与分区定义，驱动配置页动态显隐） |
| `GET /api/sites` / `GET /api/site?name=` | 列出与读取 `~/flight_sites/*.conf` |
| `POST /api/preview` | 子进程运行 `stage14_mission.py --dry-run --json` 返回校验与核对表 |
| `POST /api/save` / `POST /api/launcher` / `POST /api/launcher_temp` | 保存现场档案、生成带 SHA 与 60 s 有效期的 `~/fly.sh` |
| `POST /api/select` | **网页红点选点**：校验 `{mode: track\|ray\|none, ...}` 后发布到 `/flight_ctrl/select` |
| `GET /api/logs` / `GET /api/log?dir=&file=` | 回放页只读日志（单文件 ≤ 40 MB） |
| `GET /fake/snapshot.jpg` | 仅 `--fake` 模式下的模拟识别画面（支持 `--fake-kind reddot`） |

### 巡逻航线与真飞入口

红点档案（`停靠` / `冲刺` / `影子` 模式）的配置页支持在俯视图点取和拖动航点，也可直接修改表格。航点使用以起飞点 A 为原点的局部坐标系，X/Y 以米为单位，航点高度相对 A。「航点坐标系」可将 X 轴正方向设为起飞点静置时的机头方向，也可设为起飞点指向所选地面参考点的方向。面向 X 轴正方向时，左侧是 Y 轴正方向。地面参考方向的角度按 ENU 填写，东为 0°，北为 90°。

`patrol_plan.heading_reference` 可选 `site` 或 `takeoff_heading`。缺省时按 `site` 读取已有航线，并校验 `site_yaw_enu_deg`。网页新建航线默认使用 `takeoff_heading`，只需要相对航点坐标，预览结果中的 `site_yaw_enu_deg` 为 `null`。切换基准时，已填的地面参考角度和航点数值保留，航点数值按选中的坐标系解释。

档案包含可选的 `patrol_enabled` 和单行 JSON `patrol_plan`。关闭或缺省时，计划原文保留在档案里，原任务照常运行。开启的档案可通过 `stage14_mission.py --site <档案名> --dry-run` 在终端校验，网页保存时同时给出完整预览命令。

启动选项与档案旋钮分开传递。`POST /api/preview`、`/api/save`、`/api/launcher_temp`、`/api/launcher` 接受顶层 `localization`（`vins` 默认或 `micovio`）。窗户另须传 `window_live`（`check` 或 `drive`），其他目标须省略或传空串。选项进入摘要与启动脚本，不写入 .conf。刷新网页或重载窗户档案后回到 check，此操作不会覆盖磁盘上已经生成的脚本。生成与执行时均核对机上启动记录。网页不切源，只读窗户状态。具体步骤见[双终端联调](validation/2026-12-30-window-live.md)。

任务遥测顶层 `localization` 包含 `source`、`valid`、`px4_valid`、`visual_valid`、`age_s`（接收年龄）、`stamp_age_s`（采集年龄）、`epoch`、`reset_count`、`fault` 和 `reason`。机载 `/window/status` 与 `/window/control` 分别传当前帧建议和人工授权心跳，授权只对本连接、本次尝试有效。地面 GCS 通过转发端口 5568 交换左图、检测结果与点击，网页不发送窗户控制。

`POST /api/preview` 和 `POST /api/save` 支持附加 `patrol: {enabled, plan}`，或回传 `GET /api/site` 返回的两项档案字段。开启且校验通过时，`derived.patrol` 提供航点、去程、单程航程、最大半径、着陆策略（`landing_policy: "land_in_place"`）和时间估计。`GET /api/sites` 对这类档案标记 `patrol_enabled: true`。预览接口同时返回 `config_digest`（配置摘要，与 `/api/launcher` 比对表单与 `~/fly.sh` 是否一致）、`launcher_ok` 和 `launcher_errors`。巡逻档案的保存接口返回 `dry_run_command` 及 `patrol_check_command`。通过启动档案校验后，网页可保存并生成、直接生成或重新生成巡逻版 `~/fly.sh`。脚本在普通 SSH 终端运行，机载预检在运行脚本时执行。使用地面参考方向的档案仍可保存和预览。

`derived.patrol.terrain_clearance_checked` 当前为 `false`。网页和终端预览均提示离地净空待评估，航点高度采用相对起飞点 A 的数值。

#### 降落按键和状态

手动段（含起飞后等待、巡逻暂停、停靠或影子完成后）按 **`J`** 结束任务，按本次档案的「降落高度参照」下降。默认局部 Z，选择激光辅助时按下视净空下降，近地交给 PX4，交接净空 `agl_land_handoff_m` 默认 0.40 m。任务自动完成仍按档案降落。净空保护阻塞时不受理 J，正在下降时重复 J 不改变路径。

**`L`** 跳过或中断上述两种下降，请求 PX4 `AUTO.LAND`。同批按键以 X、L、J 为优先顺序。连按 L 不重复发送切换请求，也不重新进入缓降。**冲刺和制动期间仍延后执行**，`gate.land_deferred` 记录原因。飞手接管后程序不抢回控制权。断连、低电量和定位异常等系统请求保留原路径。

`agl_primary` 是预设。档案显式指定的 `agl_takeoff`、`agl_manual`、`agl_patrol`、`agl_dock`、`agl_landing` 优先。查看 `derived.height_protection` 和遥测 `height_protection.config` 核对实际五段值。未启用巡逻或定点停靠时，相应项解析为「局部 Z」。`agl_recovery`、`agl_wait_s`、`agl_reacquire_s` 和 `agl_loss` 只控制手动、巡逻和定点停靠的激光定高异常。见[字段、交接条件与故障注入](validation/2026-12-20-laser-recovery.md)。

`height_protection.latest.laser_hold` 上报阶段、目标净空、滤波净空、速度、原因、故障及 `paused`、`ready`、`wait_s`、`remaining_s`、`resumes`。复核期间即使 `ready=true` 也必须等任务线程确认。`latest.effective.mode=LASER_VZ` 时保留 XY 与偏航，只给 Z 速度。`LASER_WAIT` 固定局部 XYZ 和航向，屏蔽所有速度前馈。`LASER_RESTORE` 仍然暂停任务，保持原 XY 和航向，仅给竖直速度。`drift_recovery` 从首次通过大偏差复核保持到本次暂停结束，`restoring` 表示当前正在修正。两次等待共用首次修正起算的硬时限。`wait_s` 为整个暂停时长，`remaining_s` 为当前阶段的有效剩余时间。

`laser_minus_local_m` 和 `laser_minus_visual_m` 分别记录激光净空增量减去局部 Z 或原始视觉 Z 增量，缺少对照时为 `null`。MicoVIO 仅在 MAV_ODOM_LP=1 有视觉回传时使用 `micovio_local` 同一连续段内向上为正的增量。LP=0 时无独立视觉 Z，不能使用融合值填充。VINS 模式保留 `laser_minus_vins_m` 兼容字段。VINS 来源为 `/vins_estimator/odometry` 的 `pose.pose.position.z`，仅使用连续、时间匹配的 `world` 坐标系样本。启用独立净空保护时，允许短时等待的缺测可见 `decision.state=range_wait`。`height_control.jsonl` 的 `laser_resumed` 事件记录位置、净空、暂停前的 `target_m` 和是否经过 `drift_recovery`。`patrol.summary.laser_wait_s` 单列巡逻中已恢复的暂停时长，含原地修正，不计入航行、扫视和复核用时。

遥测 `localization` 中 `preflight_checked` 仅表示 MicoVIO 来源检查已通过，`mav_odom_lp` 为预检读到的 0 或 1。飞行中不访问 PX4 控制台。LP=0 时 `visual_valid=false`，两个视觉年龄均为 `null`，仍可有有效的融合定位。`valid` 包含当前模式的全部定位检查，`px4_valid` 只描述融合估计。LP=1 另需视觉回传有效。

遥测 `mission` 给出任务状态，`land` 表示收到 LAND 请求，正常 J 不设置该标志。`landing_handoff` 取值为未开始（null）、请求中（requested）、模式已确认（confirmed）、未确认（unconfirmed）或飞手接管（pilot_takeover）。网页和终端显示交接状态，实际触地上锁另查飞控状态。L 不能保证避障、立即刹停或模式切换成功。

#### 起飞速度和时限

在网页「离地高度保护」中，`agl_takeoff_vz_max` 可给受保护起飞单独设置爬升限速，建议范围 `0.15–0.60 m/s`，超出建议范围仅显示警告，不禁止生成脚本或起飞。留空沿用 `agl_vz_max`。降落和净空修正继续使用 `agl_vz_max`。速度限值表示程序允许请求的上限，实际爬升速度由飞控和机体决定。

在「高度」中，`takeoff_max_s` 可设置从开始执行起飞到达到目标高度的总时限。受保护起飞仍单独检查是否在等待离地预算内离地，离地后使用总时限的剩余时间。留空沿用自动预算。若估算爬升时间接近或超过校验时限，仅显示警告。达到明确配置的总时限仍未到位时，进入现有的异常收尾流程。

终端中的「PX4 估算高度（局部 Z）」是飞控在局部坐标系中估算的竖直位置。激光离地高度来自下视测距。
高度保护预检失败与飞行中异常均按统一结构化报告输出错误编号、发生阶段、异常摘要、数据来源、观测记录、数据有效性、尚未确认的可能原因、当前处理与日志位置。
起飞前高度保护的校验失败及飞行中的保护数据保存在 `height_control.jsonl`，终端文字保存在 `events.log`。

#### 机载巡逻

在网页保存启用巡逻的红点档案（`停靠` / `冲刺` / `影子`），航点坐标系选择「按起飞点静置时的机头方向」。控制取 MAVROS 的局部位置、速度及 EKF 状态。原始视觉源默认 VINS，也可在准备好单源并完成台架验收后选择 MicoVIO。`site` 地面参考方向仍可用于预览。

优先使用网页生成的 `~/fly.sh`。若需手动启动，在普通 SSH 终端进入机载实际使用的代码目录，先运行静态检查。已核实机载版本、起降区、整条航线净空、定位与飞手接管后，再用同一份档案启动。运行第二条命令会经过机载预检并进入正常解锁和起飞流程。

```bash
python3 stage14_mission.py --site <档案名> --patrol-live --dry-run
python3 stage14_mission.py --site <档案名> --patrol-live
```

##### 巡逻终端键位

按键不区分大小写，含义由**飞行终端当前提示**决定。网页显示状态，确认在终端输入。转发按键时应保留回车和空格。

| 阶段 | 按键 | 作用 |
| --- | --- | --- |
| 起飞后等待巡逻或巡逻暂停 | `T` / `N` | 开始或恢复巡逻 / 结束巡逻直接进入所选模式 |
| 巡逻暂停 | `C` | 取消暂停进度，清除旧授权 |
| 已加载巡逻航线的手动段，含移交后回到手动 | `V` | 以当前位置、当前机头方向重设巡逻 A，留在手动段。若有暂停进度先按 `C`，看到新 A 后单独按 `T` 从头开始 |
| 等待红点确认 | `y` 回车 / `y 7` 回车 | 确认默认轨迹 / 指定轨迹 7，随后移交所选模式 |
| 等待红点确认 | `n` 回车 | 在本航点跳过当前提示中的轨迹，继续扫视 |
| 正常手动段 | `J` | 按本次档案正常降落 |
| 起飞、手动、冲刺前、局部 Z 或激光辅助下降 | `L` | 请求 PX4 紧急降落 |
| 冲刺和制动 | `L` | 记录请求，结束后交给 PX4 |
| 巡逻中（含等待红点确认） | `M` / `L` / `X` | 暂停回手动 / 请求降落 / 紧急停桨 |
| 冲刺前等待放行 | `G` / 降速时用 `Y` | 按当前计划单独确认冲刺 |

**只有等待红点确认时才按行读取回复**，仍支持 `yes`、`yes 7` 和 `no`。同一轮读到多条非空回复时须重新输入。手动段的 `N` 会立即跳过巡逻，降速放行时的 `Y` 也无需回车。启动脚本提示核对配置时仍须输入完整的 `yes`。

##### 巡逻与移交

- 默认巡逻 A 在起飞点上方，X 轴沿预检记录的机头方向。起飞后在 A 上稳住，按 `T` 开始。仅手动转头不会改变航线。
- **更换巡逻起点**。暂停后保留进度用 `M → T`。要从头飞，按 `M → C`，手动移动并转向，悬停后在飞行终端单独按 `V`，核对新 A 和朝向再按 `T`。起飞后尚未开始、或停靠等后续模式已回到手动时可直接用 `V → T`。后者清除旧选点、退出后续模式并从第一航点重开，无法找回已移交的搜索进度。未启用巡逻的档案不响应 `V`。网页焦点下的 `V` 仍是图传开关。
- 新 A 记录机载局部位姿。X 向前，Y 向左，指定的观察角随新航向旋转。当前高度只用作首段起始高度，P1 及以后各点仍按原起飞高度基准计算。手动移动后再次按 `V` 会按最新位姿重新计算，档案保持原样。`C` 只清进度，不恢复最初的 A。
- 设置时要求定位有效、坐标系未重置、速度不超过 0.25 m/s。所有航点需在原起飞点的水平范围和高度带内，硬围栏、降落和后续模式的高度基准不随新 A 漂移。超范围、运动过快或同批输入 `V` 和 `T/N` 时保留原 A，不启动。定位故障仍按原有流程请求降落。航线检查不含地形和避障。重新设置后请核对首段升降和沿途净空。
- 监控页显示新 A 相对原起飞点的坐标和局部航向。遥测 `mission.patrol_anchor.position` 为局部坐标（米），`yaw_deg` 为局部航向（度）。拒绝原因见 `gate.patrol_anchor_error`。配置页航线图仍显示档案相对坐标。
- 依次飞至航点。停稳后分档扫视。网页可设置 45° 或 90° 扫描步长、转动搜索速度以及每档稳定后的停留时间（建议 0.5–2 秒，超出建议范围仅显示警告）。各航点可覆盖档位和停留时间。
- 扫到有效红点即暂停当前扫描，留在该航点和朝向等待确认。确认时仅授权提示中展示的默认轨迹或显式指定轨迹，若默认轨迹已离开而候选发生变化则提示重新确认。拒绝后继续完成本档剩余停留。
- 确认时若已无新鲜候选，本次确认作废。即使本档停留已结束，也在原朝向给一次最多 2 秒的恢复机会（`PATROL_REVIEW_RECOVERY_S`）。网页显示 `patrol.recovering`。只有过期后新拍且新命中的观测才能重新提示，需重新输入 `y` 后回车。恢复失败或再次过期则继续扫视，下一档有新观测仍可提示。暂停前已用的复核时间、恢复等待和再次确认共用本航点该轨迹的 30 秒预算。
- 确认后通过 `/gate/select` 绑定选定红点轨迹，重锚悬停点并**直接移交给当前档案所选模式对应的既定步骤链**（`停靠` 走 `Detect → ApproachDock → Refine → Hold` 做完回手动段；`冲刺` 走 `Detect → ApproachDash → Refine → PlanLocked → CommitTrack → Dash` 刹停后原地降落；`影子` 走 `Detect → PlanDash → AlignHere → Shadow` 做完回手动段）。全程未确认红点则**在终点原地降落**（返航功能暂缓）。
- 红点冲刺在 `G`（降速用 `Y`）及等稳期间复核最新观测。接收和实际命中距今默认都须在 0.5 秒内，选点序号和轨迹号须与锁定一致，并满足锁定精度及计划约束。观测失效时终端和 `gate.track.why` 显示原因。人工模式恢复后重新按键，重锁改计划后也须重新确认，均不重置原确认时限。无需按键的自动分支复核失败会取消本次起跑，按现有配置回手动段或降落。起跑后不再依赖红点持续可见。
- 巡逻期间按 `M`（或离地保护恢复）进入手动暂停状态。飞往航点和扫视时也可按 `WASD`、`RF`、`QE` 或空格回手动，等待红点确认时移动键只作为文本输入。请勿用物理方向键，转义序列的尾字母可能被误读。暂停时保留当前航点进度并清空残留按键/待执行选点：按 `T` 从当前位置恢复原巡逻、按 `N` 结束巡逻并直接进入所选后续模式、按 `C` 取消暂停进度并清除旧授权、按 `J` 正常降落。移交进入后续模式后按 `M` 或完成后回手动，按 `T` 直接重试所选模式。`L` 和终端 EOF 请求降落。巡逻期间定位失效或局部坐标重置时结束巡逻并请求 PX4 降落，飞手已接管时交还控制权。
- 网页和 `/flight_ctrl/telemetry` 的 `patrol` 与 `mission` 对象显示任务生命周期状态、当前航点、扫描档位、确认候选与默认轨迹、倒计时、移交状态以及耗时/观测完整性统计（计划档位、完成档位、有效观测、缺测档位）。扫视和确认结果写入 `events.log`。`select_timeout_s` 是离线演练字段。
- 巡航速度是位置设定点的推进上限，实际航速与位置环跟踪有关。不同高度的航段同时受设定点垂直速度限制。预览时间为估算值。

#### 离线巡逻仿真

`python3 sim/patrol_rehearsal.py --site <档案名> --terrain ramp` 使用同一份终端预检结果，在沿场地 X 轴变化的合成地形中回放起飞、转场、分档观察、确认和终点原地降落。输出包含各航段净空和各阶段的事件、时间与坐标。航段净空为零或负值，或存在地形缺测时，仿真在起飞前拒绝执行。用 `--review P1=confirm` 注入确认，记录向当前模式移交的 `handoff` 事件并结束巡逻段。用 `--review P1=return` 可演练提前返航。

仿真采用匀速直线运动和虚拟时钟。仓库回归入口为 `python3 tools/patrol_preview_check.py`，覆盖平地、缓坡、带台阶的通行航线、地形侵入、地形缺测、提前返航演练和超时。

实飞入口另有仓库自带的闭环仿真。用本机终端运行 `python3 sim/run_sim.py patrol`，在手动段提示后让模拟飞机在 A 点稳住，再按 `T`。场景 `patrol_nav_loss` 在第一段巡航中注入 VINS 断流，场景 `patrol_land` 用于在第一段按 `L` 检验降落优先，场景 `patrol_handoff_dock` 验收确认移交停靠全流程，场景 `patrol_pause_resume` 验收中途 `M` 暂停后 `T` 恢复巡逻并终点原地降落。所有场景使用 ROS 桩和模拟飞行器。
