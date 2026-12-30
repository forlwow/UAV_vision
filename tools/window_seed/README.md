# 巡检组四角与单窗定位联调包

## 第一人称选窗和 4 m 抵近

[按距离停车等图](APPROACH.md#按距离停车等图) · [当前 E 版与实验对照](../../docs/validation/2026-12-29-window-restore-e.md) · [前轮大窗对照](../../docs/validation/2026-12-28-window-active.md) · [选窗、双目补角与复核规则](APPROACH.md#单格关联和恢复)

以一格大窗为目标时，在第一人称窗口点玻璃内部，避开横档和上下分格线。选到上方气窗时按 C 重选。系统不会根据尺寸自行切到下方另一格。按 K 交接后若出现「远距短侧移补充视角」，这里只在收集视角，尚未精锁。导出的 `geometry.jsonl` 用 `source_seq` 回查实际消费的图像，`evidence.source_far_baseline` 标出远距粗解，`edge_confidence` 依次记录上、右、下、左四边的支持度。

原 E 版使用[巡检组插件 77f363e1](https://github.com/Van1145141919810/MiniCPM-V-Van/tree/77f363e1d1e9048197b2bcf697ab5f600fe9844b/glass_window)，[本轮回放](../../docs/validation/2026-12-29-window-e-hint.md)使用 [e51caf38](https://github.com/Van1145141919810/MiniCPM-V-Van/tree/e51caf38a3ac91d5204af04d964bdb8b5d3e3848/glass_window)。把同版 `inspection.py`、`quad_extract.py` 和 `onnx_detect.py` 放在同一目录，插件入口指向 `inspection.py`。对照设置 `GLASS_ENGINE=torch`、`GLASS_OVERLAP=1` 和 `GLASS_WEIGHT=/实际路径/yolo26_dsE1280.pt`，切换版本后重启插件。日志 `run.json` 分别记录入口、同目录四角模块和指定权重的校验值。

网页「巡检组插件 → 线段补角」默认选择「仅选中格」(`corner_refit=selected`)。它只在巡检子进程内设 `GLASS_LSD_REFIT=0`，避免全图自动扩框改变点击的窗格。选中后允许用本帧独立检测框补角。选「插件原设置」(`plugin`) 可对照插件自身的全图策略，选「关闭插件补角」(`off`) 则保留宿主双目找边，忽略插件的补角建议。三种模式都需手动点选和按 K 交接。

只有检测窗口可以选窗。点击时优先使用巡检组单格四角，缺角时尝试左右图分别找边。无插件编号的当帧实测格会显示 `CV`，只点到检测框时提示“暂选”。两者都必须等就绪，再到终端按 K 确认。网页可分别调整确认等待时限、单帧有效期、身份丢失时限。新档案按 K 后最多等 4 s，远、中、近距同格等待默认 3、2、1.5 s，到位复核默认 5 s。单帧仍须在 0.45 s 内到达。明确冲突可以提前停车，旧档案中已设置的时限按原值生效。

从 **UAV_vision 仓库根目录** 运行本节命令。本节离线回放限本机使用，必须传 `--mode 1 --dry-run`。需要 NumPy、有桌面显示支持的 OpenCV、巡检组交付的可信 Python 插件及其本地依赖和权重。建议安装 Pillow 和微软雅黑或 Noto Sans CJK，没有中文字体时检测窗口使用英文。无需 ROS，本节回放命令不能驱动飞机。[独立的实验性实机入口](../../docs/validation/2026-12-30-window-live.md)另有任务预检和键盘授权。详见[交接流程](APPROACH.md#巡逻到-4-m-的离线流程)和[验收记录](../../docs/validation/2026-12-26-window-fpv.md)。

**配置可以提前完成。** 在本机打开模拟监控，浏览器进入「起飞配置 → 窗户离线参数」。预检通过后导出 `window.json`。不传档案时用同一套默认参数。导出后可关掉浏览器，观测过程中只用检测窗口和控制终端。

**当前为早期 E 版。** 用[封存的 E 版参数](../../docs/validation/2026-12-29-window-e.json)或从当前网页重新导出。分阶段和短时续行实验的档案含有 E 版不支持的字段，直接导入会报错。抵近期间等图停车，`hover_prediction_s` 只在到位后用于短时沿窗面保持。详见[原九组成绩](../../docs/validation/2026-12-29-window-rollback.md)。

速度上限默认和最大均为 **0.8 m/s**。老档案若为 1.2 m/s，先在 JSON 里将 `max_speed_mps` 改为 0.8 或更低再导入，或从网页恢复默认值后重新导出。悬停参数位于折叠的「到位悬停」中，旧档案缺省项使用新默认值。

```bash
python flight_monitor.py --fake --host 127.0.0.1 --port 8080
```

**启动检测。** 将下列路径换成本地文件。使用[双目清单](#用自己的双目录像验证)，每帧含曝光时刻的 `T_WC`，或使用机体 `pose_samples` 和外参。世界系 Z 轴须向上，相机朝前，时间间隔不超过 0.5 s。左、右图和标定须来自同一套水平校正双目。不需要预先写入选中框、四角或玻璃真值。插件权重可在高级设置中指定，或在启动前设置 `GLASS_WEIGHT`。

```bash
python gcs_gate.py --mode 1 --target window --dry-run \
  --window-stage inspection.py --params window.json \
  --manifest clip.json --output rec_view/window-trial-01
```

1. 稳定候选触发制动，停稳后在检测图中单击一格窗的内部，避开共用窗框。实线表示有检测框支持的单格四角，虚线只供暂选。暂停的清单在 `SELECT` 时可按 **V** 换下一帧。遇到合框、局部反光或一处有两个解释时，等目标看清再选。
2. 暂选要等唯一同窗实测四角和双目测距通过复核。默认在 7–10 m 允许确认。提示就绪后，回控制终端按 **K 加回车**，继续等确认后采集的新图。此时画面丢角或有歧义会阻止首次移动。仅观测档案不会进入引导。
3. **M 或空格** 接管，**T** 从手动态重新巡逻。**C** 在等待、歧义复核或保持时重选，**N** 跳过当前批次。**Esc** 退出。鼠标或终端只对有焦点的对应窗口生效。
4. 清单沿给定轨迹运行，等待选择和确认时可以暂停。模拟命令只写入日志。若有同钟的 `t_process`，使用其与 `t_cap` 的差作为传输排队延迟，省略时按零注入延迟演练。真实处理耗时另记。**动态闭环**由独立的本机 Unity 台架用相同的 `WindowTrial.step` 驱动下一帧，不需要改动飞控或连接设备。

**歧义和到位。** 有竞争窗格时停止移动，保留原窗位等待两次新图复核。低分残框可在已锁定时复测左右图，不能替代几何证据。仅精定位过期时显示等待原窗精定位，保持零速，仍需两次新精解。日志中用 `lock_valid` 检查本拍精定位是否有效。若已进入 `HOLD`，需重选和重新授权。首次到位给零速。随后按复核通过的新图低速修正，默认限速 0.10 m/s、转速 2°/s。短时缺测、没有冲突且原锁有效时，还可按最近可信窗位和当前位姿限速沿窗面保持。网页“到位悬停”中的时限从实测曝光起算，默认 0.85 s，设为 0 关闭，速度不超过 0.06 m/s。详情见[世界窗位与弱歧义](APPROACH.md#世界窗位与弱歧义)。随时可按 M 或空格接管。详见[单格关联和恢复](APPROACH.md#单格关联和恢复)、[悬停判据](APPROACH.md#到位后的视觉悬停)和[复杂窗型验收](../../docs/validation/2026-12-27-window-panes.md)。

**导出日志。** 每次指定新目录。退出后保存同名 ZIP，如 `rec_view/window-trial-01.zip`。包含实际配置、插件及权重指纹、原始检测、几何、位姿、时序、按键和状态变更，不含原图。可直接离线分析，也可以用下列命令启动本机网页，再从窗户设置下载指定的 ZIP。网页不提供选窗、回放或飞行控制。

```bash
python flight_monitor.py --fake --host 127.0.0.1 --window-log rec_view/window-trial-01.zip
```

## 既有独立观测工具

以下内容适用于解压后的 `window_observation` 联调包或仓库的 `tools/window_seed` 目录。小型观测包只包含既有观测与回放工具。纯定位默认观测下限 2 m，安全距离 3 m。几何模块没有窗宽或整栋楼平面的先验要求。参见[方案 C 开发计划](APPROACH.md#方案-c-开发计划)。

## 选窗后引导回放

```bash
python guidance_replay.py --dry-run --manifest selected.json --target-m 4 --safety-m 3
```

与下方纯定位入口分开。回放清单从操作者确认目标开始，调用方按曝光时间配准位姿并关联同一格窗。每帧输出一行 JSON，含 `observation`、`diagnostics` 和 `guidance`。后者给出局部速度 `v`（m/s）、向右为正的 `yaw_rate`（°/s）、`stage`、`reason` 和当帧 `arrived`。只做离线计算，始终 `published=false`。默认目标垂距 4 m，安全距离 3 m。两项通过此命令的参数配置，不读取纯定位的 `window_params.json`。适用边界见[方案](APPROACH.md#选窗后的离线引导实验)。

若上游只给多个框，可单独调用 `vb09.perception.window.guidance_boxes.select_box(boxes, scores, aim_px=...)` 生成首帧准星附近的候选序号，供操作者确认。该试验用 960×540 竖窗，其他视场需重新验证。后续只传 `projected_box=...`（由已确认窗和曝光位姿预测的当前左框），按预测宽高、重叠和置信度筛选。无解或歧义返回 `None`，不得自动重新按准星选窗。已经提供可靠同窗编号和四角时可直接组装清单。回放程序不替调用方建立目标身份。

下例只展示一帧的数据形状，路径和数值需换成实录。缺四角时省略 `quad`，同窗丢失时同时省略 `box`，保留时间、位姿与图像。不得用上一帧补观测。

```json
{
  "camera": {"size":[960,540],"fx":839,"fy":839,"cx":450,"cy":259,"baseline":0.061,"doffs":0},
  "period_s":0.2,
  "frames":[
    {"left":"left/000000.png","right":"right/000000.png","t_cap":0.0,
     "pose":{"p":[0,0,0],"v":[0,0,0],"yaw":0,"pose_ok":true,
             "R":[[1,0,0],[0,-1,0],[0,0,1]]},
     "box":[382,154,518,364],"quad":[[382,154],[518,154],[518,364],[382,364]]}
  ]
}
```

- 图像路径相对清单目录。要求同步、等焦距、左右主点一致的校正双目，基线单位 m。`box` 是左图像素 xyxy，`quad` 是同一外框的左上、右上、右下、左下，来自巡检组同一目标。
- 局部原点与初始水平朝向固定，轴为右、上、前。`p` 是左目光心位置（m），`v` 为局部平移速度（m/s），`yaw` 单位度、向右为正。`R` 将校正相机的右、下、前向量变到局部右、上、前，包含翻轴，行列式为 −1。机体位姿要先应用相机外参。
- `t_cap` 单位秒，严格递增，首帧间隔用 `period_s`，间隔上限 0.5 s。位姿失效或 `reset=true` 时终止。重置、换窗或换标定须另起清单。

## 近距盲段回放

```bash
python near_replay.py --dry-run --manifest near.json --switch-m 4 --blind-target-m 2 --visual-safety-m 3
```

只在空旷、竖直窗的离线试验使用。上面命令先用双目引导到约 4 m，通过重复复核后再试算到 2 m。所有距离参考左目光心。原来的 4 m 引导、纯定位界面及比赛流程不会启用盲段。

| 参数 | 含义 |
| --- | --- |
| `--blind-target-m` | 必填，1–3 m。目标相对冻结的估计平面，未知窗框进深与里程计漂移会改变实际垂距 |
| `--switch-m` | 视觉观察点，默认 4 m，可设 3.25–4.5 m，须比盲段目标远至少 0.35 m。达到距离时仍需新图复核 |
| `--visual-safety-m` | 视觉段安全距离，默认 3 m，须为正且小于观察点距离。盲段使用独立的制动与行程检查，无法保证实际净空 |

沿用上节图像、角点和局部坐标约定。上游已确认单格时直接传 `box` 和可选的 `quad`。首帧也可用 `select_box(boxes, scores, click_px=[u, v])` 先筛选包含点击的候选，仍需上游确认单格身份。此选项与 `aim_px`、`projected_box` 三选一。后续用同窗关联，禁止丢失后重选最近窗。

- `t_cap` 为同一单调时钟的秒数。第一帧用 `period_s`，正常周期不大于 0.25 s。每个时刻均有本地 `pose`。视觉帧的可选 `delay_ms` 表示从曝光到观测送达的总模拟延迟，默认 0。每次只用最新且未用过的有效包。无新包时试算零速。
- `pose` 中 `p`、`v`、`yaw`、`pose_ok` 必填，视觉阶段另需 `R`。可提供 `pose_t`（采样时间，默认等于当前时间）、`quality`（0–1）、`world_id`、`reset_id`、`visual`（同坐标轴下的下视里程计位置，m）和 `baro`（向上为正的气压高度，m）。本地姿态与视觉延迟独立。冻结时已提供的健康和交叉检查字段应持续提供。
- 冻结帧为最后一个视觉周期，`freeze=true`，`anchor` 保存冻结点及法向。下一帧起 `phase=blind`，不再读取图像或排队结果。可只提供时间和位姿。位姿失效、重置、缺帧或相互矛盾会中止并保持零速。位姿断流用带时间的 `pose=null` 表示。清单结束代表回放结束，不能代替断流事件。
- 输出为逐行 JSON。`source_seq` 指本周期采用的原始帧，编号从 1 开始。`terminal` 解释交接或中止原因。`guidance.estimate_only=true` 时，`d_m` 和 `arrived` 只反映本地估计。任何一帧均有 `published=false`。具体判据见[方案](APPROACH.md#视觉交接与盲段)。

## 先跑纯定位

```bash
python run_session.py --dry-run --localize-only --auto-demo
python run_session.py --dry-run --localize-only --window-params window_params.json --results positions.jsonl
python run_session.py --dry-run --localize-only --manifest clip.json --window-stage inspection.py --results replay.jsonl
```

第一条命令在内置 4.5 m 合成场景中自动选右窗，成功后打印联合结果并退出。第二条命令会打印观察台地址，打开后选一格窗并确认，按 Ctrl+C 退出。黄线是输入四角，绿线是联合解投回当前左图的结果。第三条命令使用下文的真实录像清单和可信插件。结果文件可省略，指定时只创建新文件。会话不发送飞行命令。

可复制并编辑 [window_params.json](window_params.json)，用 `--window-params 文件路径` 指定。仅 `--localize-only` 接受这个选项。不传文件或省略字段时使用代码默认值。观察台和日志顶层 `limits` 显示生效门限。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `position_min_m` | 2.0 m | 观测下限。低于它就撤销定位。必须为正且不高于安全距离 |
| `safety_min_m` | 3.0 m | 安全距离。低于它时显示警告，继续复核有效窗位 |
| `min_parallax_deg` | 0.75° | 首次定窗所需的多帧视线夹角。固定后可在原地复核 |

`geometry.position.min_distance_m` 取单帧、滤波、联合拟合及已有固定窗位对当前光心的最小垂距。小于安全距离时 `below_safety_min=true`。无有效测量时安全状态未知。它们不代表机体净空，`approach_allowed` 始终为假。

- `--localize-only` 自动开启逐帧四角。选窗后先进入 `LOCATING`，首次满足多视角、连续性和误差判据后进入 `POSITIONED`。两阶段均为 `patrol=WAIT`。不使用交接计划，不产生停靠点，不能同时传 `--window-plan`。
- 每次输入可保存一行完整状态。用 `task_id, attempt_id, track_key, capture_seq, t_cap` 关联任务、目标和采集帧。`seq` 是画面编号，选窗冻结期间可与采集帧不同。`geometry.position` 为当前联合解，`reason` 说明状态。只在 `stage=POSITIONED` 且 `position.ready=true` 时读取 `position.anchor`。单帧有解或 `geometry.consistent` 均不代表已定窗。
- `position.anchor` 含首次固定的 `center_world_m, normal_world, corners_world_m, width_m, height_m, t_cap`。同名实时值在 `position` 下。`plane_distance_m` 是当前左目光心到窗面的垂距，`range_m` 是到窗心的直线距离。`parallax_deg` 衡量光心移动带来的视角变化，`reprojection_p95_px` 和 `disparity_p95_px` 说明像素拟合质量。
- `candidates[0].polygon` 保留插件原始四角，`quad` 是实际送入几何模块的当帧四角。稳定编号的 `frame_outer` 如需复测，`corner_source=flow_edges` 表示双向光流引导，`feature_edges` 表示邻域角点引导。两者都要求当前图像独立测得四条边，记录最大修正 `corner_max_correction_px`。`temporal=true` 表示使用了帧间信息，另报 `flow_max_fb_px, flow_max_offset_px, flow_min_ncc`。其中光流引导的 offset 相对搜索初值，不能当成对原始检测的修正量。

### 投影与法向复核

- 当一条横档与另一条横档、竖框和视差走势不一致时，复核器会在左右图独立寻找实际横档，核对两端是否接到竖框。只有唯一、同一角偏移的解能替换原测量。`edge_review` 记录横档、角点索引和替换前的像素。它不能纠正整条边的两个角同时吸附到平行内档的情况。

- 日志顶层 `anchor_check` 中的 `corner_errors_px` 和 `projection_errors_px` 分别比较首锚和当前投影参考，角序同输入。`shift_m, angle_deg` 始终相对首锚。`max_disp_error_px` 是两个参考的最大有效视差残差。`failed` 区分姿态、距离、投影和视差冲突。
- 默认要求相对首锚位移不超过 12 cm、法向不超过 3°，两个参考的投影相差不超过 3 px，视差残差不超过 1 px。只有一个角缓慢超过投影门限，才考虑更新投影。要求原格稳定编号、四边实测、超限角有视差、相邻曝光误差向量变化不超过 0.75 px 且相隔不超过 0.30 s，联合解仍须通过原门限并解释上一拍。成功时 `projection_reanchored=true`，`new_projection_errors_px` 记录更新后残差。若只有首锚超限且该角后续缺少证据，标记 `position.projection_limited`，不出修正预览，也不能作为下次更新的前一拍证据。
- `position.normal_check` 比较上下边的右端减左端视差，只用两端都有实测的边，每次曝光计一票。默认至少 5 次有效曝光、整个拟合窗口内有效票全部反向，且差值绝对值中位数超过两个角作差的噪声尺度时报警。已定位时一旦报警，`position.normal_conflict` 保持到本次定位重置，观察台停用该法向并清空修正预览。原始数值保留用于诊断。没有报警也不能证明方向正确，`POSITIONED` 只描述观测定位，不能单独授权移动。
- `position.relative` 对照当帧独立双目与固定窗位在曝光时的预测。`predicted_center_rect_m, predicted_normal_rect` 属于校正左目系，`center_delta_world_m` 是实测减预测的世界系窗心差。`tangent_m` 为面内差的模，`plane_delta_m` 为实测垂距减预测垂距，`normal_delta_deg` 为两法向夹角。`left_margin_px, right_margin_px` 取各自四角到最近画边的最小留白。缺一角视差时右图留白未知。
- `preview_offset_world_m` 是限幅限速后的相对修正试算。只记录到日志和观察台，始终不改写 `anchor` 或任何目标。需要连续通过复核、定高正常、两路里程计可比较、结果年龄合格且未低于安全距离。条件不满足时清空试算历史。

### 丢窗、重建与撤销

没有足够的光心位移时只给候选。已定窗后可在静止时复核。没有新图时宿主仍须调用 `session.tick()`，不能把上次成功值当成当前观测。

| 纯定位状态 | 宿主处理 |
| --- | --- |
| `VERIFY` | 等待本帧角点。即使桌面还显示上一张图，也不得按新时间使用上一帧的坐标。 |
| `UNVERIFIED` | 已定窗，左目外观和位姿仍可核验，右目有效角不足。内部最多保留 2 帧且距上次通过不超过 0.30 秒，不输出位置。新帧须重新复核。 |
| `REACQUIRING` | 目标缺失、出画、角点对比度不足或超过暂存限制。清空联合求解，原图与固定窗位仅供拒绝错窗。只有稳定的同一编号、边界、外观、投影及视差均通过才重新积累。 |
| `LOCATING` | 积累新观测。重建时 `recovery.rebuilding=true`，仍须重新满足首次定窗的帧数、时间、视差角及误差要求。 |
| `POSITIONED` | `recovery.anchor_id` 是会话内的定位编号。短缺后原位置复核通过记为 `event=reconfirmed`，独立重建成功记为 `rebuilt` 且更换编号。`elapsed_s` 从最后一次有效复核计时。 |
| `HOLD` | 邻窗歧义、检测编号或边界改变、几何或外观冲突、找回超时、低于观测下限等均需人工重新选窗。无稳定编号时不能自动重建。 |
| `FAULT` | 机体位姿流重置、标定改变、时间不同步等错误终止会话。修复输入后从新会话开始。 |

`unverified_frames, unverified_s, reacquire_s, reacquire_min_ncc` 默认分别为 2、0.30 秒、3 秒、0.70。找回期限含暂存和重新积累时间，后续缺测不会续期。`UNVERIFIED` 和 `REACQUIRING` 都返回 `patrol=STOP`，当前几何为空。重建期间的新候选只供诊断。`approach_allowed` 始终为假。

## 可选的历史交接对照

以下两份计划只用于复现已有的离线交接演示，独立于本轮定位。运行时不加 `--localize-only`。

```bash
python run_session.py --dry-run --window-corners --window-plan window_plan_near.json --auto-demo
python run_session.py --dry-run --window-corners --window-plan window_plan.json --auto-demo
python -m unittest discover -s . -p 'test_*.py'
```

可直接编辑计划 JSON 并在启动时传 `--window-plan 文件路径`，每次启动读取一次。

| 字段 | 随包示例 | 含义 |
| --- | --- | --- |
| `window_handoff` | 手动 | 可改为「自动」。两种方式都要先选窗，手动还要在条件达标后确认交接。 |
| `window_handoff_min` 和 `window_handoff_max` | 近距 4.5 和 6.5 m，远距 10 和 15 m | 含两端，瞬时和滤波垂距都须在内。超过上限重新计数，低于下限停止本轮。 |
| `window_handoff_frames` | 5 | 连续合格帧数，取此值与双目几何要求中较大者。默认几何要求为 5 帧。 |
| `window_stable_s` | 0.5 s | 上述连续帧首尾采集时间之差，填 0 表示只检查帧数。 |
| `dock_dist` | 4 m | 允许 1–20 m，须满足停靠距离 ≤ 交接下限 < 交接上限。 |

未传计划时使用自动交接、10–15 m、5 帧、0 s、停靠 4 m。样例中的区间仅供联调。交接前观察位不会自动朝窗移动，应让区间覆盖预定的观察位。比如在约 6 m 选窗，可填 5–7 m，停靠填 2 m。手动确认后，还要有点击之后新采集的合格帧。离开区间、重选或超时会撤销原确认。

距离统一按左相机光心到所选单窗平面的垂距计算。外框和玻璃可能不共面，护桨与窗台净空需另算。任一垂距小于 1 m 即停止观察。内置演示会按计划选取初始深度和固定窗宽，停靠距离为 1 m 时演示相机留在 1.04 m。合成窗和轨迹只用于检查软件逻辑。

## 巡检组提供一个 Python 文件

复制 `example_stage.py` 为 `inspection.py`。将示例中的合成窗识别换成自己的检测程序。以下为一次回复的格式示意，实际要在每张新图上重新计算坐标。

```python
def observe(left_bgr, meta):
    return [{
        "polygon": [[315.2, 110.8], [506.4, 129.1], [502.6, 329.7], [310.9, 355.3]],
        "boundary": "frame_outer",
        "track_id": "B-07",
        "score": 0.96
    }]
```

- **必填 `polygon` 和 `boundary`**。按左上、右上、右下、左下给出同一格、同一圈实体框角。用校正左图原尺寸像素，可保留小数，以左上为原点，向右、向下为正。优先约定外框 `frame_outer`，若用单格玻璃边缘则全程用 `glass`。外框与玻璃可能有进深差。
- **可靠性约定**。分开返回相邻窗格，斜视保留真实透视。遮挡、出画或角点不确定就略过该格，不用水平框顶点、邻窗或上一帧坐标补齐。编号可选，提供后当前任务内须稳定且每帧唯一。纯定位的短时缺测按上表处理。邻窗歧义或边界改变时必须重选。历史交接模式仍在缺测时停止。
- 连续四角模式传入 `meta["four_corners"]=True`。每次处理一对同步双目，视觉线程等这张左图的答复，实时输入默认最长 1 s，离线录像等待子进程默认最长 2 s。插件需核实检测服务的返回帧。请勿在飞控线程执行推理。
- `selected_track_id` 是可选的同窗检索提示，整数 0 也是有效编号。**离线 FPV** 还可以在 `meta` 中提供下表的区域和强度。旧版插件可以忽略新增字段。无需修改 `detect_boxes(left_bgr)`、`observe(left_bgr, meta)` 或返回格式。只给区域、只给编号或都不提供均合法。

| 可选字段 | 单位和含义 |
| --- | --- |
| `projected_box` | 当前曝光校正左图原尺寸的像素 `[x1, y1, x2, y2]`，沿用半开区间 xyxy。仅用于限定同窗搜索范围。 |
| `tracking_confidence` | 与区域一起出现。近期可信实测的时效权重 `1 − 年龄 / 有效期`，范围 0–1。有效期为 1 s 和 `lost_timeout` 中较短者。它不表示检测得分或正确概率。 |

编号和区域分别到期。初选的假定深度不生成区域。局部框、纯双目短时跟踪、粗引导、身份专用复核和歧义帧不能更新提示。宿主会用投影和独立实测检查换号，插件仍须按本帧图像实测每一格。禁止将提示直接复制到四角、同窗复核或飞行指令。日志 `geometry.jsonl` 的 `plugin_hint` 为该拍请求，`hint_rebound` 记录新确认的编号。具体约定见 [Issue #46](https://github.com/forlwow/UAV_vision/issues/46#issuecomment-8141344501)。

**选中格缺角时的可选返回。** 在普通列表末尾额外给出一项带 `source="hint_box"`、`boundary="frame_outer"` 和四点 `polygon` 的实测建议，总数仍不超过 32。无须 `selected_track_id`，也不要覆盖原候选。没有唯一同格检测框、存在跨格风险或边线不足就省略。宿主保留一次 `detect_boxes` 的原始框，单独记录 `detection.jsonl` 的 `hint_candidates`。建议不会获得跟踪号，也不能用来巡逻、点选或直接量距。只有普通左图找边缺测、有近期同窗边界且尚未建立三维锚点时，才允许拿它作找边起点。两眼须分别重新测量。日志中 `hint_eligible` 表示通过输入筛选，`hint_remeasured` 才表示被用作复测起点，最终结果还要看 `fit_reason` 和运动授权。

旧版插件可忽略上述扩展。对只提供 `qx.lsd_box_to_quad` 的 e51caf38，宿主在 960×540 左图上兼容调用该函数，建立三维锚点后停用。不同分辨率不调用这个旧辅助函数。见[逐帧提示、反例与接口约定](https://github.com/forlwow/UAV_vision/issues/46#issuecomment-8184522719)。

- 可选的 `start(context)` 在每次尝试开始时调用一次。context 含 `v=1, task_id, attempt_id`。在此初始化模型或复用常驻服务。可选的 `cancel()` 用于释放连接。卡死时进程会被终止，清理回调不保证执行。
- 输入是本次的**校正左图**，H×W×3、uint8、BGR，无叠字。meta 包含上述任务标识、`seq, t_cap, view=left_rect, size=[W,H], calib_id, waypoint_id, sector_index`。采集时间用秒，朝向序号从 0 开始。模型缩放、裁剪和补边后请映射回输入像素。
- 上游若使用 8098，只留一个客户端。现有控制台负责连接时，由它转交本次请求和结果，或先关闭旧连接再由插件独占。避免使用异步截图、旧缓存或按 1920×1080 原始图简单除二。原始镜头畸变和校正投影也会改变坐标。
- 每项对应一扇窗，相邻窗分开返回。无目标返回 `[]`，出错抛异常。每帧最多 32 项。单个候选可选 `score`（0–1）和 `track_id`（非空字符串或非负整数，同窗需稳定）。候选序号只在当前画面有效。模型无需提供深度、法向、右图或已知窗宽。
- 宿主仅加载操作员指定的可信插件。每次尝试用单独子进程，一次只处理一张图。默认启动超时 15 s、单次推理超时 2 s，流式交接还会丢弃采集时间已超过 1 s 的答复。模型进程与观察台都不应占用飞控键盘。

### 兼容原有联调

不传 `--localize-only` 和 `--window-corners` 可继续用旧的 `observe` 或 `segment(left_bgr)`。此时接受以下格式，交接后关闭插件并使用本地光流跟踪。各模式须在启动时选定，不会在运行中自行切换。

| 旧模式单窗返回项 | 接入方式 |
| --- | --- |
| `{"bbox":[x1,y1,x2,y2],"score":0.93}` | 半开区间，右下端允许为 W、H。人工在冻结图上沿同一扇窗依次点四个真实角，选边界种类。合并窗框无法区分单窗时跳过。 |
| `{"mask":mask_hw,"boundary":"glass"}` | 同尺寸 H×W 二值 bool 或 uint8，背景 0，前景 1 或 255，仅一个连通实例。 |
| `{"polygon":[[u,v],...],"boundary":"frame_outer"}` | 输入图像素，左上为原点，右为 u、下为 v，沿轮廓排列，最多 256 点。斜视需保留透视四边形。 |

`glass` 指单块可见玻璃边界，`frame_outer` 指目标窗的外框。两者所在平面可能有偏移。一个候选只选一种表示，使用 mask 或 polygon 时必须提供 boundary。检测框和模型得分本身无法产生三维测量。

## 历史交接演示的阶段

| 观察台阶段 | 宿主读到的 patrol | 条件和处理 |
| --- | --- | --- |
| PATROL | SCAN | 宿主保持当前观察位，插件找窗。 |
| SELECT | WAIT | 冻结候选帧，人工选窗。跳过或正常流式等待 30 s 后返回 RESUME，宿主推进至下一朝向。 |
| VERIFY | WAIT | 在新图排除邻窗歧义，再复核双目、位姿、交接垂距、连续帧数和时长。手动时等待确认和新帧。 |
| LOCAL | HANDOFF | 我方接管几何复核。连续四角模式继续请求同窗四角。宿主继续送入同步双目和位姿。 |
| REFINE / OBSERVE | HANDOFF | 3–5 m 连续复核统计独立于停靠距离。到点后也会进入 OBSERVE，继续更新。到点看 `dock.arrived`。 |
| PAUSED / HOLD / FAULT / DONE | STOP | 禁止沿用历史观测。交接前可按页面提示重试。交接后失锁、定位异常或人工暂停须结束本次尝试，重新建立远距观测。 |

`HANDOFF` 仅移交观测。所有结果均带 `sim=true, approach_allowed=false`。程序不会发飞行命令。窗口里没有接近或降落按钮。

## 用自己的双目录像验证

```bash
python run_session.py --dry-run --localize-only --manifest clip.json --window-stage inspection.py
```

清单按采集顺序填写。下方只展示一行，验证时需要多帧。路径以 JSON 所在目录为基准，左右目必须为同一时刻的水平校正图。焦距和主点用实际分辨率的像素，要求左右同主点、fx=fy、doffs=0。基线和位姿平移用米。

```json
{
  "camera":{"size":[960,540],"fx":800,"fy":800,"cx":480,"cy":270,"baseline":0.06,"doffs":0},
  "frames":[
    {"seq":1,"t_cap":100.1,"left":"L/0001.png","right":"R/0001.png",
     "waypoint_id":"B","sector_index":0,
     "T_WC":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}
  ]
}
```

`T_WC` 是采集时刻从原始左相机到同一局部世界系的刚体变换，须含相机外参。可在 camera 内给出从原始左目旋转到校正左目的 3×3 矩阵 `R1`。若位姿已是校正左目位姿，则省略 R1。示例单位矩阵只用于说明格式。请勿用单位阵填补失效位姿。导航重置或标定变化后须分成新任务。

回放等待选窗和本帧推理完成再读下一帧，按采集时间计时，人工查看时暂停录像时钟。因此回放不验证实时延迟。末帧只供复盘。

### 可选的机体位姿录制格式

`--localize-only` 支持第二种清单。提供机体轨迹 `pose_samples` 后，删除所有帧内的 `T_WC`，在 `camera` 中给出原始左目到机体的实测刚体变换 `T_BC`，每帧提供右目曝光 `t_right`。以下仅演示一对图，矩阵、时间和位移为示例。

```json
{
  "camera":{"size":[960,540],"fx":800,"fy":800,"cx":480,"cy":270,"baseline":0.06,
    "T_BC":[[1,0,0,0.1],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
  "pose_samples":[
    {"t":1.00,"valid":true,"world_id":"vio-A","reset_id":0,"height_valid":true,
     "T_WB":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
     "px4_m":[2,0,0],"px4_valid":true,"px4_reset_id":0},
    {"t":1.02,"valid":true,"world_id":"vio-A","reset_id":0,"height_valid":true,
     "T_WB":[[1,0,0,0.01],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
     "px4_m":[2.01,0,0],"px4_valid":true,"px4_reset_id":0}
  ],
  "frames":[{"seq":1,"t_cap":1.01,"t_right":1.011,"t_process":1.025,
             "left":"L/0001.png","right":"R/0001.png"}]
}
```

- 所有时间用同一时钟的秒，提供严格递增的 `t` 和 `t_cap, t_right`。`T_WB` 把机体变到连续的局部世界系。用左目曝光时刻插值平移和旋转，计算 `T_WC = T_WB @ T_BC`，后续仅应用一次 `R1`。两次曝光都须被轨迹覆盖，不外推。通过矩阵检查仍需人工核对标定方向、轴序和米制单位。
- 默认左右曝光差及左目到最近位姿样本的间隔各 ≤10 ms，位姿采样间隔 ≤60 ms，机体速度 ≤5 m/s，角速度 ≤180°/s，外参平移 ≤1 m。每个样本都检查 `valid, world_id, reset_id`，包括曝光之间的重置。文件仅放本轮同一坐标系的数据。
- 可选 `px4_m, px4_valid, px4_reset_id` 须成组且整段提供。先在录制端把 PX4 局部位置变换到与 `T_WB` 同轴、同采样时刻的机体原点。允许初始位置不同，累计位移差超过 0.10 m 撤销。两路共漂无法由此发现。`height_valid` 可省略。未提供定高状态或第二路里程计时仍可评估图像，修正试算停用。
- 可选 `t_process` 为收齐配对样本后、本帧进入处理前的同钟时间。`timing` 给出 `stereo_skew_ms, nearest_pose_ms, bracket_ms, queue_ms, inference_ms, process_ms, result_age_ms`。选窗后的复核帧分别统计排队、插件计算、宿主总处理和估算年龄。总处理已含插件等待，年龄为排队加处理，回放不计人为暂停。只给 `T_WC` 或省略 `t_process` 时年龄未知，不能用推理时间代替。异步搜索帧的 `process_ms` 只计提交阶段。
- 宿主可构造 `ExposurePoses(samples, T_BC, cfg)`，以 `poses=...` 传给 `WindowSession`，再通过 `push(..., exposure={"t_right": t_right, "t_process": t_process})` 提交。可选 `calib_id` 必须与 `session.calib_id` 一致。这条接口读取已录制的序列，不订阅飞控。实时宿主仍须在失去定位、发生重置或更换标定时主动终止会话。

## 直接集成到已有的桌面程序

在本目录可导入 `stage.StageWorker`、`vb09.perception.window.session.WindowSession` 和 `vb09.perception.window.config.WindowConfig`。在主入口保护内创建，参照 `run_session.py`。rig 须提供 `size, f, cx, cy, B, R1`，字段含义同上。示意调用如下。

```python
from stage import StageWorker
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.session import WindowSession

session = WindowSession(rig, WindowConfig(), StageWorker("inspection.py"),
                        localize_only=True)
try:
    for left, right, seq, t_cap, T_WC, waypoint, sector in capture():
        session.push(left, right, seq, t_cap, T_WC=T_WC, checkpoint=(waypoint, sector))
        state = session.snapshot()
        display(state, session.image())
finally:
    session.close()
```

宿主在无新图时也须定时调用 `session.tick()`。人工确认可直接使用 `desk.make_server`，或从 `session.view()` 原子读取状态与 JPEG，再调用 `session.action({...})`。动作带当前 `task_id, attempt_id, stage, seq, action`，仅使用 `state["actions"]` 中的动作。select 还要传 `idx`，检测框需额外传 `polygon, boundary`。handoff 还要传 `ready_key=state["handoff"]["ready_key"]`。冻结后继续采集，勿重发同一帧。收到降落、任务取消或导航重置时调用 `session.interrupt(reason)`，下一任务使用新会话。

仅历史交接对照模式使用 `state["plan"]`。交接后 `handoff.t_cap` 和 `handoff.plane_distance_m` 记录实际交接时刻和滤波垂距。`dock.point_world_m` 是窗心沿朝向相机的单位法向偏移停靠距离得到的目标光心位置。瞬时与滤波的三维位置误差均不超过 0.10 m，且连续达到几何复核帧数时，`dock.arrived` 才为真。垂距相符但横向或高度仍偏离会判为未到点。该标识不验证机头姿态、速度或悬停时长。

`state["geometry"]` 中的 `filtered_center_world_m` 和 `filtered_normal_world` 是最近通过复核的世界坐标和朝相机的单位法向。中心直线距离 `filtered_range_m` 与平面垂距 `filtered_plane_distance_m` 都以相机为原点。两者都没有扣除护罩、机臂或窗台突出量。按 `track_key` 和 `t_cap` 取新值，勿把页面重复刷新当成新测量。

## 仅做单帧检查

```bash
python check.py --dry-run
python check.py --dry-run --left left.png --mask window.png --boundary glass
python pair.py --dry-run
python pair.py --dry-run --left left.png --right right.png --camera camera.json --window-provider provider.py
```

`check.py` 和 `pair.py` 使用传统 `segment(left_bgr)` 的 mask 或 polygon 接口。camera.json 为上文 camera 对象本身。也可直接调用 `pair.measure(left_bgr, right_bgr, calib_dict, segment)`。单帧只给相机系结果。仅有检测框请走观察台。早期 `handoff.py` 仅模拟事件，正式联调入口用 `run_session.py`。
