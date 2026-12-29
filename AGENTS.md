# UAV_vision 项目索引

本仓库用于 OWL2 / VB09 室外无人机竞赛。任务是搜索并穿过唯一一个内径 1.2 m 的圆环，**只允许识别中间直径随机为 11–20 cm 的红点**。调试阶段允许人工确认，正式比赛不允许。比赛相关工作默认沿 `reddot` 链路排查，保留独立的 `ring` 模式。当前实机已飞过固定航线巡逻，巡逻移交后的抵近和穿环仍待实飞验证。

## 从这里开始

| 需要了解 | 阅读入口 |
| --- | --- |
| 比赛要求、设备现状、用户偏好、已知问题和下一步 | [项目记忆](docs/PROJECT_MEMORY.md) |
| 单窗当前使用早期 E 版 | [恢复核验与实验代码索引](docs/validation/2026-12-29-window-restore-e.md) · [E 参数](docs/validation/2026-12-29-window-e.json) · [源码清单](docs/validation/2026-12-29-window-e.sha256) |
| 单窗历史实验，三角测距、粗窗位与等图控制 | [九组新旧对照与复审](docs/validation/2026-12-29-window-continuity.md) · [J2/J4 逐拍来源](docs/validation/2026-12-29-window-focus.csv) · [分阶段对照参数，仅归档版可用](docs/validation/2026-12-29-window-baseline.json) |
| 单窗历史实验，分阶段抵近与交接 | [九组离线验收](docs/validation/2026-12-29-window-transition.md) · [新旧飞行表现](docs/validation/2026-12-29-window-transition.md#新旧代码的飞行表现) · [左下角与三角定位](docs/validation/2026-12-29-window-transition.md#左下角缺测与三角定位) · [等图与世界窗位](docs/validation/2026-12-29-window-transition.md#等图时能否沿世界窗位继续移动) · [分阶段引导设计](docs/WINDOW_GUIDANCE_TRANSITIONS.md) · [九组远距方向数据](docs/validation/2026-12-29-window-direction.csv) |
| 单窗退步归因与两处局部回退 | [新旧插件交叉验证与 J5、J6 恢复](docs/validation/2026-12-29-window-rollback.md) · [五批数据](docs/validation/2026-12-29-window-rollback.csv) |
| 单格窗边界、分段双目与重复偏差复核 | [九组闭环与 J2、J4 复盘](docs/validation/2026-12-29-window-boundary.md) · [分组数据](docs/validation/2026-12-29-window-boundary.csv) |
| 大窗粗引导、窗框跟踪与动态等待 | [九组录像、闭环与复审](docs/validation/2026-12-28-window-adaptive.md) · [按距离停车等图](tools/window_seed/APPROACH.md#按距离停车等图) |
| 单格大窗、远处换视角与错窗审计 | [两套录像和九组闭环](docs/validation/2026-12-28-window-active.md) · [大窗和上方小窗分开处理](tools/window_seed/APPROACH.md#大窗和上方小窗分开处理) |
| 原窗编号、横档和短窗复核 | [两段短片、九组回放和闭环验收](docs/validation/2026-12-28-window-coop.md) · [插件检索提示](tools/window_seed/README.md#巡检组提供一个-python-文件) |
| 巡检组新版插件、投影更新与法向冲突 | [九组配对回放和 Unity 验收](docs/validation/2026-12-28-window-reanchor.md) · [原窗身份边界](tools/window_seed/APPROACH.md#保持原窗身份) |
| 连排窗刹停、局部框、远距交接与弱法向复核 | [原九组双目回放](docs/validation/2026-12-28-window-repair.md) · [可调参数与证据权限](tools/window_seed/APPROACH.md#刹停与分级复核) |
| 世界窗位、弱歧义、到位短时保持和错窗核验 | [九组复测与 J6 延长验证](docs/validation/2026-12-27-window-landmark.md) · [门限和日志](tools/window_seed/APPROACH.md#世界窗位与弱歧义) |
| 单格初选、到位复核、关键帧与斜窗复测 | [两套参数和 3840×1080 输入验收](docs/validation/2026-12-27-window-recovery.md) · [恢复条件](tools/window_seed/APPROACH.md#单格关联和恢复) |
| 宿主四角复测、双目跟踪、失锁等待和同窗复核 | [九组 4 m 闭环与一分钟验收](docs/validation/2026-12-27-window-tracking.md) · [状态和时限](tools/window_seed/APPROACH.md#单格关联和恢复) |
| 单格选窗、连排合框、歧义恢复与复杂场景 | [选窗和复核规则](tools/window_seed/APPROACH.md#单格关联和恢复) · [双目补角与九组闭环复测](docs/validation/2026-12-27-window-panes-v2.md) · [初版验收](docs/validation/2026-12-27-window-panes.md) |
| 4 m 窗户抵近限速、到位死区、漂移和网络延迟 | [一分钟悬停与接管验收](docs/validation/2026-12-26-window-hold.md) · [悬停参数和失效处理](tools/window_seed/APPROACH.md#到位后的视觉悬停) |
| 窗户巡检（仅离线，纯观测下限 2 m，视觉安全距离 3 m） | [地面站 4 m 联调](tools/window_seed/README.md#第一人称选窗和-4-m-抵近) · [真实插件与 Unity 验收](docs/validation/2026-12-26-window-fpv.md) · [网页接入与插件边界](tools/window_seed/APPROACH.md#网页接入与插件边界) · [边缘选窗、延迟、近距跟踪与盲段验收](docs/validation/2026-12-26-window-near.md) · [近距回放参数](tools/window_seed/README.md#近距盲段回放) · [选窗后离线引导与验收](docs/validation/2026-12-26-window-guidance.md) · [开发 PR #47](https://github.com/forlwow/UAV_vision/pull/47) · [方案 C 恢复、曝光配对和复测](docs/validation/2026-12-26-window-stability.md) · [方案 C 和验收](tools/window_seed/APPROACH.md#方案-c-开发计划) · [运行和四角接口](tools/window_seed/README.md) · [连续复核与斜视匹配](docs/validation/2026-12-25-window-recheck.md) · [首版定位](docs/validation/2026-12-25-window-position.md) |
| 双 PowerShell、SSH 操作提示和地面红点小屏显示 | [操作与验证](docs/validation/2026-12-16-console.md) · [终端测试](tools/terminal_output_check.py) · [图传显示测试](tools/detection_hud_test.py) |
| 巡逻暂停续飞、V 重设 A 与移交后从头巡逻 | [操作与验证](docs/validation/2026-12-16-patrol-anchor.md) · [伪终端仿真](tools/patrol_reanchor_sim.py) |
| 停靠后跟随移动红点、遮挡和三维位置误差 | [跟随设置与仿真](docs/validation/2026-12-16-dock-follow.md) |
| J 正常降落、L 请求 PX4 紧急降落与连发回归 | [双键操作与验证](docs/validation/2026-12-16-landing-keys.md) |
| 已知问题 [#31](https://github.com/forlwow/UAV_vision/issues/31) · 冲刺 G/Y 积压与长按连发 | [复现与验收标准](docs/validation/2026-12-15-confirm-landing.md) · [按键诊断](docs/validation/commit_key_repeat.py) |
| 当前 20 cm 红点搜索、人工取消、斜视抵近、穿环和失联回归 | [回归说明](docs/validation/2026-12-15-dot20.md) · [测试入口](tools/reddot_mission_test.py) |
| 五段独立定高、断流后气压漂移与续飞 | [配置与断流验证](docs/validation/2026-12-20-laser-recovery.md) · [VINS 复核与回高](docs/validation/2026-12-20-laser-recovery.md#气压漂移后的原地修正) · [联合仿真](sim/laser_dropout.py) · [专项测试](tools/laser_hold_test.py) |
| 激光主高度、短草地滤波与穿环交接 | [首版验证](docs/validation/2026-12-17-laser-primary.md) · [早期辅助方案](docs/LASER_HEIGHT_DESIGN.md) |
| 四航点耗时、连续旋转估算、运动模糊测试、照片检测与闭环仿真 | [2026-12-15 验证记录](docs/validation/2026-12-15.md) |
| 起飞到穿环的测试覆盖、红点侧视、1–10 m 模拟检出率与边界 | [侧视和覆盖评估](docs/validation/2026-12-15-reddot.md) · [数值结果](docs/validation/reddot_photo_sweep.csv) |
| 开发约束、模块地图、改动后的检查命令 | [开发指南第 0 节及 A/B 节](docs/DEV_GUIDE.md) |
| 启动、标定与双端同步 | [README](README.md) |
| ROS / ZMQ、日志、现场档案、机载巡逻与模拟场景 | [接口文档](docs/INTERFACE.md) |
| 下视测距、离地保护和后续 GNSS 设计 | [TFmini Plus](docs/TFMINI_PLUS.md) · [高度保护](docs/HEIGHT_PROTECTION_TASK.md) · [导航传感器设计](docs/NAV_SENSORS.md) |

## 协作约定

- 新分支按用途命名，如 `feat/dock-follow`、`fix/patrol-review`、`test/reddot`。三维场景仿真单独在本地仓库开发，不推送到 GitHub。详见[项目记忆](docs/PROJECT_MEMORY.md#开发与同步边界)。
- 用中文沟通。现场时间有限，优先检查网页档案能否解决问题，说明生效值、适用模式和验证方法。区分静态校验、离线仿真与实机结果。
- 修改代码前读开发指南第 0 节。机载兼容 Python 3.8，保留飞行层与 OpenCV 的依赖边界、模式隔离和双端版本检查。涉及实机配置时核对机载版本与生效档案。
- 离线检查用 `--dry-run`。实飞入口去掉该参数后可能进入解锁和起飞流程。网页预览不检查实时机况。
- 新的场测结论或决策写入[项目记忆](docs/PROJECT_MEMORY.md)。详细数据按日期存入 `docs/validation/` 并在这里补链接，注明版本、条件和证据来源。尚未采用的建议保留为候选项。
