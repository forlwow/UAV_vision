# UAV_vision 项目索引

本仓库用于 OWL2 / VB09 室外无人机竞赛。任务是搜索并穿过唯一一个内径 1.2 m 的圆环，**只允许识别中间直径随机为 11–20 cm 的红点**。调试阶段允许人工确认，正式比赛不允许。比赛相关工作默认沿 `reddot` 链路排查，保留独立的 `ring` 模式。当前实机已飞过固定航线巡逻，巡逻移交后的抵近和穿环仍待实飞验证。

## 从这里开始

| 需要了解 | 阅读入口 |
| --- | --- |
| MicoVIO 视觉主高与机载入口 | [已保存参数、单源自启、双端部署与预检](docs/validation/2026-12-30-micovio-z.md) |
| 比赛要求、设备现状、用户偏好、已知问题和下一步 | [项目记忆](docs/PROJECT_MEMORY.md) |
| 定位源与双终端 | [VINS / MicoVIO 接口](vb09/flight/localization.py) · [方案 B 飞前控制台检查与飞行定位保护](docs/validation/2026-12-30-window-live.md#2-定位源与边界) · [网页与双终端](docs/validation/2026-12-30-window-live.md#3-网页与两个笔记本终端) |
| 巡检远距 SSH 方向键 | [按键分工、300 秒共用时限与离线复测](docs/validation/2026-12-30-window-live.md#远距键盘接口) |
| 单窗 4 m 实验 | [手持选窗、远距双目和抵近试算](docs/validation/2026-12-30-window-handheld.md) · [实时链路、MicoVIO、接管和现场检查](docs/validation/2026-12-30-window-live.md) · [代码入口](README.md#单窗定位与抵近) · [巡检组接口与 4 m 联调](tools/window_seed/README.md#第一人称选窗和-4-m-抵近) · [当前参数](docs/validation/2026-12-29-window-e.json) |
| 单窗实验与验收 | [横移优先与世界窗位方案（候选）](tools/window_seed/ALIGNMENT.md) · [选中格补角与九组真实插件回放](docs/validation/2026-12-29-window-e-hint.md) · [分组测试](tools/window_seed/tests/README.md) · [拆分后九组回放](docs/validation/2026-12-29-window-refactor.md) · [原 E 版核验和源码清单](docs/validation/2026-12-29-window-restore-e.md) · [历次结论与逐组数据](docs/WINDOW_HISTORY.md) · [下一轮联调](tools/window_seed/APPROACH.md#下一轮联调) |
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
