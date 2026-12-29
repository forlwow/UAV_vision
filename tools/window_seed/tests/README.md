# 单窗离线测试

在仓库根目录运行。第一条覆盖全部分组，第二条只跑同窗关联，第三条只跑人工接管所在的测试文件。第二条的目录名可换成下面任一分组。

```bash
python -B -m unittest discover -s tools/window_seed/tests -t . -p 'test_*.py'
python -B -m unittest discover -s tools/window_seed/tests/association -t . -p 'test_*.py'
python -B -m unittest tools.window_seed.tests.mission.test_window_takeover
```

| 目录 | 从这里查什么 |
| --- | --- |
| [association](association/) | 点击选格、连排窗竞争、边界跟踪、局部框与同格复测 |
| [geometry](geometry/) | 视差、平面、法向、跨帧几何证据及世界窗位 |
| [mission](mission/) | K 交接、等图、制动复核、到位保持与人工接管 |
| [host](host/) | 插件进程、检测窗口、参数与独立包检查 |
| [kit](kit/) | 随巡检组独立观测包交付的观测、引导和接口测试 |

[离线 CI](../../../.github/workflows/offline-ci.yml) 仍从 `tools/window_seed` 递归发现全部用例。新增分组时保留 `__init__.py`，以便 Python 3.11 继续递归发现。

[打包脚本](../pack.py) 将 `kit/` 中清单列出的测试放到压缩包的 `window_observation/` 根目录。新增交付用例时同步修改清单，[打包测试](host/test_pack.py) 会核对文件名。解压后在该根目录运行 `python -m unittest discover -s . -p 'test_*.py'`，无需主仓库。

[单窗联调入口](../../../README.md#单窗定位与抵近) · [E 版九组逐帧核对](../../../docs/validation/2026-12-29-window-refactor.md)
