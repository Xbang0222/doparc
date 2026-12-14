# 参与开发

这里介绍开发环境、版本管理、测试与搜索配置。修改研究结论前，请先读[实录评测](docs/10-实录评测.md)和[复现步骤](docs/11-计算与复现.md)。
代码是怎么组织的，请看 [docs/06-架构.md](docs/06-架构.md)。

---

## 1. 开发环境

推荐在全新 Linux 计算节点上使用 Git、make、uv、Python 3.12、FFmpeg 和 ffprobe。服务器验收覆盖 Python 3.10 到 3.13。无 GPU 和 Rust 也能开发。首次交接、浏览器依赖和常见问题见[维护与交接](docs/12-维护与交接.md)。

```bash
make setup-locked
.venv/bin/dopgeo doctor --require web
make check
```

`make setup-locked` 从 [uv.lock](uv.lock) 安装当前平台对应的开发、研究和浏览器 Python 依赖。变更依赖时同步检查 `pyproject.toml` 与锁文件。需要兼容 pip 时可用 `make setup`，该命令单独解析版本，未包括浏览器依赖。提交钩子可用 `pre-commit install` 安装。

### 选择对应的检查

| 命令 | 检查内容 |
|---|---|
| `make check` | Ruff、Git 文件范围、文档链接、版本、汇总复现及 CPU 回归 |
| `make ci` | 在自备服务器或 Colab 运行隔离的四版本 CPU 矩阵，见[服务器验收](docs/12-维护与交接.md#服务器验收) |
| `make cpu-test` / `make cov` | CPU 离线测试 / 带覆盖率的测试 |
| `make source` | 从干净的 Git 提交生成含校验清单的[源码包](docs/12-维护与交接.md#只有源码包)，去除历史和本地输出 |
| `make handoff` | 隔离安装 wheel、生成合成报告、浏览器验证与离线交接包。先运行 `.venv/bin/python -m playwright install --with-deps --only-shell chromium` |
| `make native-check` | 构建可选 [Rust 扩展](native/README.md)，核对 NumPy 一致性 |
| `make gpu-check` | 需要 NVIDIA 设备及驱动对应的 CuPy。缺少可用 GPU 时失败 |
| `make overview` / `make check-overview` | 从匿名汇总生成或核对离线研究报告 |
| `make fmt FILES=tests/test_endpoints.py` | 只修复并格式化指定文件 |
| `make reproduce-quick` | 复现参考案例，需联网下载约 4 GB，仅在已授权节点运行 |
| `make clean` | 删除构建、缓存和覆盖率产物，保留 `data/`、`runs/` 与 `.venv/` |

`make` 可列出所有目标。默认测试用 `nice -n 10` 降低优先级。需要原优先级时可设置 `NICE=`。

## 2. 分支和提交规范

### 2.1 分支

- 不要直接在 `main` 上改。从最新的 `main` 拉一个分支，名字用"类型/简短描述"：
  - `feat/wind-model`、`fix/trace-snapping`、`docs/architecture`、`test/store-regression`、`chore/ci-cache`
- 一个分支只做一件事，做完开 Pull Request。附上服务器的测试版本、用时、通过数和跳过原因。核对后再合并。

### 2.2 提交信息

用 [Conventional Commits](https://www.conventionalcommits.org/zh-hans/v1.0.0/) 格式：**标题用英文，正文用中文**。

```
fix(score): snap trace points to the nearest grid time

TraceScorer 之前每格保留第一个点，0.125 s 间隔的描线会错位半步。
改成每格取离网格时刻最近的点。会改变 runs/ref_pair 的数值，已重新跑过参考结果。
```

常用类型：

| 类型 | 什么时候用 |
|---|---|
| `feat` | 新功能（新子命令、新打分方式、新配置项……） |
| `fix` | 修 bug |
| `perf` | 只为变快 / 省内存，不改结果 |
| `refactor` | 改结构，不改行为 |
| `test` | 只改测试 |
| `docs` | 只改文档 |
| `build` / `ci` / `chore` | 依赖、打包、CI、杂项 |

几条约定：

- **一个提交只做一件逻辑上的事**。比如"改算法"和"顺手格式化"要分成两个提交，方便审查和回退。
- 正文说清楚**为什么**改，以及**会不会改变搜索结果**。影响参考结果时，在受控节点重跑并说明哪些指标发生变化。
- 不要提交 `data/`、`runs/`、`logs_colab/`、`artifacts/`、`.venv/` 和缓存。只将经过审核的匿名汇总放在 `results/`。

### 2.3 代码风格

- 代码注释、文档字符串、文档都用**中文**，风格和现有代码一致：先用大白话讲清楚在干嘛、为什么，再写细节。
- 行宽 120，Python 3.10 语法（不要用 3.11+ 才有的标准库或语法；需要时像 `pipeline.py` 里的 `tomllib` 那样做兼容）。
- lint 规则在 `pyproject.toml` 的 `[tool.ruff]` 里，每条忽略都写了原因。提交前 `make lint` 必须通过。

### 2.4 排版

在新写和修改的文件上检查排版。旧模块尚未统一格式，请把大面积格式化与算法变更分开。用 `git diff --check` 和 `git diff --cached --check` 检查空白变化。

## 3. 运行测试

```bash
make test                                   # 离线，可用时包括 GPU
.venv/bin/python -m pytest tests/test_store.py -q          # 一个文件
.venv/bin/python -m pytest -k polish -q                    # 名字里带 polish 的
make cov                                    # 带覆盖率
```

### 3.1 测试的原则

- **完全离线**。`tests/conftest.py` 在 socket 层拦截了联网：测试一联网就报错。
  确实需要联网的测试，加 `@pytest.mark.network` 标记，默认会跳过，用 `pytest -m network` 单独跑。
- **可重复**。测试不读取 `data/` 里的真实录音。改动期间先跑相应模块的测试，提交前跑完整回归。只验证 CPU 时显式用 `-m "not gpu and not network"`，显卡上另用 `DOPGEO_REQUIRE_GPU=1 python -m pytest -m gpu`，并确认没有跳过。
- **用已知真值的合成数据**。`tests/synth.py` 能造出：直线飞行的飞机和对应的 ADS-B parquet、
  用物理模型算出的"完美"描线、画出来的频谱图、常数海拔的地形瓦片。新测试尽量复用它。
- 测试里用到 `search._G` 的，请用 `search_globals` 夹具，测完自动恢复，不会影响别的测试。

### 3.2 测试文件对照

| 文件 | 测什么 |
|---|---|
| `test_geo.py` | 坐标转换往返、距离精度 |
| `test_audio.py` | 分块 STFT 和一次性 STFT 结果一致、白化、自动描线 |
| `test_physics.py` | 多普勒物理（推迟时间、直线模型拟合） |
| `test_score.py` | 打分器：真值处误差为 0、偏离后变差 |
| `test_store.py` | 航班仓库，含 `samples()` 各列对齐的回归测试 |
| `test_adsb.py` / `test_flights.py` | 数据准备链路：分片 tar → parquet → `FlightStore` |
| `test_dem.py` | 地形瓦片解码、插值、下载重试（下载被替换成假的） |
| `test_search.py` | 搜索漏斗的各个环节 |
| `test_bench.py` | 合成基准：出题可复现、真值通过静音检查、合成录音频率和模型一致、判卷指标 |
| `test_e2e_synthetic.py` | **端到端**：合成场景上 `polish_pair` 找回真值位置和声速，95% 区域包含真值 |
| `test_pipeline.py` | 配置解析（会自动检查 `configs/` 里的每个文件），完整跑一遍双事件 / 单事件搜索 |
| `test_verify.py` / `test_cli.py` | 反向验证、命令行 |
| `test_endpoints.py` / `test_media_analysis.py` | 原始媒体、首尾频率和拒答行为 |
| `test_external_cases.py` / `test_screen_transfer.py` / `test_passage_selection.py` | 真实样本判分、去重、负例和封存规则 |
| `test_dispatch.py` / `test_relay.py` / `test_monitor.py` | 任务回收、重复结果、网页快照与会话状态 |
| `test_recording_api.py` / `test_studio.py` / `test_timestamps.py` | 录音导入、网页和共同时间规则 |
| `test_architecture.py` / `test_research_tools.py` | 模块边界、可选依赖与导入行为 |
| `test_native.py` / `test_gpu.py` | 加速后端、边界值与结果一致性 |
| `test_tree.py` / `test_bundle.py` | 提交范围、交接目录与校验清单 |

### 3.3 发现 bug 但暂时不修

写一个能复现它的测试，标成 `@pytest.mark.xfail(strict=True, reason="……")`，reason 里用中文写清楚原因和影响。
`strict=True` 的意思是：等哪天 bug 被修好，这个测试会"意外通过"并报错，提醒你把标记去掉。

---

## 4. 添加新的搜索配置

搜索的所有参数都在 `configs/*.toml` 里。最简单的办法是**复制一个现有的改**：

| 想做 | 从哪个复制 |
|---|---|
| 双事件（不知道录音时间） | `configs/ref_pair.toml`（全美）或 `configs/ref_pair_nyc.toml`（小范围，几分钟出结果） |
| 单事件 + 知道大概时间 | `configs/ref_single.toml` |
| 大内存机器上追求精度 | `configs/ref_pair_hq.toml` |

### 4.1 各个段落

| 段 | 内容 | 要点 |
|---|---|---|
| `[audio]` | 录音路径、采样率、FFT 窗口 `win_s`、帧间隔 `hop_s` | 配置里所有路径都相对于**运行命令时所在的目录**（一般是仓库根目录），不是配置文件所在目录 |
| `[adsb]` | parquet 路径、UTC 时间范围、可选 `bbox = [纬度下限, 纬度上限, 经度下限, 经度上限]` | 知道大致州/城市时写 `bbox`，快很多、省很多内存 |
| `[dem]` | 地形缓存目录、`zoom`；可选 `zoom_refine`（细化阶段用更细的地形）；或 `flat_m`（假设平地） | |
| `[search]` | 声速 `c`、网格 `grid_m`、时间差容差、静音过滤、`workers` 等，对应 `search.SearchConfig` | 未识别的参数会直接报错。先核对参数拼写和当前版本 |
| `[[event]]` | 每条曲线一段：`t_cpa`、`f0`、`v_range`、`d_range`、`window`、`band`、`harmonics`，可选 `trace` | 数值来自 `dopgeo fit`，也可以写 `fit = "xxx.json"` 直接引用它的输出（配置里写的值优先）；**范围宁宽勿窄**，漏斗任何一步删掉正确答案就找不回来了 |
| `[time]` | 只有单事件需要：`cpa_utc` 或 `recording_start_utc`，加容差 `tol_s` | |
| `[output]` | 输出目录 `dir`；细化 `refine_*`；高精度收尾 `polish`、`polish_top`、`ci_half_m`、`ci_step_m` | 输出目录建议放 `runs/<名字>/` |

### 4.2 检查清单

1. 文件开头用注释写清楚：这是哪段录音、哪两条曲线、运行命令是什么、和哪个配置有什么区别（参考现有文件）。
2. 每个 `[[event]]` 上面注释拟合结果和区间，方便以后核对。
3. `make test`：`test_pipeline.py` 会自动解析 `configs/` 下的每个文件，检查事件数、CPA 在窗口内、区间有序等。
4. 先在小范围（`bbox`）或单进程上试跑，确认结果合理再跑全美。
5. 分享前先检查输出字段。`summary.json` 可能带有原始配置和路径，勿直接提交。按第 6 节重新生成匿名汇总。

---

## 5. 更新版本与说明

把用户可见的行为变化、迁移方法和已知限制写在 [CHANGELOG.md](CHANGELOG.md) 的「未发布」章节。确定版本后，同步调整 [包版本](src/dopgeo/__init__.py)、[引用信息](CITATION.cff)、锁文件和文档里的示例文件名。在新的 Git 检出中执行交接验收，记录版本、提交与检查结果。发布使用 GitHub Releases，仅上传审核过的交接包、源码包、安装文件和校验清单。

## 6. 研究结果如何进入仓库

1. 先写清来源、授权、样本选择、对照、计分方式、时间精度和排除条件。先看过本批结果时，标明是事后诊断。不要用同一批录音的重跑次数增加独立样本数。
2. 匿名输入、判分答案和私人排名分别保管。先封存预测再打开判分文件，保留输入缺失、无候选、未命中和被拒绝的组。
3. `experiments/` 保存方法和脚本，`results/` 保存去标识化指标和摘要。媒体、特征、精确位置、航班、身份、凭证和详细日志都放在非跟踪目录中。详见[报告安全问题](SECURITY.md)。
4. 涉及汇总的变更需同步执行 `make overview` 和 `make check-overview`。网页测试见[计算与复现](docs/11-计算与复现.md)。在变更说明中分开写耗时变化、候选排序变化、正确结果的损失和错误通过次数。
