# 更新日志

本项目所有值得注意的改动都记在这里。

格式参照 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## 未发布

- 新增 [Rust 云端初筛](https://colab.research.google.com/github/Xbang0222/doparc/blob/main/notebooks/screen.ipynb)，在 Colab 选音视频即可查看和下载报告。支持多选、取消和已有文件。通过固定 SHA-256 核对独立程序。

## 0.5.0 · 2026-12-14

- 新增 [Rust 独立命令](native/README.md)。`doparc demo` 可在没有 Python 或 FFmpeg 时运行。真实录音和视频使用 FFmpeg。支持批量并行、JSON 和可切换拟合线的离线 HTML。
- 计算库、命令行与 Python 绑定拆分成三个 Cargo 包。扩展 0.2.0 保留原有调用接口，增加 `dopgeo.api.scan_pcm`。优化音调路径边界处理，使用同输入数组和真实录音进行对照。
- 增加[四轮初筛对照](docs/13-性能复测.md#独立录音初筛)，公开用时和数值差异。研究套件的检索与判分规则保持原样。
- 在线 Colab 笔记本校验固定安装包摘要，兼容环境默认启用 Rust，也可以关闭进行对照。

## 0.4.0 · 2026-12-14

### Doparc 首次公开发布

- 展示名改为 Doparc（声弧）。命令、Python 导入和结果格式沿用 `dopgeo`。
- [云端快速试用](https://colab.research.google.com/github/Xbang0222/doparc/blob/main/notebooks/quickstart.ipynb)、[版本下载](https://github.com/Xbang0222/doparc/releases/latest)和双语说明提供独立入口。源码从本版开始公开，早期实验中的短提交号仅供辨认基线。
- 在自备服务器或 Colab 执行 `make ci`，隔离环境并保存分版本验收记录。

### 接手、计算和发布检查

- 增加 [交接指南](docs/12-维护与交接.md) 和 `dopgeo doctor`。顶层命令、媒体、航迹、研究和检索参数分组，帮助和版本只依赖标准库。录音、配置及研究脚本统一要求时间带时区。旧的无偏移时间请补齐真实时区。
- 可选 [Rust 扩展](native/README.md) 支持音调跟踪和频谱查表。CUDA 单音搜索分组归约、延迟主机回传。测量了 A100 和 L4 的并发配置与单机、双机整批用时，详见[实测与复现](docs/13-性能复测.md)。
- 双机调度可在第一台 Colab 工作机上运行。新增长录音优先、输入摘要固定和可复验的时间窗缓存。修正采样点时长的浮点往返误差以及纯声音网页入口未传递并行度的问题。
- 双事件、单事件、日期检索和合成基准通过 `spawn` 创建独立 CPU 进程，以只读映射共享数值大列。几何进程不接收 GPU 打分矩阵。配对候选按确定顺序收集，等分时可能与旧版异步完成顺序不同。
- 修复缺失候选的隐式类型转换及中文字体缓存过期的问题。
- 统一诊断、双事件搜索和合成基准的版本来源。源码解压在另一仓库内时不再误记外层提交号。`DOPGEO_GIT_REV` 仅识别 7 至 40 位十六进制提交号。
- 新增随包分发的[录音报告规范](docs/14-程序接入.md) 和 `recording_schema()`。程序调用可传有时区的 `datetime`。
- 离线研究包加入可直接运行的 Colab 笔记本。首次试验只需随包的 wheel，默认跳过个人录音。校验值不符时停止安装。
- 新增 `make source`，按干净提交导出含校验清单的源码包。接收方无需 Git 就能检查文件、复现汇总和重新构建交接包。构建时逐项比对运行时代码，拒绝混入额外脚本。
- 在全新隔离环境实装 wheel 并用浏览器验收。版本页提供离线研究包及独立 Linux 原生扩展。增加提交范围、敏感结果字段、文档链接和引用版本检查，移除当前检出中的历史运行产物与硬编码基线坐标。
- 保留原语义的 Python 回退和同输入对照。速度验证和识别准确率分开报告。普通环境录音盲搜的局限见[实录评测](docs/10-实录评测.md)。

### 统一接口、本机网页、索引提速与同题对照

- 收拢公开入口到 [dopgeo.api](src/dopgeo/api.py) 与 [commands/recordings.py](src/dopgeo/commands/recordings.py)，新增 `dopgeo serve`（仅监听本机的交互分析网页，任务结束自动清理上传音频并隐藏私有排名）和 `dopgeo prepare`（一键建库或离线转换时间分块索引）。`analyze` 现统一支持 `--near` 单文件区域核对、`--fetch` 按需建库与 `--workers` 并行选段。
- 新增按分钟聚合的航迹存储布局 [layout.py](src/dopgeo/layout.py) 与 `spawn` 受控并行选段 [scan_pool.py](src/dopgeo/scan_pool.py)。同台 L4 上 18 段单文件查询中位数从 5.96 秒降至 2.07 秒（仅换索引）/ 2.26 秒（新入口含解码与报告），120 次单段/拼接/连续重放与重构前逐条一致；10 份长录音 4 进程并行选段从 78.3 秒降至 38.3 秒且摘要完全一致。
- 统一全部实验模块为显式包路径导入并延迟加载 GPU/Web 依赖，新增架构分层、索引布局、网页适配、同题评分与并行选段测试。
- 在固定协议下完成与 `dopplerprint`（`c271b82c`）的同题对照（单段 40 份、拼接 10 份、连续野外 10 份及同机建库/查询计时），并将交互对照页集成到 `results/overview/index.html`（`dopgeo.overview/6`）。

### 直接导入与研究复核

- 新增 `analyze`、`search-wide`、`search-day`、`demo` 和 `study`。音频和视频可以直接导入，允许缺少时间，允许共享延迟。网页显示实测频谱、预测曲线和留出的开头、结尾。
- `analyze --recover-short` 可在低于阈值的录音内补查局部降调，保留完整波形、校时与首尾检查。四文件原声、AAC 和模拟直播分别复核。
- 研究报告增加关键对照、不同机型的选段、录音所在位置的航迹核查。网页可离线浏览，支持小屏和 CSV 下载。
- [跨来源研究](docs/10-实录评测.md)分开记录信号检出、候选覆盖、位置、航班、复核和错时。加入合成波形、理想描线、异地曲线、原声重放及独立来源对照。
- 新增[离线实验总览](results/overview/index.html)及 CSV、构建校验、匿名化边界、显卡与多机性能记录。支持进程丢失后的任务回收，网页停止轮询已结束节点。
- 修正了跨日多次过飞对照的时间方向，披露首版近飞选段文档与实际窗口数量的差异，并按 7 窗补测。四段交叉配对另按实际同址数判分。
- `fine`、`carrier-fine` 和首尾频率检查用于对照。大范围检索仍有错误放行，`analyze` 公开输出保持不确定，默认不写私人排名。

### 共同延迟、GPU 加速和独立实录

- 新增 `search-joint`、原始频谱匹配、斜距和航迹覆盖检查、保留片段核验。旧合并命令标记为探索性，修复零残差与仅有粗筛列的输入。
- 单事件搜索复用时刻表，CPU 并行准备几何，主进程 GPU 扫描描线和亮度。新增按显存预算分块与 GPU 速度–斜距拟合。
- 增加真实外部样本的预测与判分脚本、批次对照、网页遥测和[复现步骤](docs/09-联合搜索与独立验证.md)。

### Added

- **多条半截曲线 + 精确录音时间**（`docs/03` 第 11 步）：
  - `[time] cpa_tol_s`：CPA 时刻的不确定度和时钟误差（`tol_s`）分开。半截曲线的 t_cpa 拟合不准时放宽粗筛，
    曲线仍按精确的录音开始时间钉住打分；不写时等于 `tol_s`，老配置不变。
  - `[search] single_keep_coarse`：单事件搜索把没进精细打分的候选点也带着粗打分误差写进 `candidates.parquet`。
  - `dopgeo combine-single`（`src/dopgeo/combine.py`）：几次单事件搜索按全球网格对齐，用似然
    `Σ n_e·ln(rms_e²/best_e²)` 排序，报告 95% 区域的格子数、范围、飞机组合和 5 km 外的第二名；
    一条不是飞机的线按封顶计，不会把结果拉走。`search-single` 的 `summary.json` 新增 `trace_seconds`（有效点数）。

- **速度–斜距山谷漏斗**（`gate = "band"`，`doppler.VDBand` / `doppler.fit_vd_band`）：一条多普勒曲线常常分不清
  "快而远"还是"慢而近"，直线拟合的自助法区间只反映噪声，真值经常落在区间外（合成基准实测）。
  - `fit_vd_band` 在 (v, d) 网格上做剖面拟合（f0 闭式解、CPA 时刻扫描 + 抛物线细化），
    允许 rms ≤ rms_min + max(tol·rms_min, floor)；利用 (k·v, k·d, k·c) 曲线不变的性质按声速范围（默认 325–355 m/s）展开。
  - 漏斗 ②④⑤ 改成按**每架飞机自己的 ADS-B 地速**查允许的斜距（`EventSpec.v_ok / d_bounds / vd_ok`），
    双事件、单事件搜索都支持；`TraceScorer` 的 f0 允许范围自动放宽到山谷的 f0 范围。
  - `dopgeo fit` 把山谷写进 `_fit.json`（`vd_band`），图里多一张山谷热力图，并给出 `gate = "band"` 的配置写法；
    新参数 `--band-tol`、`--band-floor`、`--c-range`。默认仍是矩形漏斗（`gate = "box"`），老配置不受影响。
  - **容差按校准定**：默认 `tol = 1.0`、`floor = 1.0 Hz`（"不超过最佳的 2 倍、或多不到 1 Hz"）。800 个模拟事件里，
    直飞的飞机 100% 保住真值、轻微机动 93%；初版 0.3 / 0.15 Hz 只考虑了噪声，太紧（`scripts/calib_band.py`，
    `docs/08` 第 7 节）。`fit_vd_band` 拆成 `vd_profile`（剖面拟合）+ `band_from_profile`（划山谷），换容差不用重算；
    默认网格加密到 1 m/s × 301 个斜距。
- **防护评测**（`docs/07` C8）：`dopgeo degrade` 给录音加白/粉红/褐色噪声、MP3/Opus/AAC 压缩、限带宽、变速、变调
  （`src/dopgeo/degrade.py`）；`scripts/robustness.py` 对每种处理重新描线、拟合、纽约周边搜索并和参考答案比。
- `scripts/bench_run.sh`：一套题按漏斗版本逐题跑 `search-pair`，可分机器（`PART=i/n`）、可断点续跑。
  `TIMEOUT=秒` 给每次搜索一个时间预算（超时写 `timeout_<版本>.txt`，判卷算"没找到"）；`REVERSE=1` 倒着跑，
  `skip_<版本>` 文件让多台机器抢同一份题时互不重复；用时写进 `seconds_<版本>.txt`。
- `scripts/ablation_report.py`：同一批题逐题配对比较矩形漏斗和山谷漏斗（准确率、超时、布点数、同机用时）。
  第一轮结果（`runs/ablation/`，`docs/08` 第 8 节）：42 道全美合成题、每次搜索限时 900 s，
  Top-1 矩形 22 / 山谷 27，结论不一致的 6 道里山谷对 5 道，同机用时只多约 5%。
- `dopgeo trace --harmonic N`：描 N 倍谐波（基频被高通 / 电话带宽切掉时用），框和锚点按谐波上看到的频率写，
  输出自动 ÷N 换算回基频；配置里该事件写 `harmonics = [N]`，亮度打分就看谐波。
- `dopgeo bench make --jobs N`：N 个进程并行出题，结果和串行**逐字节相同**（每道题只由 (seed, 第几次抽样) 决定，
  按抽样顺序收题，多出来的题删掉、不计入统计）。GPU 机器自己重出一套题比从别的机器拷几 GB 快得多。
- **单事件搜索**：报进度（每 10%），航迹长的先跑；新配置 `configs/ref_single_band.toml`（山谷模式 + 干净描线），
  结果和分析写进 `docs/03` 第 10 步（一条曲线 + 大概时间在全美有几百个同样好的候选）。
- **基准出题改进**：
  - 默认每题出两份配置（`--gates box,band`：矩形 `config.toml` / 山谷 `config_band.toml`），同一批题做消融对比；
    `truth.json` 新增 `funnel_ok_by_variant`、`model_rms_hz`，判卷按版本分别统计"漏斗包含真值"。
  - 不出"不像飞过"的题：真值曲线偏离直线模型超过 `--max-model-rms` × σ（默认 1×）就换一个场景
    （第一批题里抽到过 2 分钟转 900 多度的绕圈飞机）。
- 论文路线图新增 **C9 声学时空认证**（核实视频"声称的地点和时间"，反伪造），见 `docs/07` 第 3.5 节。
- **合成真值基准**（`dopgeo bench make` / `dopgeo bench score`，`src/dopgeo/bench.py`，文档 `docs/08-基准测试.md`）：
  用真实 ADS-B 航迹出"答案已知"的双事件题目，批量检验搜索的准确率、排名可靠性和 95% 置信区域覆盖率。
  - 出题：随机挑一架低空非喷气机 A，在航线旁 300–4000 米放听者；找 5–30 分钟后最早飞过的另一架非喷气机 B；
    真值必须通过和搜索**同一个**静音检查（`search._silence_mask`），拒绝率写进 `manifest.json`。
  - 合成 8 kHz 录音（基频 + 2 倍谐波，频率来自 `modeled_curve`，随机真实声速和基频，幅度随距离衰减，加宽带噪声）；
    描线默认是真值 + 高斯噪声，`--trace-mode audio` 用仓库的描线器；像用户一样拟合并按文档规则放宽范围。
    配置里除了日期不含任何答案；bbox 中心随机偏移，可选部分题额外出全美版（`--conus-frac`）。
  - 同一 seed 逐字节可复现；`configs.txt` 列出所有配置，方便服务器上循环跑。
  - 判卷：每题 Top-1 是否正确、定位误差、真值是否在 95% 区域内、区分度、录音开始时间误差、声速误差、
    真值在 `best_per_pair.csv` 里的排名；汇总 Top-1 正确率、误差中位数 / 90 分位、覆盖率（都带 Wilson 区间），
    写出 `metrics.csv`、`metrics.md`、`metrics.json`。
- **高精度模式**：在网格搜索的结果上再"拿放大镜细看"一步（漏斗第 ⑨ 步，配置 `[output] polish = true` 开启）。
  - `search.polish_pair`：从网格最佳点出发，用 Nelder-Mead **连续优化位置（东西、南北偏移）和声速**，
    目标是锁定描线误差。声速当未知数一起拟合，因为真实的"有效声速"受气温和风影响，事先不知道。
  - `search.confidence_region`：在最优点周围算描线误差地图，给出近似 **95% 置信区域**
    （剖面似然，Δχ² ≤ 5.991；有效样本数 = 描线总时长 / FFT 窗口长度）。
    结果写进 `confidence.parquet`，面积、等效半径、是否碰到计算边界写进 `summary.json` 的 `confidence95`。
  - 新输出：`polished.csv`、`confidence.parquet`；`summary.json` 新增 `c_fit`、`confidence95`。
- **描线误差锁定打分**：事件配置了 `trace`（`dopgeo trace` 输出的 CSV）时，用模拟曲线到描线点的
  均方根误差（Hz）打分，f0 比例用闭式最小二乘求解；两事件共用同一个时间偏移 δ（"锁定"）。
  有描线时，各阶段的排名改用描线误差（越小越好），比亮度分区分度高得多。
- `configs/ref_pair_hq.toml`：大内存机器（≥ 48 GB）用的高精度配置——100 米布点、所有候选点精细打分、
  细化前 20 对航班（25 米网格）、细化阶段用 zoom 12 地形、开启连续优化和置信区域。
- `[dem] zoom_refine`：细化和收尾阶段可以用比搜索阶段更细的地形瓦片。
- `dopgeo report-pair 配置`：不重新搜索，只用已有结果重画所有图（换字体、改画图代码之后用）。
  飞机编号按 ICAO 重新对应，结果拷到别的机器上也能重画。
- `confidence.png`：置信区域三联图——只用事件 1、只用事件 2、两者合起来（对应视频 22:20 的"每个事件一张热力图"），
  白线是 95% 区域。
- `dopgeo extract --region`：预设范围 conus（默认）/ alaska / hawaii / canada / europe / japan / australia / world，
  输出文件名跟着范围走。方法本身不依赖国家。
- 出图时没找到中文字体（Linux 服务器常见）会提示一次安装方法。
- **多机分片**：`dopgeo search-pair cfg --shard 0,1,2/5` 只跑 5 份里的第 0、1、2 份，
  `--merge` 把各机器的分片结果合并后继续细化、收尾、出报告。分片按 (两架飞机 ICAO + 起始分钟) 的 CRC32 分配，
  和各机器上飞机编号的顺序无关；合并时检查分片 0..N-1 恰好各出现一次，缺片或重复会直接报错。
- **置信区域把声速也"剖面化"**：95% 区域的每个格点上，声速在最优值 ±`ci_c_span`（默认 6 m/s）内逐 1 m/s 扫描，
  再用抛物线插值取最小值。区域不再假设声速已知，`summary.json` 的 `confidence95` 新增 `c_range_95`
  （声速 95% 范围）和 `touches_c_edge`（声速范围碰到扫描边界时为真，需要加大 `ci_c_span`）。
- **可追溯性**：`summary.json` 新增 `provenance`（版本、git 提交、Python / numpy 版本、CPU 数、开始时间、耗时、完整配置）。
  在没有 `.git` 的机器上可以用环境变量 `DOPGEO_GIT_REV` 指定提交号。
- `summary.json` 新增 `runner_up_ratio`（第二名 / 第一名，越大越好）。
- `runs/ref_pair/`：全美范围双事件搜索的参考结果（真值排第 1，描线误差 0.684 Hz）。
- 工程化：
  - 离线测试（`tests/`），包括一个**已知真值的合成场景端到端测试**：两架直线飞行的飞机 + 已知观测点，
    验证 `polish_pair` 能找回位置（误差 < 30 米）和声速，95% 区域包含真值。整套测试十几秒、全程不联网。
  - 早期测试矩阵覆盖 Python 3.10 / 3.11 / 3.12 / 3.13，跑 `ruff check` 和带覆盖率的 `pytest`。
  - `Makefile`（setup / lint / fmt / test / cov / reproduce-quick / clean）、`.pre-commit-config.yaml`、`.editorconfig`。
  - ruff lint 配置、pytest `network` 标记（默认跳过）、覆盖率配置；开发依赖 `pip install -e ".[dev]"`。
  - 文档：`CONTRIBUTING.md`、`docs/06-架构.md`、本文件。

- **GPU 后端**（`[search] backend = "auto" | "cpu" | "gpu"`，环境变量 `DOPGEO_BACKEND` 可覆盖；
  可选依赖 `pip install -e ".[gpu]"`）：⑦ 精细打分、⑧ 细化、⑨ 连续优化和置信区域的"模拟曲线 + 锁定打分"
  可以在 NVIDIA GPU 上算（CuPy 自定义 CUDA 内核，float64、关掉 FMA、求和顺序照 NumPy），
  **结果和 CPU 逐位相同**。`auto` 没有 GPU 时自动退回 CPU；实际用的后端写进日志和 `summary.json`
  的 `provenance.backend`。没装 cupy 时 `import dopgeo` 和全部 CPU 功能不受影响。
  新模块 `engine.py`（批量打分引擎）、`gpu_engine.py`、`backend.py`；测试标记 `gpu`（没有 GPU 自动跳过）。
  实测和"要不要 GPU"的建议见 `docs/03-操作步骤.md`，设计见 `docs/06-架构.md` §9。

### Changed

- **描线打分快 7.5 倍**：以前对所有时间偏移 δ 都算一遍亮度分（最后只用来显示），现在先用描线误差选出最佳 δ，
  只在这一个 δ 上算亮度。排名结果逐位不变。
- **长配对组拆分**（`[search] group_max_span_s`，默认 240 秒）：在原地绕圈的飞机（训练飞行、直升机）会产生
  跨度几十分钟的配对组，一个组就能拖住一个进程几分钟；拆分后按"最慢的先跑"（LPT）调度，进程不再空等。
- **CPA 只在配对窗口里找**：以前在整段航迹上找最近点，绕圈的飞机会把最近点落在另一圈上，正确候选点被
  "时间差不对"误删。纽约周边测试：长组里通过的点从 7 个变成 3,277 个。
- 细化、收尾优化、置信区域都改成多进程（纽约周边细化 114 秒 → 12 秒）。
- `[search]` 里写了不认识的参数名会**直接报错**（以前静默忽略，写错一个字母就悄悄用默认值）。
- `summary.json` 的 `runner_up_metric` 改成细化**后**的第二名（和第一名同一口径）；
  细化前的数字改名为 `runner_up_pair_metric_prerefine`。
- **单事件搜索**：
  - 每架飞机的计算并行（`[search] workers` 个进程）。
  - 先粗后细：先用 1 秒步长粗算描线误差，每架飞机只精细打分误差最小的 `fine_top_n` 个点。
  - 分块打分，内存和候选点数量无关。
- `pool_map` 改用 `ProcessPoolExecutor`：子进程被系统杀掉时直接报错，而不是永远卡住。
- **搜索漏斗提速，结果逐位不变**（CPU、GPU 都受益）：
  - `doppler.modeled_curve` / `delayed_cpa` 按 x/y/z 分量计算，不再建 (M, T, 3) 数组、不在长度 3 的轴上求和。
  - ④ "离飞机 2 够近"改用 KD 树（离阈值 1 微米以内的点再用 hypot 精确判定），不再算 (点数 × 航迹点数) 的距离矩阵。
  - ⑥ 静音过滤先去掉不可能违规的航迹点（太远、太高、时间对不上），再建 (候选点 × 航迹点) 矩阵。
  - 有描线时，亮度（参考指标）只在选中的 δ 上建模。
- `search.refine_pairs` / `polish_pairs` 取代 `pipeline` 里对 `pool_map(refine_pair / polish_pair)` 的直接调用
  （单对的 `refine_pair` / `polish_pair` 保留）。`_G["traj_t"]` 不再在处理过程中被改写。
- 航班配对抽样时按地速**边抽样边过滤**（`FlightStore.samples(gs_range=…)`），不再先生成全量抽样点，降低内存峰值。

### Fixed

- `vd_profile`（`dopgeo fit` 的速度–斜距山谷）：t_cpa 的抛物线细化以前直接用顶点的预测值。斜距很小、速度很大时曲线接近阶跃，
  误差随 t_cpa 呈尖 V 形，顶点掉到 0 以下，剖面最小值变成 "0.000 Hz"，山谷整个落在这个假最小值上（半截曲线的真实录音上出现过）。
  现在在细化后的 t_cpa 上真算一遍误差、再和格点值取小，报告的误差一定是某条曲线真能达到的。

- 服务器上图里的中文显示成方框：Linux 的 `fonts-noto-cjk` 在 matplotlib 里叫 "Noto Sans CJK JP"，
  `cli` 和 `report` 共用同一份字体列表。
- GPU 后端的描线打分也用山谷放宽后的 f0 范围（合并 GPU 分支时补上）。
- ③ 航班配对在繁忙地区用矩形漏斗时被 OOM 杀掉（基准题，50 GB 内存的机器，单进程 52 GB）：KD 树粗匹配
  先全部攒齐再收紧，`query_ball_point` 的 Python 列表每个匹配约 36 字节。现在每 2 万个查询点一块、当场收紧，
  只保留通过的组合；结果和以前完全相同。

- 单事件搜索一次性给所有候选点打分，会生成 (点数 × δ 个数 × 时间点数) 的大数组。全美 ±90 秒的搜索里，
  遇到绕圈飞的飞机，一个进程能吃到 12 GB，被系统杀掉后整个搜索卡死。现在改成分块计算。
- `TraceScorer` 把描线点吸附到打分网格时，每格保留的是**第一个**点而不是离网格时刻最近的点
  （描线间隔 0.125 秒、网格 0.25 秒，于是每隔一格用的是 0.125 秒之前的频率）。现在取最近的点。
  合成数据上无噪声描线的误差下限从约 0.06 Hz 回到约 0.001 Hz。`runs/ref_pair` 里的旧参考结果是修复前算的。
- Python 3.10 上无法运行：`pipeline.py` 直接 `import tomllib`（3.11 才进标准库）。
  现在 3.10 上自动改用同接口的 `tomli`（已加为 3.10 的依赖）。

## 0.1.0 · 2026-12-01

首个版本：根据视频 *I discovered a sound that leaks your exact location* 的讲解从零独立实现的完整流程。

### Added

- 命令行 `dopgeo`，子命令：`download`、`extract`、`overview`、`zoom`、`trace`、`fit`、`search-pair`、`search-single`、`verify`。
- **ADS-B 数据**：下载 adsb.lol 每日公开数据；流式读取切片 tar 包，多进程解析 readsb `trace_full`，
  只保留美国本土、低空、非地面的点，写成 parquet（另附每架飞机一行的机型 / 发动机类别表）。
- **省内存的航班仓库** `FlightStore`：全美一天约 4000 万个点装进约 1.5 GB 内存，按需切出 1 秒插值航迹；
  速度用 ADS-B 报告的地速 + 航迹角 + 升降率。
- **音频**：分块 STFT 频谱图（一小时录音约 150 MB 内存）+ 白化；Viterbi 自动描线，支持锚点和丢弃时段。
- **多普勒物理**：直线模型拟合速度、斜距、f0、CPA 时刻（自助法给出区间）；
  基于真实航迹、考虑**推迟时间**的精确模型；延迟 CPA 计算。
- **双事件搜索漏斗** ①–⑧：机型过滤 → 速度过滤 → 时空 KD 树航班配对 → 斜距布点 → 精确时间差 / 斜距 / 速度过滤
  → 静音过滤 → 精确建模 + 亮度锁定打分（先粗后细）→ 前几名细网格细化（热力图）。fork 多进程共享内存。
- **单事件 + 已知时间搜索**。
- **地形**：AWS Terrain Tiles（Terrarium）按需下载、缓存、双线性插值；可选平地假设。
- **报告**：散点图、频谱叠加图、热力图、交互地图（`map.html`）、`summary.json`。
- **反向验证** `verify`：已知地点 + 录音开始时间 → 预测录音里其他飞机的曲线并在频谱图上寻找。
- 示例配置 `configs/ref_pair.toml`（全美）、`configs/ref_pair_nyc.toml`（纽约周边）、`configs/ref_single.toml`（单事件）；
  一键复现脚本 `scripts/reproduce_ref.sh`；中文文档 `docs/01`–`05`。
