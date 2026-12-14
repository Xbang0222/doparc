<p align="center">
  <img src="src/dopgeo/web/doparc.png" width="96" height="96" alt="">
</p>
<h1 align="center">Doparc</h1>
<p align="center"><strong>飞机飞过时，录音里的音高变化和真实航迹对得上吗？</strong></p>
<p align="center">
  <a href="README.en.md">English</a> ·
  <a href="https://colab.research.google.com/github/Xbang0222/doparc/blob/main/notebooks/quickstart.ipynb">在 Colab 试用</a> ·
  <a href="https://github.com/Xbang0222/doparc/releases/latest">下载</a> ·
  <a href="native/README.md">独立 Rust 版</a> ·
  <a href="results/README.md">实录评测</a> ·
  <a href="docs/README.md">文档</a> ·
  <a href="docs/12-维护与交接.md">接手开发</a>
</p>

Doparc（声弧）从手机录音、视频或直播回放中找出疑似过飞声，用历史航迹计算对应时刻应当听到的音调，再用没参与拟合的部分复核。[Rust 命令行](native/README.md) 能独立筛录音并生成离线图表。[Python 研究工具](src/dopgeo/api.py) 负责航迹核对、联合校时和实验评测，可用 [CUDA](src/dopgeo/retrieval/cuda.py) 批量搜索。

<p align="center"><img src="docs/assets/flyover.png" width="100%" alt="同一段合成过飞声，左图是音频频谱，右图叠加由航迹预测的下降音调"></p>

*同一段 32 秒合成音频。左图的亮带来自音频，右图的橙色虚线来自预测。可在[离线演示](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/doparc-0.5.0-handoff.zip)中切换预测线，查看两端的留出片段。*

> **研究边界**　声音和航迹能互相印证，仍可能认错飞机。普通环境录音的全国盲搜还不可靠。请只分析获准使用的材料，勿用于追踪个人或单独判断视频真伪。

## 先跑通一个例子

| 你想做什么 | 从哪里开始 |
|---|---|
| 想用自己的录音快速试一次 | [打开 Rust 云端初筛](https://colab.research.google.com/github/Xbang0222/doparc/blob/main/notebooks/screen.ipynb)，点「全部运行」。第 2 步切换到「从设备上传」即可选音视频、看曲线和下载报告 |
| 想看结果，不想装软件 | [下载离线包](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/doparc-0.5.0-handoff.zip)，解压打开 `index.html`，里面有合成对照和 27 项实录对照 |
| 在 Linux 快速筛录音 | [下载独立 Rust 程序](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/doparc-0.5.0-linux-x86_64)，分析媒体需要 FFmpeg。支持音视频、批量文件和交互式 HTML 报告 |
| 在云端看声音和航迹怎么对照 | [打开研究版 Colab](https://colab.research.google.com/github/Xbang0222/doparc/blob/main/notebooks/quickstart.ipynb)，连接标准 CPU 运行时，点「全部运行」。兼容的运行时会启用 Rust。首次只处理合成音频 |
| 检查一段录音或视频 | [录音指南](docs/02-录音指南.md)介绍只检查声音、已知区域核对和多次过飞联合分析 |
| 复现或改代码 | [源码包](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/dopgeo-0.5.0-source.zip) · [接手步骤](docs/12-维护与交接.md) · [架构](docs/06-架构.md) · [贡献指南](CONTRIBUTING.md) |

## 只检查声音 · Rust

在 Linux x86-64 服务器把[程序](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/doparc-0.5.0-linux-x86_64)下载为 `doparc`，可用 [SHA256SUMS](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/SHA256SUMS) 核对。合成演示无需安装其他软件。处理自己的文件需将 FFmpeg 加入 PATH。

```bash
chmod +x doparc
./doparc demo --html --out demo.html
./doparc scan recording.mp4 --recover-short --html --out review.html
```

在浏览器中打开报告，切换拟合线和候选片段。用 `--json` 可输出结构化结果。其他平台可从仓库根目录运行 `make rust` 构建，详见[独立程序指南](native/README.md)。

同一批 40 段公开录音，四路并行时，Python 参考流程的中位用时为 17.21 秒，独立版为 5.98 秒。两者都选中 39 段、跳过 1 段。这是[声音初筛对照](docs/13-性能复测.md#独立录音初筛)，没有进行定位。

## 核对航迹、运行实验 · Python 与 CUDA

准备 Python 3.10–3.13 和 uv。导入媒体和使用网页还需要 FFmpeg 与 ffprobe。

```bash
git clone https://github.com/Xbang0222/doparc.git
cd doparc
uv sync --locked --python 3.12 --extra fast --extra web
. .venv/bin/activate
dopgeo doctor --require web
dopgeo demo --out artifacts/demo
```

打开 `artifacts/demo/index.html`，对照两次合成过飞和纯背景。合成演示不下载真实录音或航迹。没有 uv 时，可在新的 Python 虚拟环境里使用 `python -m pip install ".[fast,web]"`。安装包和开发依赖见[交接说明](docs/12-维护与交接.md)。

**启用 Rust**　[下载 Linux x86-64 扩展](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/dopgeo_native-0.2.0-cp310-abi3-manylinux_2_34_x86_64.whl)，在上面的虚拟环境执行以下命令。其他平台见[源码构建](native/README.md)。可用 NumPy 直接运行。两条计算路径的对照结果见[实测记录](docs/13-性能复测.md#独立录音初筛)。

```bash
uv pip install ./dopgeo_native-0.2.0-cp310-abi3-manylinux_2_34_x86_64.whl
dopgeo doctor --require native
```

### 分析自己的文件

```bash
dopgeo analyze recording.mp4 --out artifacts/check
```

将文件名换成获准分析的媒体。结果在 `artifacts/check/index.html` 和 `analysis.json`。没有时刻时只评声音。有可信的时钟再按[录音指南](docs/02-录音指南.md)准备航迹。每次运行使用新目录。需要浏览器操作时，在具备桌面的分析机运行 `dopgeo serve --open`。服务只监听回环地址。

<p align="center"><a href="docs/02-录音指南.md"><img src="docs/assets/studio.png" width="870" alt="dopgeo 录音分析页，提供声音检查、区域核对和同址多次过飞三种模式"></a></p>

### 在 Python 里调用

```python
from dopgeo.api import analyze

audit = analyze("recording.mp4", "artifacts/python-check")
print(audit["selected"])
```

[API](src/dopgeo/api.py) 还提供 `prepare_days`、`options`、`Area`、`ClockPlan` 和 `recording_schema()`。参数、单位和返回字段见[程序接入](docs/14-程序接入.md)。媒体报告默认隐藏精确位置和飞机标识。频谱仍可能泄露录音信息，请先阅读[分享边界](SECURITY.md)。

## 如何判断结果

“12 / 19”表示 19 组同址录音中有 12 组的第一候选距参考点不超过 1 公里。所有可判分组都在分母里，未出候选也计入。通过内部复核、找对飞机和位置命中各自计数。

| 实录与条件 | 第一候选在 1 公里内 | 怎样解读 |
|---|---:|---|
| [手机原声，已知时刻，两段一组](experiments/us50/PROTOCOL.md) | 12 / 19 | 来自两个地点。12 个命中都未通过内部复核，20 次错时中有 1 次误放 |
| [日食声景，自动选段](experiments/field/PROTOCOL.md) | 1 / 82 | 不能从站点附近有航迹推断录音里一定能听到飞机 |
| [芝加哥，换日复测](experiments/regional/HOLDOUT.md) | 0 / 108 | 18 个站点各重复六天。四段联合为 1 / 108 |

[完整结果](results/README.md) · [指标解释](docs/10-实录评测.md) · [与 dopplerprint 同题对照](experiments/paired/PROTOCOL.md) · [CSV](results/overview/field.csv) · [JSON](results/overview/summary.json)

## 计算与工程

- **入口**　[Python 核心](src/dopgeo/)、[命令行](src/dopgeo/commands/)和[网页](src/dopgeo/web/)分层维护。运行时不依赖实验脚本或本机目录。
- **加速**　[Rust 核心](native/core/)由独立命令和可选 Python 扩展共用。[CUDA](src/dopgeo/retrieval/cuda.py)负责并行搜索。缺少扩展可沿用 NumPy，显式要求 GPU 时若不可用会报错。
- **调度**　[多机复测](docs/13-性能复测.md)记录单机、双机、分发与断线恢复。首次分发开销可能抵消双机收益，多轮实验可按校验值复用数据。
- **验证**　开发环境执行 `make setup-locked` 和 `make check`。`make ci` 在自备服务器或 Colab 上隔离检查四个 Python 版本。浏览器、Rust 和 CUDA 验收见[服务器测试](docs/12-维护与交接.md#服务器验收)。

## 来源与引用

本项目受 [colsto 的演示](https://www.youtube.com/watch?v=UytYrhYLOKI) 启发，按公开视频独立实现。研究数据与原作者演示分开。使用了 [ADSB.lol](https://www.adsb.lol/docs/open-data/historical) 的历史航迹、[Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) 和 [AircraftWitness](https://github.com/nyu-kr/aircraftwitness/tree/9dacbaaa8363a267dd5674429410fb4904f21b1c) 的公开目录。各数据许可、署名及适用范围见[实录评测](docs/10-实录评测.md)。

引用软件时请记录 [CITATION.cff](CITATION.cff) 和实际使用的提交号。另请分别引用所用数据。代码供学习研究。当前版本未另行授予通用开源许可。请勿用来定位或跟踪他人。

[更新日志](CHANGELOG.md) · [开发指南](CONTRIBUTING.md) · [安全报告](SECURITY.md)
