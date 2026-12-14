# Doparc · 独立 Rust 程序

[独立命令行](cli/src/main.rs)和 [Python 扩展](python/src/lib.rs)共用[信号处理库](core/src/lib.rs)。在服务器上批量筛选过飞声，只需 Rust 程序与 FFmpeg。合成演示连 FFmpeg 也不需要。核对历史航迹、估计时钟误差和重跑研究实验请使用 [Python 研究工具](../README.md)。

[在 Colab 试用](https://colab.research.google.com/github/Xbang0222/doparc/blob/main/notebooks/screen.ipynb)　·　点「全部运行」查看示例，在第 2 步选择「从设备上传」检查自己的录音。Colab 用 Python 管理文件和显示结果。录音分析、拟合和制图均调用下面这个独立程序。

## 不用 Python 跑一次

[Linux x86-64 下载](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/doparc-0.5.0-linux-x86_64) · [校验清单](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/SHA256SUMS) · [性能与误差](../docs/13-性能复测.md#独立录音初筛)

在服务器上的空目录中执行。下载或摘要验证失败时停止。使用源码时可跳到下一节。

```bash
set -eu
url=https://github.com/Xbang0222/doparc/releases/download/v0.5.0
name=doparc-0.5.0-linux-x86_64
curl -fLsS "$url/$name" -o "$name"
curl -fLsS "$url/SHA256SUMS" -o SHA256SUMS
grep -F "  $name" SHA256SUMS | sha256sum -c -
chmod +x "$name"
./"$name" demo --html --out demo.html
```

打开 `demo.html`，对比合成降调声和静音。绿色点表示有信号支持的帧，橙色线是依据这些帧拟合的理想匀速曲线。两条音调可能是同一声源的基频和谐波。它们不能算作两次独立过飞。

把程序保存为 `doparc` 或使用构建目录里的同名程序。真实文件由 PATH 上的 FFmpeg 解码。下例只读本地普通文件的第一条音轨，不下载航迹，不采集绝对时间或位置。

```bash
./doparc scan recording.mp4
./doparc scan recording.mp4 --recover-short --html --out review.html
./doparc scan a.wav b.flac c.mp3 -j 4 --out summary.json
./doparc scan recording.mp4 --json --curves
```

- `-j` 选择 1 到 16 个工作线程，默认最多 4 个。一次传入多个文件时，每个文件保留独立编号。输出按输入顺序排列。多个文件默认当作预先分段的录音，同一文件单独分析与批量分析时，窗口可能不同。
- 小于 10 秒的录音会报错。单个长文件分成不超过 90 秒的等长片段。批量输入中不超过 210 秒的录音各自保留为一个片段。更长的录音同样按 90 秒上限均分。一次最多解码每个文件的 24 小时音轨，超出会报错。每个正在解码的文件需要约 115 MB 临时空间每小时。
- `--recover-short` 对较弱的长片段在固定位置补查 30 秒。音频两端留出，补查不会利用端点选择候选。程序只检查音调是否适合继续核对，不验证航班、位置或视频真实性。
- `--out` 默认写 JSON，`--html` 生成独立交互报告。已有文件不会被覆盖。默认 JSON 不包含文件名和逐帧频率。包含曲线的 JSON 和 HTML 仍应谨慎保管。

## 从源码构建

在仓库根目录使用 Rust 1.85 或更新版。默认 Cargo 构建只包含独立程序和计算库，首次需联网获取锁定依赖。下列命令不调用 Python。

```bash
make rust
native/target/release/doparc demo
make rust-check
```

`make rust-check` 需要 rustfmt、Clippy 和 FFmpeg，会检查静音、已知降调、异常输入、合成视频、输出隐私与并行一致性。只构建时也可运行 `cargo build --release --locked --manifest-path native/Cargo.toml -p doparc`。发布的 Linux 程序使用 `x86_64-unknown-linux-musl` 目标静态链接。

## 结果怎么读

输出格式为 `doparc.scan/1`。它保留所有分析窗口。窗口数不等于过飞数。跨窗口去重、联合推断和地理搜索使用另一套[研究报告](../docs/14-程序接入.md)。

| 字段 | 含义 |
|---|---|
| `file`、`start_s`、`duration_s` | 输入编号从 1 起算，窗口起点相对该文件首样本，单位为秒 |
| `candidate`、`quality` | 最佳曲线得分达到 2 列为候选。得分没有概率含义 |
| `local_start_s` | 补查命中时相对窗口的偏移，其他情况为 null |
| `first_frame_s`、`frame_step_s` | 第一帧相对所用片段的时间、帧间隔。第 i 帧的文件时刻为 `start_s + (local_start_s or 0) + first_frame_s + i * frame_step_s`，i 从 0 开始 |
| `tracks` | 最多两条音调。包含有效帧数、持续性、谐波支持、降幅和拟合。只有带 `--curves` 的 JSON 才包含 `frequency_hz` 和 `observed` 数组 |
| `fit` | 理想匀速模型的参数。缺乏证据时为 null。最近点声波到达时间相对所用片段，不能当作真实航班时刻 |

## Rust 与 Python 接口

| 包 | 作用 |
|---|---|
| [doparc-core](core/src/lib.rs) | 8 kHz 单声道样本、频谱、动态规划、谐波、曲线拟合和频谱查表，独立于解释器 |
| [doparc](cli/src/main.rs) | 媒体解码、并行切片、JSON、离线报告 |
| [dopgeo-native](python/src/lib.rs) | 可选 PyO3 绑定，保留 `API_VERSION = 1`。0.2.0 新增 `scan_json`，由 `dopgeo.api.scan_pcm` 封装 |

在项目根目录为 Python 构建扩展。已发布的预编译 wheel 适合兼容的 Linux x86-64 和 CPython 3.10–3.13 环境。

```bash
make setup-locked
uv tool install maturin==1.16.0
export PATH="$(uv tool dir --bin):$PATH"
make native-check
.venv/bin/dopgeo doctor --require native
```

`DOPGEO_NATIVE=auto` 让常规研究流程在缺少扩展时使用 NumPy。`off` 强制参考实现，`on` 要求原生模块可用。过大的数组或不支持的数据类型仍可交给 NumPy。显式调用 `scan_pcm` 必须有新扩展。重新执行精确的 `uv sync` 可能移除另装的 wheel，建议最后安装扩展。

### English quick start

Download the [Linux x86-64 executable](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/doparc-0.5.0-linux-x86_64) and verify its SHA-256. Alternatively build it with `make rust` from the repository root. Run `doparc demo --html --out demo.html` to inspect a synthetic pitch drop and a silent control. Install FFmpeg for `doparc scan recording.mp4 --html --out review.html`. Use `--json` for structured output, `--curves` for private per-frame traces, and `-j 4` to limit parallelism. Screening only suggests which clips deserve further inspection. Use the [research suite](../README.en.md) for trajectory matching and independent validation.
