<p align="center">
  <img src="src/dopgeo/web/doparc.png" width="96" height="96" alt="">
</p>
<h1 align="center">Doparc</h1>
<p align="center"><strong>Does the pitch change in a recording agree with the aircraft's flight path?</strong></p>
<p align="center">
  <a href="README.md">中文</a> ·
  <a href="https://colab.research.google.com/github/Xbang0222/doparc/blob/main/notebooks/quickstart.ipynb">Try in Colab</a> ·
  <a href="https://github.com/Xbang0222/doparc/releases/latest">Downloads</a> ·
  <a href="native/README.md">Rust CLI</a> ·
  <a href="results/README.md">Field results</a> ·
  <a href="docs/README.md">Documentation</a>
</p>

Doparc finds possible flyovers in untrimmed recordings, predicts the Doppler shift from historical aircraft tracks and checks the fit on held-out audio. Multiple passes at the same site can share a clock offset. The [Rust CLI](native/README.md) screens audio independently. The [Python research suite](src/dopgeo/api.py) matches tracks, estimates clock offsets and runs evaluations with optional [CUDA search](src/dopgeo/retrieval/cuda.py).

![Two views of a synthetic flyover. The right panel adds the predicted frequency to the same spectrogram.](docs/assets/flyover.png)

*The bright band comes from a 32-second synthetic recording. The orange dashed line comes from the candidate flight track. Toggle the overlay in the [offline demo](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/doparc-0.5.0-handoff.zip).*

> **Research limits.** The top-ranked position can be wrong even when the audio contains a clear aircraft tone. Nationwide retrieval on everyday recordings remains unreliable. Use only authorized recordings. Do not use a match to track people or to decide whether a video is authentic.

## Start with a control

- [Screen your own audio in Colab](https://colab.research.google.com/github/Xbang0222/doparc/blob/main/notebooks/screen.ipynb). Run all cells to see a synthetic control. Select “从设备上传” in step 2 to upload authorized media. The Rust executable handles screening and plots. Colab handles file selection and display.
- [Open the research notebook in Colab](https://colab.research.google.com/github/Xbang0222/doparc/blob/main/notebooks/quickstart.ipynb) and run all cells on a standard CPU runtime. The first run uses synthetic audio. Private media is optional.
- [Download the offline kit](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/doparc-0.5.0-handoff.zip), extract the whole folder and open `index.html`. Interactive charts, CSV and JSON work without a server. The kit includes a notebook and its matching wheel.
- [Get the source archive](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/dopgeo-0.5.0-source.zip). On a Linux server, run `make setup-locked` and `make check-tree` from its root to verify the source against the included manifest.

## Field results

A first-ranked candidate is a hypothesis. On 19 same-site pairs of purpose-recorded phone clips with known times, 12 first choices fell within 1 km. None of those 12 passed the internal acceptance check, and one of 20 shifted-time controls did. Automatic selection in an independent soundscape study yielded one such location hit in 82 pairs. Treat the site, clock, selection rule, aircraft identity and held-out evidence as separate parts of the evaluation.

[Study CSV](results/overview/field.csv) · [Aggregate JSON](results/overview/summary.json) · [Matched evaluation](experiments/paired/PROTOCOL.md) · [Timing data](results/performance/cluster/runtime-20261214.json)

## Screen recordings with Rust

Download the [Linux x86-64 executable](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/doparc-0.5.0-linux-x86_64), save it as `doparc` and check it against [SHA256SUMS](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/SHA256SUMS). The demo runs on its own. Install FFmpeg to analyze local audio and video. Build from the repository root with `make rust` for other platforms.

```bash
chmod +x doparc
./doparc demo --html --out demo.html
./doparc scan recording.mp4 --recover-short --html --out review.html
```

Open the HTML report in a browser. Use `--json` to export a structured summary. On the same 40 public recordings, median elapsed time with four workers was 17.21 s for the Python reference and 5.98 s for the Rust program. Both flagged 39 clips and passed over one. This [screening comparison](results/performance/native/scan-0.5.0.json) excludes trajectory search and localization.

## Match flight tracks with Python and optional CUDA

Use Python 3.10–3.13, uv, FFmpeg and ffprobe. The following runs from the repository root. CPU is sufficient for the synthetic example.

```bash
git clone https://github.com/Xbang0222/doparc.git
cd doparc
uv sync --locked --python 3.12 --extra fast --extra web
. .venv/bin/activate
dopgeo doctor --require web
dopgeo demo --out artifacts/demo
```

On compatible Linux x86-64 hosts, download the [Rust wheel](https://github.com/Xbang0222/doparc/releases/download/v0.5.0/dopgeo_native-0.2.0-cp310-abi3-manylinux_2_34_x86_64.whl) into the project directory and run the following commands in the same environment. Colab checks compatibility and enables it by default. For other platforms see the [build guide](native/README.md).

```bash
uv pip install ./dopgeo_native-0.2.0-cp310-abi3-manylinux_2_34_x86_64.whl
dopgeo doctor --require native
```

Read `artifacts/demo/index.html` to compare synthetic overflights against paired background noise. For the browser interface use `dopgeo serve --open` on a machine with a desktop. Its server binds to loopback. For a headless server use the command line or Python.

```python
from dopgeo.api import analyze

report = analyze("recording.mp4", "artifacts/check")
print(report["selected"])
```

[Integration guide](docs/14-程序接入.md) · [Recording JSON Schema](src/dopgeo/reporting/recording.schema.json). The installed wheel exposes the same contract through `dopgeo.api.recording_schema()`.

With no clock or archive, the analysis checks sound only. `dopgeo analyze --help` documents repeatable `--start` timestamps, `--live`, regional hints and optional downloads. Use an explicit time zone for the first audio sample. Media creation time may reflect export or playback. A location-constrained search and an unrestricted search answer different questions.

## Extend or reproduce

- [Core and API](src/dopgeo/) own the algorithms. [CLI](src/dopgeo/commands/) and [web](src/dopgeo/web/) share these services. [Experiments](experiments/README.md) own study protocols and scoring.
- `make setup-locked` and `make check` run the development checks. To test the browser and build the handoff, install Chromium with `.venv/bin/python -m playwright install --with-deps --only-shell chromium`, then run `make handoff` from a Git checkout.
- [Native CPU kernels](native/README.md) and [CUDA](src/dopgeo/retrieval/cuda.py) are optional. GPU tests require real hardware. Use `make gpu-check` with the matching CuPy build. Read the [benchmark](docs/13-性能复测.md) before scaling to multiple machines.
- Read the [evaluation protocol](experiments/us50/PROTOCOL.md) and [results](docs/10-实录评测.md) before quoting an accuracy figure. Some experiments reuse recordings and some inputs are simulated. The UI and detailed guides are in Chinese.

## Responsible use

Use only your own or explicitly authorized recordings and respect each dataset's terms. Do not identify or track people. Audio consistency alone cannot establish the origin or authenticity of a video. Treat spectra and candidate rankings as sensitive. See [SECURITY.md](SECURITY.md).

The project was inspired by [colsto's demonstration](https://www.youtube.com/watch?v=UytYrhYLOKI). Cite the software revision using [CITATION.cff](CITATION.cff) and cite the original [data sources](docs/04-数据源.md) separately. The repository has no general open-source license.
