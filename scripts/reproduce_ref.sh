#!/usr/bin/env bash
# 一键复现：用博主公开的原始录音 + 2026-09-08 的公开 ADS-B 数据，在全美范围内定位。
# 需要：python ≥3.10、ffmpeg、yt-dlp、约 10 GB 磁盘、16 GB 内存、网络。
# 全部跑完约 1–1.5 小时（下载 + 全美搜索）。想先快速验证，用：  bash scripts/reproduce_ref.sh --quick
set -euo pipefail
cd "$(dirname "$0")/.."
QUICK=${1:-}

# 0. 环境
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q -e ".[fast,dev]"
fi
DG=.venv/bin/dopgeo

# 1. 下载博主的原始录音并转成 8 kHz 单声道
mkdir -p data/audio
if [ ! -f data/audio/ref_8k.wav ]; then
  yt-dlp -f 251 -o data/audio/ref_audio.webm "https://youtu.be/4CxVxuMVkMc"
  ffmpeg -hide_banner -loglevel error -y -i data/audio/ref_audio.webm -ac 1 -ar 8000 data/audio/ref_8k.wav
fi

# 2. 整段频谱总览（肉眼找曲线）
mkdir -p runs/ref_pair runs/ref_single
$DG overview data/audio/ref_8k.wav --out runs/ref_pair/overview.png

# 3. 描线 + 拟合两条曲线
$DG trace data/audio/ref_8k.wav --t0 2089 --t1 2180 --fmin 90 --fmax 182 \
    --anchor 2090,176 --anchor 2178,97 --out runs/ref_pair/event1.csv --c 344
$DG fit runs/ref_pair/event1.csv --c 344
$DG trace data/audio/ref_8k.wav --t0 3042 --t1 3108 --fmin 100 --fmax 180 \
    --anchor 3043,172 --anchor 3105,108 --out runs/ref_pair/event2.csv --c 344
$DG fit runs/ref_pair/event2.csv --c 344

# 4. 下载并解包 2026-09-08 的 ADS-B 数据（约 3.9 GB）
$DG download --date 2026-09-08
[ -f data/adsb/2026-09-08_conus.parquet ] || $DG extract --date 2026-09-08

# 5. 双事件搜索：先纽约周边（约 3 分钟），再全美（10 核笔记本约 40 分钟）
$DG search-pair configs/ref_pair_nyc.toml
if [ "$QUICK" = "--quick" ]; then
  echo "快速模式到此结束。结果见 runs/ref_pair_nyc/summary.json"
  exit 0
fi
$DG search-pair configs/ref_pair.toml

# 6. 反向验证：用找到的地点和录音开始时间，预测录音里其他飞机的曲线
START=$(python3 -c "import json;s=json.load(open('runs/ref_pair/summary.json'));from datetime import datetime,timezone;print(datetime.fromtimestamp(s['recording_start_unix'],timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))")
LAT=$(python3 -c "import json;print(json.load(open('runs/ref_pair/summary.json'))['best_lat'])")
LON=$(python3 -c "import json;print(json.load(open('runs/ref_pair/summary.json'))['best_lon'])")
$DG verify --lat "$LAT" --lon "$LON" --start-utc "$START" --parquet data/adsb/2026-09-08_conus.parquet \
    --audio data/audio/ref_8k.wav --t0 0 --t1 3600 --c 344 --out runs/ref_pair/verify.csv

# 7. 单事件 + 已知时间（视频后半段："听不见的那条曲线" + "UTC 20:37 左右"）
$DG trace data/audio/ref_8k.wav --t0 1070 --t1 1190 --fmin 116 --fmax 154 \
    --anchor 1072,149 --anchor 1083,147 --anchor 1097,144 --anchor 1160,124 --anchor 1188,121 \
    --drop 1099:1151 --out runs/ref_single/faint.csv --c 344
$DG fit runs/ref_single/faint.csv --c 344
$DG search-single configs/ref_single.toml
