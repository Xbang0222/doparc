"""CLI translations only. The web app and Python client use the same services."""

from __future__ import annotations


def cmd_analyze(a):
    from ..api import analyze, options

    def log(line):
        print(f"STEP {line}", flush=True)

    try:
        params = options(near=a.near, radius_km=a.radius_km, live=a.live, lag=a.lag, step=a.step, fine=a.fine)
        data = analyze(
            a.files,
            a.out,
            starts=a.start,
            use_creation_time=a.use_creation_time,
            **params,
            fetch=a.fetch,
            workers=a.workers,
            archive=a.archive,
            terrain=a.terrain,
            detector=a.detector,
            limit=a.limit,
            backend=a.backend,
            profile=a.profile,
            allow_weak=a.include_weak,
            recover_short=a.recover_short,
            save_private=a.save_private,
            progress=log,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"无法分析录音。{exc}") from exc
    log(f"已检查 {len(data['files'])} 个文件 · 选择 {data['selected']} 段 · 尚不能确认地点")
    print(f"打开 {a.out}/index.html 查看频谱和下一步提示")


def cmd_prepare(a):
    from ..api import default_archive, prepare_days

    try:
        if a.region != "us50" and not a.archive:
            raise ValueError("非美国 50 州范围请用 --archive 指定独立目录")
        if a.from_index and not a.archive:
            raise ValueError("转换索引请用 --archive 指定新的输出目录")
        target = a.archive or default_archive()
        result = prepare_days(
            target,
            a.days,
            workers=a.workers,
            raw=a.raw,
            source=a.from_index,
            region=a.region,
            progress=lambda msg: print("STEP", msg, flush=True),
        )
        print(f"完成 {len(result)} 天，航迹目录 {target}")
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"无法准备航迹。{exc}") from exc


def cmd_serve(a):
    try:
        from ..web import serve
    except ModuleNotFoundError as exc:
        if exc.name not in ("flask", "waitress", "werkzeug"):
            raise
        raise SystemExit('网页功能需要可选依赖，请在仓库根目录执行 pip install -e ".[web]"') from exc
    try:
        serve(
            archive=a.archive,
            terrain=a.terrain,
            out=a.out,
            port=a.port,
            open_browser=a.open,
            backend=a.backend,
            workers=a.workers,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"无法启动本机网页。{exc}") from exc


def register(sub):
    from ..catalog import PROFILES, REGIONS

    s = sub.add_parser("analyze", help="直接检查本地录音或视频，自动找过飞、核对共同时间差")
    s.add_argument("files", nargs="+", help="来自同一固定地点和时钟的原始录音或手机视频")
    time = s.add_mutually_exclusive_group()
    time.add_argument("--start", action="append", help="第一个音频样本的带时区时刻，每个文件依次填一次")
    time.add_argument("--use-creation-time", action="store_true", help="仅在确认媒体创建时间为首样本时启用")
    offsets = s.add_mutually_exclusive_group()
    offsets.add_argument(
        "--lag", nargs=2, type=float, metavar=("LOW", "HIGH"), help="共同延迟的秒数范围，正数表示播放落后"
    )
    offsets.add_argument("--live", action="store_true", help="检查 0–60 秒共同直播延迟")
    s.add_argument("--step", type=float, help="粗搜步长，默认 5 秒，区域内默认 1 秒")
    s.add_argument("--fine", type=float, help="细搜步长，默认 1 秒，区域内默认 0.5 秒")
    s.add_argument("--near", nargs=2, type=float, metavar=("LAT", "LON"), help="单文件区域核对，只作研究诊断")
    s.add_argument("--radius-km", type=float, help="配合 --near，默认 4 公里，上限 25 公里")
    s.add_argument("--archive", help="按 UTC 日期命名的航迹目录，缺省且未用 --fetch 时只检查声音")
    s.add_argument("--fetch", action="store_true", help="按需联网下载并建美国 50 州日索引，单日数 GB")
    s.add_argument("--workers", type=int, default=4, help="建库和长录音选段的并行进程数上限，默认 4")
    s.add_argument("--terrain", help="地形缓存目录，未缓存的瓦片会联网读取")
    s.add_argument("--detector", help="可选的五秒筛选器 JSON，仅用于对照")
    s.add_argument("--limit", type=int, choices=range(2, 7), default=4, help="联合过飞数量上限，默认 4")
    s.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
    s.add_argument(
        "--profile", choices=PROFILES, default="v1", help="默认 v1。fine 加密频谱检索，carrier-fine 仅用于连续主音研究"
    )
    s.add_argument("--recover-short", action="store_true", help="弱片段另查内部 30 秒，保留完整波形检索（研究对照）")
    s.add_argument("--include-weak", action="store_true", help="诊断模式，允许使用证据较弱的片段")
    s.add_argument("--save-private", action="store_true", help="额外保存含位置和飞机标识的私有研究排名")
    s.add_argument("--out", required=True, help="本次实验的新目录")
    s.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("prepare", help="下载并建立 UTC 日索引，或转换到可快速查询的时间分块格式")
    s.add_argument("days", nargs="+", help="一个或多个 YYYY-MM-DD 格式 UTC 日期")
    s.add_argument("--archive", help="日索引输出目录，默认 ~/.cache/dopgeo/us50")
    s.add_argument("--raw", help="原始分片与下载清单目录")
    s.add_argument("--region", choices=["us50", *REGIONS], default="us50", help="新建索引的范围，默认美国 50 州")
    s.add_argument("--from-index", help="转换已有日索引，完全离线且保留原文件")
    s.add_argument("--workers", type=int, default=4)
    s.set_defaults(fn=cmd_prepare)
    s = sub.add_parser("serve", help="启动仅供本机使用的录音分析网页")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--archive", help="已有或待创建的航迹目录")
    s.add_argument("--terrain", help="地形瓦片缓存目录")
    s.add_argument("--backend", choices=("auto", "gpu", "cpu"), default="auto")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--out", default="artifacts/studio", help="匿名报告保存目录")
    s.add_argument("--open", action="store_true", help="自动打开系统默认浏览器")
    s.set_defaults(fn=cmd_serve)
