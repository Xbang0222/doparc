"""Trajectory searches, verification and report rendering."""

from __future__ import annotations

import os
import sys


def cmd_search_pair(a):
    from ..pipeline import run_pair_search

    shard = None
    if a.shard:
        try:
            lhs, n = a.shard.split("/")
            n = int(n)
            idx = sorted({int(v) for v in lhs.split(",")})
        except ValueError:
            sys.exit("--shard 格式是 I/N 或 I,J,K/N，比如 0/3、1,2/3")
        if not idx or not all(0 <= i < n for i in idx):
            sys.exit("--shard 里的分片编号要在 0..N-1 之间")
        shard = (idx, n)
    run_pair_search(a.config, shard=shard, merge=a.merge)


def cmd_report_pair(a):
    from ..pipeline import rerender_pair_report

    rerender_pair_report(a.config)


def cmd_search_single(a):
    from ..pipeline import run_single_search

    run_single_search(a.config)


def cmd_search_joint(a):
    from ..joint_run import run_joint

    run_joint(a.config)


def cmd_combine_single(a):
    from ..combine import combine_single

    combine_single(
        a.runs,
        a.out,
        names=a.names.split(",") if a.names else None,
        grid_m=a.grid_m,
        neff=[int(x) for x in a.neff.split(",")] if a.neff else None,
        tol=a.tol,
        floor_hz=a.floor,
        top=a.top,
    )


def cmd_verify(a):
    from ..timestamps import utc_seconds
    from ..verify import predict_flyovers

    start = utc_seconds(a.start_utc)
    df = predict_flyovers(
        a.parquet,
        a.lat,
        a.lon,
        start,
        a.t0,
        a.t1,
        audio=a.audio,
        max_d_m=a.max_km * 1000,
        c=a.c,
        include_jets=a.jets,
        out_png=os.path.splitext(a.out)[0] + ".png" if a.audio else None,
    )
    if df.empty:
        print("这段时间附近没有符合条件的飞机。")
        return
    df.to_csv(a.out, index=False)
    for r in df.itertuples():
        m, s = divmod(r.t_rec, 60)
        extra = (
            f"  最佳f0 {r.best_f0:6.1f} Hz  z={r.z:4.1f}  频率变化 {r.sweep_pct:4.1f}%"
            if "z" in df and r.z == r.z
            else ""
        )
        print(
            f"录音 {int(m):02d}:{s:04.1f}  斜距 {r.d_km:5.1f} km  速度 {r.v_ms:5.1f} m/s  "
            f"高度 {r.alt_m:5.0f} m  {r.icao} {r.type} {r.engine}{extra}"
        )
    print(f"→ {a.out}" + (f"，频谱叠加图 → {os.path.splitext(a.out)[0]}.png" if a.audio else ""))
    print(
        "z 值越大，预测曲线附近的频谱能量越突出。单条曲线不能确认航班身份。\n"
        "但频率变化 < 8% 的预测曲线接近水平线，容易和录音里本来就有的水平音调撞上，z 值不可靠。"
    )


def cmd_wide(a):
    from ..retrieval.workflow import search_day, search_wide

    search = search_wide if a.cmd == "search-wide" else search_day
    search(a.config, a.out, save_private=a.save_private)


def register(sub):
    for command, name in (
        ("search-wide", "已知 UTC 的两段原声或描线，检索区域内候选航迹"),
        ("search-day", "两条相对时间描线，共同搜索 UTC 日内的起点"),
    ):
        s = sub.add_parser(command, help=name)
        s.add_argument("config", help="TOML 配置，输入相对路径按配置所在目录解析")
        s.add_argument("--out", required=True, help="本次实验的新目录")
        s.add_argument("--save-private", action="store_true", help="另存含坐标和飞机标识的私有排名文件")
        s.set_defaults(fn=cmd_wide)

    s = sub.add_parser("search-pair", help="双事件搜索")
    s.add_argument("config")
    s.add_argument(
        "--shard",
        help="多机并行：只跑第 I 片（共 N 片），如 0/3；一台机器跑多片用逗号，如 0,1,2/5。"
        "各片结果放进同一个 <dir>/shards/ 后用 --merge 合并",
    )
    s.add_argument("--merge", action="store_true", help="合并 <dir>/shards/ 里的分片结果，接着细化、优化、出图")
    s.set_defaults(fn=cmd_search_pair)

    s = sub.add_parser("report-pair", help="不重新搜索，只用已有结果重画双事件搜索的图（换字体、改图之后用）")
    s.add_argument("config")
    s.set_defaults(fn=cmd_report_pair)

    s = sub.add_parser("verify", help="反向验证：已知地点和录音开始时间，预测录音里每架飞机的曲线")
    s.add_argument("--lat", type=float, required=True)
    s.add_argument("--lon", type=float, required=True)
    s.add_argument("--start-utc", required=True, help="录音第 0 秒的 UTC 时间，如 2026-09-08T20:17:30Z")
    s.add_argument("--parquet", required=True, help="extract 输出的航班 parquet")
    s.add_argument("--audio", help="给了录音就在频谱图上找每条预测曲线，并画叠加图")
    s.add_argument("--t0", type=float, default=0.0, help="录音时间范围（秒）")
    s.add_argument("--t1", type=float, default=3600.0)
    s.add_argument("--max-km", type=float, default=15.0, help="只看斜距小于这个值的飞机")
    s.add_argument("--jets", action="store_true", help="喷气机也列出来")
    s.add_argument("--c", type=float, default=343.0)
    s.add_argument("--out", default="runs/verify.csv")
    s.set_defaults(fn=cmd_verify)

    s = sub.add_parser("search-single", help="单事件 + 已知时间搜索")
    s.add_argument("config")
    s.set_defaults(fn=cmd_search_single)

    s = sub.add_parser("search-joint", help="多事件局部搜索，锁定共同延迟并验证首尾留出片段")
    s.add_argument("config")
    s.set_defaults(fn=cmd_search_joint)

    s = sub.add_parser(
        "combine-single", help="多事件 + 已知时间：合并几次 search-single，按似然找同时解释所有曲线的位置"
    )
    s.add_argument("runs", nargs="+", help="search-single 的输出目录（配置里写 [search] single_keep_coarse = true）")
    s.add_argument("--out", required=True)
    s.add_argument("--names", help="事件名，逗号分隔（默认用目录名）")
    s.add_argument("--grid-m", type=float, default=200.0, help="对齐用的网格（米），不小于搜索时的 grid_m")
    s.add_argument(
        "--neff",
        help="每条描线的有效点数（覆盖的整秒数），逗号分隔、和 runs 同顺序；默认读 summary.json 的 trace_seconds",
    )
    s.add_argument("--tol", type=float, default=1.0, help="参考指标 n_ok 的门槛：误差 ≤ 最佳 + max(tol×最佳, floor)")
    s.add_argument("--floor", type=float, default=1.0, help="同上，Hz")
    s.add_argument("--top", type=int, default=500, help="combined.csv 写前多少格")
    s.set_defaults(fn=cmd_combine_single)
