"""Offline examples, screening, reports and synthetic benchmarks."""

from __future__ import annotations


def cmd_bench_make(a):
    from ..bench import BenchParams, make_bench
    from ..timestamps import utc_seconds

    p = BenchParams(
        n=a.n,
        seed=a.seed,
        sigma_hz=a.sigma_hz,
        c_range=tuple(a.c_range),
        region_deg=a.region_deg,
        conus_frac=a.conus_frac,
        snr_db=a.snr_db,
        trace_mode=a.trace_mode,
        engines=a.engines,
        fit_boot=a.fit_boot,
        max_tries=a.max_tries,
        gates=a.gates,
        band_tol=a.band_tol,
        band_floor_hz=a.band_floor,
        max_model_rms_ratio=a.max_model_rms,
    )
    t_range = (utc_seconds(a.t_range[0]), utc_seconds(a.t_range[1])) if a.t_range else None
    make_bench(
        a.parquet,
        a.out,
        p,
        a.template,
        config_parquet=a.config_parquet,
        dem_cache=a.dem_cache,
        dem_flat=a.dem_flat,
        sample_bbox=a.bbox,
        t_range=t_range,
        workers=a.workers,
        jobs=a.jobs,
    )


def cmd_bench_score(a):
    from ..bench import score_bench

    score_bench(a.bench_dir)


def cmd_demo(a):
    from ..retrieval.demo import demo

    demo(a.out, a.backend)


def cmd_screen(a):
    from ..screening import screen

    screen(a.audio, a.model, a.out, a.threshold)


def cmd_study(a):
    from ..reporting.study import combine, write_report

    print(write_report(a.out, combine(a.inputs)))


def register(sub):
    s = sub.add_parser("demo", help="离线合成演示与可交互研究报告")
    s.add_argument("--out", default="artifacts/demo")
    s.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="cpu")
    s.set_defaults(fn=cmd_demo)

    s = sub.add_parser("screen", help="用已训练的筛选器按 5 秒窗查找疑似过飞片段")
    s.add_argument("audio")
    s.add_argument("--model", required=True, help="筛选器参数 JSON，见 experiments/transfer/AEROSONIC.md")
    s.add_argument("--threshold", type=float, default=0.5)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_screen)

    s = sub.add_parser("study", help="合并多份 study.json，对照实验结果，无需重新搜索")
    s.add_argument("inputs", nargs="+")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_study)

    s = sub.add_parser("bench", help="合成真值基准：用真实航迹出题（make）、给搜索结果判卷（score）")
    bsub = s.add_subparsers(dest="bench_cmd", required=True)
    m = bsub.add_parser("make", help="生成合成真值题目（录音 + 描线 + 配置 + 答案）")
    m.add_argument("--parquet", required=True, help="extract 输出的某天航班 parquet（出题用的真实航迹）")
    m.add_argument("--out", required=True, help="输出目录，如 bench/b40")
    m.add_argument("--n", type=int, default=40, help="题数")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--sigma-hz", type=float, default=0.5, help="合成描线的高斯噪声（Hz）")
    m.add_argument(
        "--c-range", nargs=2, type=float, default=[335.0, 350.0], metavar=("LO", "HI"), help="真值声速范围（m/s）"
    )
    m.add_argument("--region-deg", type=float, default=1.0, help="搜索 bbox 的半宽（度）")
    m.add_argument("--conus-frac", type=float, default=0.0, help="这个比例的题额外写一份不加 bbox 的全美配置")
    m.add_argument("--template", default="configs/ref_pair_hq.toml", help="派生搜索配置用的模板")
    m.add_argument(
        "--trace-mode",
        choices=["synthetic", "audio"],
        default="synthetic",
        help="synthetic：真值曲线 + 噪声；audio：用 dopgeo 的描线器在合成录音上描",
    )
    m.add_argument("--snr-db", type=float, default=-20.0, help="CPA 处基频相对宽带噪声的信噪比（dB）")
    m.add_argument("--engines", default="PT", help="飞机 A、B 允许的发动机类别（P 活塞、T 涡桨、? 未知）")
    m.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"),
        help="只在这个范围里出题（也只读这附近的航班，省内存）",
    )
    m.add_argument(
        "--t-range",
        nargs=2,
        metavar=("UTC_START", "UTC_END"),
        help="只在这个时间段里抽飞机 A，如 2026-09-08T18:00:00Z 2026-09-08T20:00:00Z",
    )
    m.add_argument("--config-parquet", help="写进配置的 parquet 路径（默认同 --parquet；服务器上路径不同时用）")
    m.add_argument("--dem-cache", help="出题时用的地形缓存目录（默认取模板的 [dem] cache；不影响写出的配置）")
    m.add_argument("--dem-flat", type=float, help="假设平地（海拔米数），出题和配置都用它（离线测试用）")
    m.add_argument("--workers", type=int, help="写进配置的 [search] workers（默认沿用模板）")
    m.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="同时出几道题（进程数）。并行和串行出的题逐字节相同；服务器上可设成 CPU 核数",
    )
    m.add_argument("--fit-boot", type=int, default=200, help="拟合的自助法次数（同 dopgeo fit）")
    m.add_argument("--max-tries", type=int, default=3000, help="每道题最多随机抽样多少次")
    m.add_argument(
        "--gates",
        default="box,band",
        help="每题写哪几种漏斗配置：box（矩形 v_range × d_range，config.toml）、"
        "band（速度–斜距山谷，config_band.toml），逗号分隔",
    )
    m.add_argument("--band-tol", type=float, default=1.0, help="山谷的相对容差（同 dopgeo fit）")
    m.add_argument("--band-floor", type=float, default=1.0, help="山谷的绝对容差下限 Hz（同 dopgeo fit）")
    m.add_argument(
        "--max-model-rms",
        type=float,
        default=1.0,
        help="真值曲线偏离直线模型超过 这个数 × sigma-hz 就换一题（绕圈、急转弯）；≤0 不检查",
    )
    m.set_defaults(fn=cmd_bench_make)
    m = bsub.add_parser("score", help="读每道题的答案和搜索输出，写 metrics.csv / metrics.md")
    m.add_argument("bench_dir")
    m.set_defaults(fn=cmd_bench_score)
