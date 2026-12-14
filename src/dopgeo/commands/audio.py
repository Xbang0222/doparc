"""Spectrogram inspection, ridge extraction, fitting and degradation controls."""

from __future__ import annotations

import json
import os


def _plot_setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 中文字体列表只维护一份（Linux 上 fonts-noto-cjk 在 matplotlib 里叫 "Noto Sans CJK JP"）
    from ..report import CJK_FONTS

    plt.rcParams["font.sans-serif"] = CJK_FONTS + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def cmd_overview(a):
    from ..audio import compute_spectrogram, load_audio

    plt = _plot_setup()
    x, sr = load_audio(a.audio, sr=a.sr, start=a.start, duration=a.duration)
    spec = compute_spectrogram(x, sr, win_s=1.0, hop_s=0.5, fmin=a.fmin, fmax=a.fmax, t_offset=a.start or 0)
    rows = a.rows
    seg = (spec.t[-1] - spec.t[0]) / rows
    fig, axes = plt.subplots(rows, 1, figsize=(22, 3.2 * rows), squeeze=False)
    for r in range(rows):
        ax = axes[r, 0]
        s = (spec.t >= spec.t[0] + r * seg) & (spec.t < spec.t[0] + (r + 1) * seg)
        ax.pcolormesh(spec.t[s] / 60, spec.f, spec.db[:, s], vmin=0, vmax=12, cmap="magma", shading="auto")
        ax.set_ylabel("Hz")
    axes[-1, 0].set_xlabel("分钟")
    fig.tight_layout()
    fig.savefig(a.out, dpi=70)
    print(f"写出 {a.out}")


def cmd_zoom(a):
    from ..audio import compute_spectrogram, load_audio

    plt = _plot_setup()
    wins = [tuple(map(float, w.split(":"))) for w in a.win]
    fig, axes = plt.subplots(len(wins), 1, figsize=(20, 4.5 * len(wins)), squeeze=False)
    for ax, (t0, t1, f0, f1) in zip(axes[:, 0], wins):
        x, sr = load_audio(a.audio, sr=a.sr, start=t0, duration=t1 - t0)
        spec = compute_spectrogram(x, sr, win_s=a.win_s, hop_s=0.125, fmin=f0, fmax=f1, t_offset=t0)
        ax.pcolormesh(spec.t, spec.f, spec.db, vmin=0, vmax=14, cmap="magma", shading="auto")
        ax.set_title(f"{t0:g}–{t1:g} 秒，{f0:g}–{f1:g} Hz")
        ax.set_xlabel("录音时间 (s)")
        ax.set_ylabel("Hz")
    fig.tight_layout()
    fig.savefig(a.out, dpi=65)
    print(f"写出 {a.out}")


def cmd_trace(a):
    import numpy as np
    import pandas as pd

    from ..audio import compute_spectrogram, extract_ridge, load_audio
    from ..doppler import fit_straight_line, straight_line_curve

    plt = _plot_setup()
    pad = 30
    x, sr = load_audio(a.audio, sr=a.sr, start=max(0, a.t0 - pad), duration=a.t1 - a.t0 + 2 * pad)
    spec = compute_spectrogram(
        x, sr, win_s=a.win_s, hop_s=0.125, fmin=max(5, a.fmin - 40), fmax=a.fmax + 40, t_offset=max(0, a.t0 - pad)
    )
    anchors = [tuple(map(float, s.split(","))) for s in (a.anchor or [])]
    h = a.harmonic
    if h <= 0:
        raise SystemExit("--harmonic 必须是正数")
    # 第 h 条谐波的斜率是基频的 h 倍；框、锚点都按谐波上看到的频率写
    t, f, db = extract_ridge(
        spec, a.t0, a.t1, a.fmin, a.fmax, max_slope_hz_s=a.max_slope * h, min_db=a.min_db, anchors=anchors or None
    )
    for d in a.drop or []:
        d0, d1 = map(float, d.split(":"))
        keep = (t < d0) | (t > d1)
        t, f, db = t[keep], f[keep], db[keep]
    pd.DataFrame({"t": t, "f": f / h, "db": db}).to_csv(a.out, index=False)  # 统一写成基频刻度
    print(f"描出 {len(t)} 个点 → {a.out}" + (f"（描的是 {h:g} 倍谐波，频率已 ÷{h:g} 换算回基频）" if h != 1 else ""))
    fig, ax = plt.subplots(figsize=(14, 5))
    sub = spec.crop(a.t0 - pad, a.t1 + pad, a.fmin - 30, a.fmax + 30)
    ax.pcolormesh(sub.t, sub.f, sub.db, vmin=0, vmax=14, cmap="magma", shading="auto")
    ax.plot(t, f, "c.", ms=2, label="自动描线" + (f"（{h:g} 倍谐波）" if h != 1 else ""))
    try:
        r = fit_straight_line(t, f / h, c=a.c, n_boot=30)
        tt = np.linspace(a.t0 - pad, a.t1 + pad, 500)
        ax.plot(tt, h * straight_line_curve(tt, r.f0, r.v, r.d, r.t_cpa, a.c), "g-", lw=1, label="理想直线模型")
        ax.set_title(f"预览拟合：v≈{r.v:.0f} m/s，斜距≈{r.d:.0f} m，CPA@{r.t_cpa:.1f}s（正式结果用 dopgeo fit）")
    except Exception as e:  # noqa: BLE001
        ax.set_title(f"拟合失败：{e}")
    ax.legend(loc="upper right")
    fig.tight_layout()
    png = os.path.splitext(a.out)[0] + ".png"
    fig.savefig(png, dpi=80)
    print(f"预览图 → {png}（青色点必须贴着你要的那条曲线；不贴就调框或加 --anchor）")


def cmd_fit(a):
    import numpy as np
    import pandas as pd

    from ..backend import resolve
    from ..doppler import fit_straight_line, fit_vd_band, straight_line_curve

    be = resolve(a.backend)
    print(f"速度–斜距拟合后端 {be.describe()}")
    plt = _plot_setup()
    tr = pd.read_csv(a.trace)
    r = fit_straight_line(tr.t, tr.f, c=a.c, n_boot=a.boot)
    band, grid = fit_vd_band(
        tr.t,
        tr.f,
        c=a.c,
        tol=a.band_tol,
        floor_hz=a.band_floor,
        c_range=tuple(a.c_range) if a.c_range else None,
        t_cpa=r.t_cpa,
        return_grid=True,
        backend=be,
    )
    out = a.out or os.path.splitext(a.trace)[0] + "_fit.json"
    d = r.to_dict()
    d["c"] = a.c
    d["vd_band"] = band.to_dict()
    d["profile_backend"] = be.to_dict()
    with open(out, "w") as f:
        json.dump(d, f, indent=2)
    print(json.dumps({k: v for k, v in d.items() if k != "vd_band"}, indent=2))
    vr, dr = band.v_range, band.d_range
    print(
        f"\n速度–斜距山谷（描线误差 ≤ {band.rms_thr:.3f} Hz，最佳 {band.rms_min:.3f} Hz；声速按 {band.c_range} 展开）："
    )
    print(
        f"  速度 {vr[0]:.0f}–{vr[1]:.0f} m/s，斜距 {dr[0]:.0f}–{dr[1]:.0f} m，f0 {band.f0_lo:.1f}–{band.f0_hi:.1f} Hz"
    )
    for v in np.linspace(vr[0], vr[1], 6):
        lo, hi = band.bounds(v)
        print(f"    v = {v:5.0f} m/s → d ∈ [{float(lo):6.0f}, {float(hi):6.0f}] m")
    print("\n推荐写进配置（山谷模式，不会因为'快而远 / 慢而近'分不清而误删真值）：")
    print(f'  fit = "{out}"')
    print('  gate = "band"')
    print("\n老办法（矩形范围，宁宽勿窄）：")
    print(f"  v_range = [{r.v_range[0] * 0.85:.0f}, {r.v_range[1] * 1.15:.0f}]")
    print(f"  d_range = [{r.d_range[0] * 0.55:.0f}, {r.d_range[1] * 1.5:.0f}]")
    fig, ax = plt.subplots(3, 1, figsize=(12, 11), gridspec_kw={"height_ratios": [3, 1.3, 3]})
    tt = np.linspace(tr.t.min() - 20, tr.t.max() + 20, 500)
    ax[0].plot(tr.t, tr.f, ".", ms=2, label="描线点")
    ax[0].plot(tt, straight_line_curve(tt, r.f0, r.v, r.d, r.t_cpa, a.c), "r-", label="拟合")
    ax[0].axvline(r.t_cpa, color="k", ls=":", label="延迟 CPA")
    ax[0].legend()
    ax[0].set_ylabel("Hz")
    ax[0].set_title(
        f"v={r.v:.1f} m/s [{r.v_range[0]:.0f},{r.v_range[1]:.0f}]  "
        f"d={r.d:.0f} m [{r.d_range[0]:.0f},{r.d_range[1]:.0f}]  f0={r.f0:.2f} Hz"
    )
    ax[1].plot(tr.t, tr.f - straight_line_curve(tr.t, r.f0, r.v, r.d, r.t_cpa, a.c), ".", ms=2)
    ax[1].axhline(0, color="k")
    ax[1].set_ylabel("残差 Hz")
    ax[1].set_xlabel("录音时间 (s)（残差有明显规律 = 飞机没走直线）")
    im = ax[2].pcolormesh(
        grid["v"], grid["d"], np.minimum(grid["rms"], 3 * band.rms_thr).T, shading="nearest", cmap="viridis_r"
    )
    fig.colorbar(im, ax=ax[2], label="描线误差 Hz")
    ax[2].contour(grid["v"], grid["d"], grid["rms"].T, levels=[band.rms_thr], colors="w", linewidths=1.5)
    ax[2].plot(band.v, band.d_lo, "r--", lw=1, label="允许范围（已按声速范围展开）")
    ax[2].plot(band.v, band.d_hi, "r--", lw=1)
    ax[2].plot([r.v], [r.d], "r*", ms=12, label="直线拟合")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("速度 v (m/s)")
    ax[2].set_ylabel("CPA 斜距 d (m)")
    ax[2].set_title("速度–斜距山谷：白线内描线误差都差不多，曲线分不清这些 (v, d)")
    ax[2].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.splitext(out)[0] + ".png", dpi=90)


def cmd_degrade(a):
    from ..audio import load_audio
    from ..degrade import degrade, write_wav

    x, sr = load_audio(a.audio, sr=a.sr)
    y = degrade(x, sr, a.op, seed=a.seed)
    write_wav(a.out, y, sr)
    print(f"{' → '.join(a.op) or '（不处理）'}：{len(x) / sr:.0f}s → {len(y) / sr:.0f}s，写入 {a.out}")


def register(sub):
    s = sub.add_parser("overview", help="整段录音频谱总览")
    s.add_argument("audio")
    s.add_argument("--out", default="overview.png")
    s.add_argument("--sr", type=int, default=8000)
    s.add_argument("--fmin", type=float, default=20)
    s.add_argument("--fmax", type=float, default=600)
    s.add_argument("--rows", type=int, default=6)
    s.add_argument("--start", type=float)
    s.add_argument("--duration", type=float)
    s.set_defaults(fn=cmd_overview)

    s = sub.add_parser("zoom", help="放大查看若干时间-频率框")
    s.add_argument("audio")
    s.add_argument("--win", action="append", required=True, help="t0:t1:fmin:fmax（秒、Hz），可重复")
    s.add_argument("--out", default="zoom.png")
    s.add_argument("--sr", type=int, default=8000)
    s.add_argument("--win-s", type=float, default=1.0, help="FFT 窗口长度（秒）")
    s.set_defaults(fn=cmd_zoom)

    s = sub.add_parser("trace", help="自动描出一条多普勒曲线")
    s.add_argument("audio")
    s.add_argument("--t0", type=float, required=True)
    s.add_argument("--t1", type=float, required=True)
    s.add_argument("--fmin", type=float, required=True)
    s.add_argument("--fmax", type=float, required=True)
    s.add_argument("--anchor", action="append", help="锚点 t,f（强制经过），可重复")
    s.add_argument(
        "--drop", action="append", help="丢掉 t0:t1 这段时间的描线点（曲线看不清、描线跳到别的线上时用），可重复"
    )
    s.add_argument("--out", required=True)
    s.add_argument("--sr", type=int, default=8000)
    s.add_argument("--win-s", type=float, default=1.0)
    s.add_argument("--max-slope", type=float, default=4.0, help="最大斜率 Hz/s")
    s.add_argument("--min-db", type=float, default=3.0)
    s.add_argument("--c", type=float, default=343.0)
    s.add_argument(
        "--harmonic",
        type=float,
        default=1.0,
        help="描第几倍谐波（基频被滤掉、比如电话录音时用 2 或 3）。"
        "--fmin/--fmax/--anchor 按谐波上看到的频率写，输出的 CSV 自动 ÷ 这个数换算回基频；"
        "配置里该事件写 harmonics = [这个数]",
    )
    s.set_defaults(fn=cmd_trace)

    s = sub.add_parser("fit", help="拟合多普勒曲线参数")
    s.add_argument("--backend", choices=["auto", "cpu", "gpu"], default="auto")
    s.add_argument("trace")
    s.add_argument("--out")
    s.add_argument("--c", type=float, default=343.0, help="声速 m/s（≈331.3+0.606×气温℃）")
    s.add_argument("--boot", type=int, default=200)
    s.add_argument("--band-tol", type=float, default=1.0, help="山谷：允许描线误差比最佳大这么多（比例）")
    s.add_argument("--band-floor", type=float, default=1.0, help="山谷：允许多出的描线误差至少这么多 Hz")
    s.add_argument(
        "--c-range",
        type=float,
        nargs=2,
        default=[325.0, 355.0],
        metavar=("C_MIN", "C_MAX"),
        help="山谷按这个声速范围展开（m/s）",
    )
    s.set_defaults(fn=cmd_fit)

    s = sub.add_parser("degrade", help="处理录音（加噪声、压缩、限带宽、变速、变调），测试还能不能定位")
    s.add_argument("audio")
    s.add_argument("out", help="输出 wav（单声道，采样率 --sr）")
    s.add_argument(
        "--op",
        action="append",
        default=[],
        help="处理操作，可重复、按顺序执行：noise:white|pink|brown:信噪比dB、codec:mp3|opus|aac:码率、"
        "band:低:高（Hz，可留空）、speed:倍数、pitch:倍数",
    )
    s.add_argument("--sr", type=int, default=8000)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_degrade)
