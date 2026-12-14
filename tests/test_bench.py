"""bench：合成真值基准的出题（make）和判卷（score）。全程离线，不读 data/ 里的真实数据。

合成场景（本地坐标以 synth.OBS_LAT/OBS_LON 为原点，平地海拔 50 m）：
  - 飞机 A（C172，活塞）：向东飞，高度 800 m，地速 80 m/s —— 出题时在它航迹上随机挑时刻、在旁边放听者
  - 飞机 B（C208，涡桨）：约 600 秒后向北飞过原点，高度 600 m —— 听者离 B 航迹不太远时就是"事件 2"
  - 喷气机 C：沿 A 的航线晚 200 秒飞过，高度 1000 m —— 听者离 A 航线 < ~1.7 km 时，C 会在两个事件之间
    从 2 km 以内飞过，**静音过滤**应该把这些位置拒掉（所以拒绝率 > 0）

B 和 A 的航线交叉，听者位置能被唯一确定（如果两架飞机沿同一条线飞，听者沿航线平移只会改变录音开始时间，
是无解的退化场景）。
"""

import json
import os
import re

import numpy as np
import pandas as pd
import pytest
from scipy.io import wavfile

import synth as sy
from dopgeo import bench, pipeline
from dopgeo.bench import BenchParams, make_bench, score_bench, toml_dumps, wilson
from dopgeo.doppler import modeled_curve
from dopgeo.geo import from_local, to_local
from dopgeo.store import FlightStore

TEMPLATE = os.path.join(os.path.dirname(__file__), "..", "configs", "ref_pair_hq.toml")
PLANE_A = sy.Plane("aa0001", sy.REC_START, 0.0, 0.0, 90.0, 80.0, 800.0, type="C172", engine="P")
PLANE_B = sy.Plane("bb0002", sy.REC_START + 600.0, 0.0, 0.0, 0.0, 80.0, 600.0, type="C208", engine="T")
JET_C = sy.Plane("cc0003", sy.REC_START + 200.0, 0.0, 0.0, 90.0, 80.0, 1000.0, type="B738", engine="J")
QUIET = lambda *a, **k: None  # noqa: E731


def _params(**kw):
    """测试用参数：录音只比事件 1 早 60–90 秒（文件小、快）；拟合自助法 20 次；信噪比高（方便测频率）。"""
    base = dict(n=3, seed=7, rec_lead_range=(60.0, 90.0), fit_boot=20, snr_db=0.0, conus_frac=0.5)
    base.update(kw)
    return BenchParams(**base)


@pytest.fixture(scope="module")
def scene_parquet(tmp_path_factory):
    frames = [
        sy.adsb_frame(PLANE_A, sy.REC_START - 400, sy.REC_START + 400),
        sy.adsb_frame(PLANE_B, sy.REC_START + 250, sy.REC_START + 950),
        sy.adsb_frame(JET_C, sy.REC_START - 300, sy.REC_START + 700),
    ]
    return sy.write_parquet(tmp_path_factory.mktemp("bench_scene") / "flights.parquet", frames)


@pytest.fixture(scope="module")
def made(tmp_path_factory, scene_parquet):
    out = tmp_path_factory.mktemp("bench") / "b"
    man = make_bench(scene_parquet, str(out), _params(), TEMPLATE, dem_flat=sy.GROUND_M, log=QUIET)
    return out, man


@pytest.fixture(scope="module")
def store(scene_parquet):
    return FlightStore(scene_parquet)


def _cases(out):
    return sorted(p for p in out.iterdir() if (p / "truth.json").exists())


def _truth(case_dir):
    return json.loads((case_dir / "truth.json").read_text())


def _truth_curve(store, truth, j, t_rec, f0=None):
    """独立重算：从航班仓库 + truth.json 算真值听者在录音时刻 t_rec 听到的频率（不经过 bench 的代码）。"""
    ac = list(store.icao).index(truth[f"icao{j + 1}"])
    T = truth[f"T{j + 1}"]
    L = store.leg(ac, T - 400, T + 250, core=(T - 60, T))
    x, y = to_local(L.lat, L.lon, truth["lat"], truth["lon"])
    P, V = np.c_[x, y, L.alt_m], np.c_[L.ve, L.vn, L.vu]
    obs = np.array([[0.0, 0.0, truth["elev"] + truth["obs_height_m"]]])
    f0 = truth["f0s"][j] if f0 is None else f0
    return modeled_curve(truth["rec_start_unix"] + np.atleast_1d(t_rec), L.t, P, V, obs, f0, truth["c"])[0]


# ---------------------------------------------------------------------------
# 出题
# ---------------------------------------------------------------------------


def test_toml_dumps_roundtrip():
    d = {
        "audio": {"path": "bench/x/case_000/audio.wav", "sr": 8000, "win_s": 1.0},
        "adsb": {"bbox": [40.1, 41.1, -74.5, -73.5], "note": '中文 "引号" \\ 反斜杠'},
        "search": {"silence": True, "c": 344.0, "tiny": 1e-05, "score_grid": {"dt_max": 3.0}},
        "event": [{"name": "event1", "harmonics": [1, 2]}, {"name": "event2", "v_range": [60, 90]}],
    }
    assert bench.tomllib.loads(toml_dumps(d)) == d


def test_make_writes_cases_configs_and_manifest(made):
    out, man = made
    cases = _cases(out)
    assert man["n_made"] == len(cases) == 3
    for c in cases:
        for f in ("audio.wav", "event1.csv", "event2.csv", "config.toml", "config_band.toml", "event1_fit.json",
                  "event2_fit.json", "truth.json"):
            assert (c / f).exists(), f
    lines = (out / "configs.txt").read_text().split()
    assert lines == [str(c / "config.toml") for c in cases]
    assert (out / "configs_band.txt").read_text().split() == [str(c / "config_band.toml") for c in cases]
    conus = (out / "configs_conus.txt").read_text().split()
    assert all((c / "config_conus.toml").exists() == (str(c / "config_conus.toml") in conus) for c in cases)
    assert man["sampling"]["accepted"] == 3
    assert man["params"]["seed"] == 7

    for c in cases:
        t = _truth(c)
        assert t["icao1"] == PLANE_A.icao and t["icao2"] == PLANE_B.icao
        assert 500 <= t["d1"] <= 7000 and 300 <= t["d2"] <= 7000
        assert 300 <= t["dt_s"] <= 1800
        assert 335 <= t["c"] <= 350 and all(80 <= f <= 180 for f in t["f0s"])
        assert t["elev"] == sy.GROUND_M and t["sweep2"] > 0.08
        assert 60 <= t["t_cpa_rec"][0] <= 90.5  # 录音比事件 1 早 60–90 秒（± 半个采样）
        sr, wav = wavfile.read(c / "audio.wav")
        assert sr == 8000 and wav.dtype == np.int16
        assert len(wav) / sr == pytest.approx(t["rec_duration_s"])
        assert t["rec_duration_s"] == pytest.approx(t["T2"] + 120.0 - t["rec_start_unix"], abs=1e-3)

        # 配置能被搜索流程解析；不含答案（只有日期）
        for var, name in t["variants"].items():
            text = (c / name).read_text()
            cfg = pipeline.load_config(str(c / name))
            evs = [pipeline.build_event(e) for e in cfg["event"]]
            scfg = pipeline.build_search_config(cfg["search"])
            assert scfg.obs_height_m == 2.0 and cfg["dem"] == {"flat_m": sy.GROUND_M}
            assert all(ev.window[0] < ev.t_cpa < ev.window[1] for ev in evs)
            assert cfg["output"]["dir"] == str(c / {"bbox": "out", "band": "out_band", "conus": "out_conus"}[var])
            assert cfg["adsb"]["utc_start"].endswith("T00:00:00Z")
            assert ("bbox" in cfg["adsb"]) == (var in ("bbox", "band"))
            assert all((ev.vd_band is not None) == (var == "band") for ev in evs)
            for secret in (t["icao1"], t["icao2"], f"{t['lat']:.3f}", f"{t['lon']:.3f}", f"{t['c']:.2f}"):
                assert secret not in text
        la0, la1, lo0, lo1 = t["search_bbox"]
        assert la1 - la0 == pytest.approx(2.0, abs=1e-3) and lo1 - lo0 == pytest.approx(2.0, abs=1e-3)
        assert la0 + 0.3 - 1e-3 <= t["lat"] <= la1 - 0.3 + 1e-3  # 真值离 bbox 边缘至少 0.3°
        assert lo0 + 0.3 - 1e-3 <= t["lon"] <= lo1 - 0.3 + 1e-3


def _tree(out, case):
    """一道题的全部文件内容（配置里的输出目录路径换成占位符，方便跨目录比较）。"""
    d = out / case
    files = {}
    for p in sorted(d.iterdir()):
        b = p.read_bytes()
        files[p.name] = b.replace(str(out).encode(), b"<OUT>") if p.suffix in (".toml", ".json") else b
    return files


def test_generation_is_deterministic_per_seed_and_case(made, scene_parquet, tmp_path):
    out, _ = made
    again = tmp_path / "again"
    make_bench(scene_parquet, str(again), _params(n=2), TEMPLATE, dem_flat=sy.GROUND_M, log=QUIET)
    # 题号 k 的内容只由 (seed, k) 决定：少出几道题，前面的题也一字不差
    for case in ("case_000", "case_001"):
        assert _tree(again, case) == _tree(out, case)
    other = tmp_path / "other"
    make_bench(scene_parquet, str(other), _params(n=1, seed=8), TEMPLATE, dem_flat=sy.GROUND_M, log=QUIET)
    assert _truth(other / "case_000")["lat"] != _truth(out / "case_000")["lat"]


def test_parallel_generation_matches_serial(made, scene_parquet, tmp_path, monkeypatch):
    """即使在小夹具上强制共享数值列，独立进程的输出与串行版仍逐字节相同。"""
    from functools import partial

    monkeypatch.setattr(bench, "stage_columns", partial(bench.stage_columns, threshold=1))
    out, man = made
    par = tmp_path / "par"
    man_p = make_bench(scene_parquet, str(par), _params(), TEMPLATE, dem_flat=sy.GROUND_M, jobs=3, log=QUIET)
    assert [c["case"] for c in man_p["cases"]] == [c["case"] for c in man["cases"]]
    for c in man["cases"]:
        assert _tree(par, c["case"]) == _tree(out, c["case"])
    assert man_p["sampling"] == man["sampling"]
    made_dirs = sorted(d.name for d in par.iterdir() if d.is_dir())
    assert made_dirs == sorted(c["case"] for c in man["cases"])


def test_shared_numeric_columns_keep_the_parent_writable(tmp_path):
    from types import SimpleNamespace

    from dopgeo.worker_arrays import open_columns, stage_columns

    base = np.arange(1024**2, dtype="f4")
    parent = SimpleNamespace(
        one=base[::-2], small=np.zeros(2), labels=np.array(["a", None], dtype=object), metadata="same"
    )
    staged = stage_columns(parent, tmp_path)
    assert len(list(tmp_path.iterdir())) == 1
    for worker in (open_columns(staged), open_columns(staged)):
        assert isinstance(worker.one, np.memmap)
        assert not worker.one.flags.writeable and worker.one.dtype == parent.one.dtype
        assert worker.labels.tolist() == ["a", None] and worker.metadata == parent.metadata
        np.testing.assert_array_equal(worker.one, parent.one)
    assert parent.one.flags.writeable


@pytest.mark.parametrize("jobs", [0, -2, True])
def test_invalid_jobs_fail_before_reading_archive(tmp_path, jobs):
    with pytest.raises(ValueError, match="进程数"):
        make_bench("unused", str(tmp_path), _params(), "unused", jobs=jobs)


def test_truth_passes_silence_and_silence_rejects_some_draws(made, store):
    """真值必须能通过搜索的静音过滤（同一个函数）；这个场景里喷气机 C 一定会让一部分抽样被拒。"""
    from dopgeo.search import _silence_mask

    out, man = made
    assert man["sampling"]["reject_silence"] > 0
    assert 0 < man["silence_rejection_rate"] < 1
    scfg = pipeline.build_search_config(bench.load_toml(TEMPLATE)["search"])
    scfg.obs_height_m = 2.0
    for c in _cases(out):
        t = _truth(c)
        z = np.array([t["elev"] + 2.0])
        one = np.ones(1)
        args = (store, one * t["lat"], one * t["lon"], z, t["lat"], t["lon"], np.zeros(1), np.zeros(1))
        assert _silence_mask(*args, one * t["T1"], one * t["T2"], scfg)[0]
        assert t["silence_ok"]
        # 对照：同一时刻、同一段航线旁边，换成离 A 航线只有 500 m 的听者，喷气机 C 从 ~1 km 内飞过，必须被拒
        x, y = to_local(t["lat"], t["lon"], sy.OBS_LAT, sy.OBS_LON)
        la, lo = from_local(float(x), 500.0, sy.OBS_LAT, sy.OBS_LON)
        near = (store, one * la, one * lo, z, float(la), float(lo), np.zeros(1), np.zeros(1))
        assert not _silence_mask(*near, one * t["T1"], one * t["T2"], scfg)[0]


def _peak_freq(seg, sr, lo, hi):
    """短窗口频率估计：加汉宁窗、补零 FFT、在 [lo, hi] 里找峰，再抛物线插值。"""
    n = 1 << 18
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    f = np.fft.rfftfreq(n, 1 / sr)
    m = np.flatnonzero((f >= lo) & (f <= hi))
    k = m[np.argmax(spec[m])]
    a, b, c = np.log(spec[k - 1 : k + 2])
    return f[k] + 0.5 * (a - c) / (a - 2 * b + c) * (f[1] - f[0])


def test_wav_frequency_matches_modeled_curve(made, store):
    """录音里的瞬时频率（0.5 s 短窗 FFT 测）= modeled_curve 在真值听者处的预测（独立重算），基频和 2 倍谐波都对。"""
    out, _ = made
    for c in _cases(out)[:2]:
        t = _truth(c)
        sr, wav = wavfile.read(c / "audio.wav")
        x = wav.astype(float)
        for j in (0, 1):
            for dt in (-25.0, -6.0, 0.0, 9.0, 22.0):
                tr = t["t_cpa_rec"][j] + dt
                seg = x[int(round((tr - 0.25) * sr)) : int(round((tr + 0.25) * sr))]
                f_true = float(_truth_curve(store, t, j, tr)[0])
                assert _peak_freq(seg, sr, f_true - 10, f_true + 10) == pytest.approx(f_true, abs=0.3)
                f2 = 2 * f_true
                assert _peak_freq(seg, sr, f2 - 10, f2 + 10) == pytest.approx(f2, abs=0.6)


def test_trace_is_truth_plus_noise(made, store):
    out, _ = made
    for c in _cases(out):
        t = _truth(c)
        for j in (0, 1):
            tr = pd.read_csv(c / f"event{j + 1}.csv")
            assert list(tr.columns) == ["t", "f"]
            assert np.allclose(tr.t / 0.125, np.round(tr.t / 0.125))  # 和 dopgeo trace 一样的 0.125 s 网格
            assert tr.t.min() >= t["t_cpa_rec"][j] - 50.2 and tr.t.max() <= t["t_cpa_rec"][j] + 50.2
            resid = tr.f.to_numpy() - _truth_curve(store, t, j, tr.t.to_numpy())
            assert abs(resid.mean()) < 0.1 and 0.4 < resid.std() < 0.6  # σ = 0.5 Hz
            gap = t["trace"][f"event{j + 1}"]["gap"]
            if gap is not None:
                assert not ((tr.t > gap[0]) & (tr.t < gap[1])).any()


def test_fitted_ranges_contain_truth(made):
    """像用户一样拟合 + 文档的放宽规则：配置里的速度 / 斜距范围包含真值，CPA 时刻和时间差也对得上。"""
    out, _ = made
    for c in _cases(out):
        t = _truth(c)
        cfg = pipeline.load_config(str(c / "config.toml"))
        for j, e in enumerate(cfg["event"]):
            assert e["v_range"][0] <= t[f"v{j + 1}"] <= e["v_range"][1]
            assert e["d_range"][0] <= t[f"d{j + 1}"] <= e["d_range"][1]
            assert e["t_cpa"] == pytest.approx(t["t_cpa_rec"][j], abs=1.0)
            assert e["harmonics"] == [1, 2]
            fit = t["fit"][f"event{j + 1}"]
            assert fit["v_in_range"] and fit["d_in_range"]
            # 放宽规则：拟合区间两端各放宽 15%（速度）/ 50%（斜距）
            assert e["v_range"][0] <= 0.85 * fit["v_range"][0] + 1 and e["v_range"][1] >= 1.15 * fit["v_range"][1] - 1
            assert e["d_range"][1] >= 1.5 * fit["d_range"][1] - 10
        assert t["funnel_ok"] and abs(t["offset_err_s"]) < 2.0
        # 山谷版：真值（ADS-B 速度, 真实斜距）在山谷里；配置里没有矩形范围
        assert t["funnel_ok_by_variant"] == {"bbox": True, "band": True, "conus": True} or \
            t["funnel_ok_by_variant"] == {"bbox": True, "band": True}
        band_cfg = pipeline.load_config(str(c / "config_band.toml"))
        for j, e in enumerate(band_cfg["event"]):
            assert e["gate"] == "band" and "v_range" not in e and "d_range" not in e
            assert pipeline.build_event(e).vd_ok(t[f"v{j + 1}"], t[f"d{j + 1}"])
        assert all(m < 0.5 for m in t["model_rms_hz"])   # 合成场景是匀速直线


def test_audio_trace_mode_uses_the_repo_tracer(scene_parquet, store, tmp_path):
    """--trace-mode audio：在合成录音上跑 audio.extract_ridge，描出来的线贴着真值曲线，拟合范围仍包含真值。"""
    out = tmp_path / "audio_mode"
    make_bench(scene_parquet, str(out), _params(n=1, trace_mode="audio"), TEMPLATE, dem_flat=sy.GROUND_M, log=QUIET)
    c = out / "case_000"
    t = _truth(c)
    for j in (0, 1):
        tr = pd.read_csv(c / f"event{j + 1}.csv")
        assert list(tr.columns) == ["t", "f", "db"] and len(tr) > 200
        resid = tr.f.to_numpy() - _truth_curve(store, t, j, tr.t.to_numpy())
        assert np.sqrt(np.mean(resid**2)) < 0.5
    assert t["funnel_ok"]


def test_cli_make_and_score(scene_parquet, tmp_path, capsys):
    from dopgeo.cli import main

    out = tmp_path / "cli"
    main(
        [
            "bench",
            "make",
            "--parquet",
            scene_parquet,
            "--out",
            str(out),
            "--n",
            "1",
            "--seed",
            "3",
            "--template",
            TEMPLATE,
            "--dem-flat",
            "50",
            "--fit-boot",
            "10",
            "--workers",
            "2",
            "--region-deg",
            "0.5",
        ]
    )
    cfg = pipeline.load_config(str(out / "case_000" / "config.toml"))
    assert cfg["search"]["workers"] == 2
    bb = cfg["adsb"]["bbox"]
    assert bb[1] - bb[0] == pytest.approx(1.0, abs=1e-3)
    main(["bench", "score", str(out)])
    df = pd.read_csv(out / "metrics.csv")
    assert list(df.status) == ["missing", "missing"]  # 还没跑搜索
    assert list(df.variant) == ["bbox", "band"]  # 默认两种漏斗都出（消融实验）
    assert "完成 1 道题" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 判卷
# ---------------------------------------------------------------------------

TRUTH_LAT, TRUTH_LON = 40.0, -100.0


def _fake_case(root, name, *, icao, best_offset_m, rank, variants=("bbox",), outputs=True):
    """造一道"已经跑完搜索"的题：最佳点在真值南边 best_offset_m 米；置信区域是最佳点周围半径 50 m 的圆。"""
    d = root / name
    (d / "out").mkdir(parents=True)
    truth = {
        "case": name,
        "lat": TRUTH_LAT,
        "lon": TRUTH_LON,
        "c": 343.0,
        "rec_start_unix": 1000.0,
        "icao1": "abc123",
        "icao2": "def456",
        "d1": 2000.0,
        "d2": 3000.0,
        "dt_s": 600.0,
        "v1": 60.0,
        "v2": 70.0,
        "funnel_ok": True,
        "variants": {v: ("config.toml" if v == "bbox" else f"config_{v}.toml") for v in variants},
    }
    (d / "truth.json").write_text(json.dumps(truth))
    for v, cfg_name in truth["variants"].items():
        out = "out" if v == "bbox" else f"out_{v}"
        (d / cfg_name).write_text(toml_dumps({"output": {"dir": str(d / out)}}))
    if not outputs:
        return
    la, lo = from_local(0.0, -best_offset_m, TRUTH_LAT, TRUTH_LON)
    summary = {
        "best_lat": float(la),
        "best_lon": float(lo),
        "icao1": icao[0],
        "icao2": icao[1],
        "rms_hz": 0.5,
        "runner_up_ratio": 1.3,
        "recording_start_unix": 1000.4,
        "c_fit": 344.5,
        "confidence95": {"area_m2": np.pi * 50**2},
    }
    (d / "out" / "summary.json").write_text(json.dumps(summary))
    g = np.arange(-100.0, 100.0 + 5, 10.0)
    X, Y = np.meshgrid(g, g)
    cla, clo = from_local(X.ravel(), Y.ravel(), float(la), float(lo))
    ci = pd.DataFrame({"lat": cla, "lon": clo, "x": X.ravel(), "y": Y.ravel(), "rms": 0.5})
    ci["inside95"] = np.hypot(ci.x, ci.y) <= 50.0
    ci.to_parquet(d / "out" / "confidence.parquet", index=False)
    pairs = [("111111", "222222"), ("333333", "444444"), ("555555", "666666")]
    pairs.insert(rank - 1, ("abc123", "def456"))
    pd.DataFrame(pairs, columns=["icao1", "icao2"]).assign(rms=np.arange(4.0)).to_csv(
        d / "out" / "best_per_pair.csv", index=False
    )


def test_score_on_fabricated_outputs(tmp_path):
    root = tmp_path / "fake"
    # 题 0：飞机对正确（大写 ICAO 也算对），最佳点离真值 30 m，真值在 95% 区域内，真值排第 1
    _fake_case(root, "case_000", icao=("ABC123", "DEF456"), best_offset_m=30.0, rank=1)
    # 题 1：飞机对错了，最佳点在 5 km 外（真值在置信区域的计算网格以外），真值排第 3
    _fake_case(root, "case_001", icao=("zzz999", "def456"), best_offset_m=5000.0, rank=3)
    # 题 2：还没跑（bbox 和全美两个版本都缺）
    _fake_case(root, "case_002", icao=None, best_offset_m=0, rank=1, variants=("bbox", "conus"), outputs=False)

    df, agg = score_bench(str(root), log=QUIET)
    assert (root / "metrics.csv").exists() and (root / "metrics.md").exists() and (root / "metrics.json").exists()
    m = pd.read_csv(root / "metrics.csv")
    assert list(zip(m.case, m.variant)) == [
        ("case_000", "bbox"),
        ("case_001", "bbox"),
        ("case_002", "bbox"),
        ("case_002", "conus"),
    ]
    r0, r1 = df.iloc[0], df.iloc[1]
    assert r0.status == "ok" and bool(r0.top1) and bool(r0.in_ci95)
    assert r0.err_m == pytest.approx(30.0, abs=0.5)
    assert r0.truth_rank == 1 and r0.n_pairs == 4
    assert r0.rec_start_err_s == pytest.approx(0.4) and r0.c_err == pytest.approx(1.5)
    assert r0.runner_up_ratio == 1.3
    assert r1.status == "ok" and not bool(r1.top1) and not bool(r1.in_ci95)
    assert r1.err_m == pytest.approx(5000.0, abs=5) and r1.truth_rank == 3
    assert list(df.status[2:]) == ["missing", "missing"]

    a = agg["bbox"]
    assert (a["n_cases"], a["n_ran"], a["n_missing"], a["top1"]) == (3, 2, 1, 1)
    assert a["top1_rate"] == 0.5
    assert a["top1_ci95"] == pytest.approx([0.0945, 0.9055], abs=1e-4)  # Wilson 区间，1/2
    assert a["err_median_m"] == pytest.approx(2515.0, abs=5)
    assert a["err_median_m_top1"] == pytest.approx(30.0, abs=0.5)
    assert a["ci_coverage"] == 0.5 and a["ci_coverage_n"] == 2
    assert a["ci_coverage_top1"] == 1.0 and a["ci_coverage_top1_n"] == 1
    assert a["truth_rank_median"] == 2.0 and a["truth_missing_from_ranking"] == 0
    assert agg["conus"]["n_ran"] == 0 and agg["conus"]["n_missing"] == 1
    md = (root / "metrics.md").read_text()
    assert "Top-1 正确率" in md and "| case_001 | bbox | ok | ✗ |" in md
    assert re.search(r"95% 区域覆盖率（Top-1 正确的.*100\.0%", md)


def test_wilson_interval_known_values():
    assert wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson(10, 10)[1] == pytest.approx(1.0)
    assert np.isnan(wilson(0, 0)[0])
