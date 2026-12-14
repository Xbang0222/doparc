"""combine-single：几次单事件搜索的候选点按全球网格对齐，交集就是位置。"""

import json

import numpy as np
import pandas as pd
import pytest

from dopgeo.combine import combine_single
from dopgeo.geo import from_local, snap_to_grid

LAT0, LON0 = 40.0, -74.0


def _write(run_dir, xs, ys, rms, icao, rms_coarse=None):
    run_dir.mkdir()
    la, lo = from_local(np.asarray(xs, float), np.asarray(ys, float), LAT0, LON0)
    _, _, la, lo = snap_to_grid(la, lo, 200.0)
    df = pd.DataFrame({"lat": la, "lon": lo, "icao": icao, "type": "C172", "rms": rms})
    if rms_coarse is not None:
        df["rms_coarse"] = rms_coarse
    df.to_parquet(run_dir / "candidates.parquet", index=False)
    return str(run_dir)


def test_combine_single_finds_intersection_and_ignores_non_aircraft_event(tmp_path):
    """两条"带子"（单事件 + 已知时间的典型结果：沿航迹方向分不清）交于真值；第三条线是汽车，
    它的最佳点在 30 km 外、和别的事件毫无交集——不能把结果拉走，只是 n_ok 少算一条。"""
    s = np.arange(-20, 21) * 200.0
    a = _write(tmp_path / "a", s, np.zeros_like(s), np.full(s.size, 1.0), "aaa111")   # 东西向的带子
    # 南北向的带子：只有粗打分的点 rms 为 NaN、rms_coarse 有值（single_keep_coarse 写出的样子）。
    # 精细打分的 0.8 不能和别的格子的粗打分 0.9 混着比——全部用粗打分
    rms_b = np.where(np.abs(s) < 1000, 0.8, np.nan)
    b = _write(tmp_path / "b", np.zeros_like(s), s, rms_b, "bbb222", rms_coarse=np.full(s.size, 0.9))
    c = _write(tmp_path / "c", [30_000.0, 30_200.0], [0.0, 0.0], [0.5, 3.0], "ccc333")
    out = tmp_path / "out"
    summ = combine_single([a, b, c], str(out), names=["A", "B", "CAR"], neff=[10, 10, 10], log=lambda *x: None)

    assert summ["n_ok"] == 2 and summ["events_ok"] == "A+B"
    assert summ["best_lat"] == pytest.approx(LAT0, abs=0.002) and summ["best_lon"] == pytest.approx(LON0, abs=0.003)
    assert summ["per_event"]["A"]["icao"] == "aaa111" and summ["per_event"]["B"]["rms"] == pytest.approx(0.9)
    assert summ["per_event"]["CAR"]["rms"] is None
    assert summ["region95_cells"] == 1                            # 两条带子只在一格相交
    assert summ["runner_up_far"]["dll"] == pytest.approx(10 * np.log(4))   # 别处最多只解释一条：差一整个封顶
    assert summ["events"]["B"]["best_rms"] == pytest.approx(0.9)  # 粗打分优先（口径一致）
    J = pd.read_csv(out / "combined.csv")
    assert J["dll"].iloc[0] == 0 and (J["dll"].iloc[1:] > 5.99).all() and (J["n_ok"].iloc[1:] <= 1).all()
    for f in ("summary.json", "combined.csv", "combined.png", "map.html"):
        assert (out / f).exists(), f
    assert json.loads((out / "summary.json").read_text())["n_ok"] == 2


def test_combine_single_rejects_runs_without_trace_rms(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    pd.DataFrame({"lat": [LAT0], "lon": [LON0], "icao": ["x"], "type": ["C172"], "bright": [3.0]}).to_parquet(
        d / "candidates.parquet", index=False)
    with pytest.raises(ValueError, match="描线误差"):
        combine_single([str(d)], str(tmp_path / "o"), neff=[10], log=lambda *x: None)


def test_combine_single_reads_neff_from_summary_or_refuses(tmp_path):
    a = _write(tmp_path / "a", [0.0], [0.0], [1.0], "aaa111")
    with pytest.raises(ValueError, match="有效点数"):
        combine_single([a], str(tmp_path / "o"), log=lambda *x: None)
    (tmp_path / "a" / "summary.json").write_text(json.dumps({"trace_seconds": 12}))
    summ = combine_single([a], str(tmp_path / "o"), log=lambda *x: None)
    assert summ["events"]["a"]["n_eff"] == 12


def test_zero_residual_and_coarse_only_are_exploratory(tmp_path):
    path = _write(tmp_path / "a", [0, 200], [0, 0], [0.0, 0.5], "aaa111")
    data = tmp_path / "a/candidates.parquet"
    pd.read_parquet(data).rename(columns={"rms": "rms_coarse"}).to_parquet(data, index=False)
    summary = combine_single([path], str(tmp_path / "o"), neff=[10], log=lambda *a: None)
    assert summary["status"] == "exploratory" and not summary["calibrated"]
    assert np.isfinite(pd.read_csv(tmp_path / "o/combined.csv").dll).all()


def test_newly_installed_cjk_fonts_are_found_without_clearing_cache(monkeypatch):
    from types import SimpleNamespace

    from matplotlib import font_manager

    from dopgeo.report import has_cjk_font

    seen = []

    def install(path):
        seen.append(path)
        if "Broken" in path:
            raise RuntimeError("unreadable font")
        manager.ttflist.append(SimpleNamespace(name="Noto Sans CJK JP"))

    manager = SimpleNamespace(ttflist=[], addfont=install)
    paths = ["Other.ttf", "NotoSansCJK-Regular.ttc", "NotoSansCJK-Broken.ttc"]
    monkeypatch.setattr(font_manager, "fontManager", manager)
    monkeypatch.setattr(font_manager, "findSystemFonts", lambda: paths)
    assert has_cjk_font() and has_cjk_font()
    assert seen == ["NotoSansCJK-Broken.ttc", "NotoSansCJK-Regular.ttc"]
