"""cli：dopgeo 及各子命令的 --help 能正常运行；fit 子命令端到端。"""

import json
import shutil
import subprocess
import sys
import sysconfig

import numpy as np
import pandas as pd
import pytest

from dopgeo.cli import main
from dopgeo.doppler import straight_line_curve

SUBCOMMANDS = [
    "demo",
    "doctor",
    "serve",
    "prepare",
    "degrade",
    "combine-single",
    "analyze",
    "screen",
    "study",
    "search-wide",
    "search-day",
    "download",
    "extract",
    "overview",
    "zoom",
    "trace",
    "fit",
    "search-pair",
    "report-pair",
    "verify",
    "search-single",
    "search-joint",
    "bench",
]


def test_top_level_help_lists_all_subcommands(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for cmd in SUBCOMMANDS:
        assert cmd in out


@pytest.mark.parametrize("cmd", SUBCOMMANDS)
def test_subcommand_help(cmd, capsys):
    with pytest.raises(SystemExit) as e:
        main([cmd, "--help"])
    assert e.value.code == 0
    assert f"usage: dopgeo {cmd}" in capsys.readouterr().out


def test_missing_subcommand_is_an_error(capsys):
    with pytest.raises(SystemExit) as e:
        main([])
    assert e.value.code == 2
    assert "required" in capsys.readouterr().err


def test_module_entry_point_runs():
    r = subprocess.run([sys.executable, "-m", "dopgeo.cli", "--help"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "search-pair" in r.stdout


def test_console_script_installed():
    exe = shutil.which("dopgeo", path=sysconfig.get_path("scripts"))
    if exe is None:
        pytest.skip("没有安装 dopgeo 命令（需要 pip install -e .）")
    r = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "doctor" in r.stdout


def test_fit_command_writes_json_and_plot(tmp_path, capsys):
    rng = np.random.default_rng(0)
    t = np.arange(0, 120, 0.125)
    f = straight_line_curve(t, 140.0, 95.0, 2500.0, 70.0, 343.0) + rng.normal(0, 0.3, t.size)
    csv = tmp_path / "curve.csv"
    pd.DataFrame({"t": t, "f": f, "db": 5.0}).to_csv(csv, index=False)
    main(["fit", str(csv), "--boot", "5", "--c", "343"])
    out = json.loads((tmp_path / "curve_fit.json").read_text())
    assert out["v"] == pytest.approx(95.0, abs=3)
    assert out["d"] == pytest.approx(2500.0, rel=0.1)
    assert out["t_cpa"] == pytest.approx(70.0, abs=1)
    assert out["c"] == 343.0
    assert (tmp_path / "curve_fit.png").exists()
    assert "v_range" in capsys.readouterr().out


def test_extract_region_choices_match_presets(capsys):
    """extract --region 的可选值和 adsb.REGIONS 保持一致（两处各写了一份）。"""
    from dopgeo.adsb import REGIONS

    with pytest.raises(SystemExit):
        main(["extract", "--help"])
    out = capsys.readouterr().out
    for name in REGIONS:
        assert name in out


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="需要 ffmpeg")
def test_trace_harmonic_recovers_fundamental_after_highpass(tmp_path):
    """基频被高通切掉（电话录音）时描 2 倍谐波：输出 ÷2 后贴着真实基频曲线。"""
    from dopgeo.degrade import band_limit, write_wav

    sr, f0, v, d, tc, c = 8000, 120.0, 60.0, 1500.0, 60.0, 343.0
    t = np.arange(0, 120, 1 / sr)
    fi = straight_line_curve(t, f0, v, d, tc, c)
    phase = 2 * np.pi * np.cumsum(fi) / sr
    x = 0.3 * np.sin(phase) + 0.15 * np.sin(2 * phase)
    x = x + np.random.default_rng(0).normal(0, 0.05, t.size)
    x = band_limit(x.astype(np.float32), sr, 200, None)      # 基频（≈96–146 Hz）切掉，2 倍谐波（≈192–292 Hz）留下
    wav, csv = tmp_path / "hp.wav", tmp_path / "h2.csv"
    write_wav(str(wav), x, sr)
    main(["trace", str(wav), "--t0", "35", "--t1", "85", "--fmin", "200", "--fmax", "300",
          "--harmonic", "2", "--out", str(csv), "--c", "343"])
    tr = pd.read_csv(csv)
    assert len(tr) > 100
    err = tr.f.to_numpy() - straight_line_curve(tr.t.to_numpy(), f0, v, d, tc, c)
    assert np.sqrt(np.mean(err ** 2)) < 0.5            # 基频刻度；1 秒 FFT 的频率格是 1 Hz（谐波上），÷2 后 0.5 Hz
