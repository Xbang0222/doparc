"""Public Rust screen integration, including explicit absence and privacy defaults."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dopgeo.api import scan_pcm


def test_pcm_input_contract_and_missing_extension(monkeypatch):
    monkeypatch.setenv("DOPGEO_NATIVE", "off")
    samples = np.zeros(80_000, dtype="f")
    for x in (samples[:-1], samples.astype("i2"), samples[:, None], np.full_like(samples, np.nan)):
        with pytest.raises(ValueError):
            scan_pcm(x, sample_rate=8000)
    with pytest.raises(ValueError, match="8000"):
        scan_pcm(samples, sample_rate=16000)
    with pytest.raises(TypeError):
        scan_pcm(samples, sample_rate=8000, curves=1)
    with pytest.raises(RuntimeError, match="dopgeo-native"):
        scan_pcm(samples, sample_rate=8000)


def test_bound_scan_matches_rust_command(monkeypatch, tmp_path):
    import wave

    pytest.importorskip("dopgeo_native")
    monkeypatch.setenv("DOPGEO_NATIVE", "on")
    t = np.arange(8000 * 30) / 8000.0
    quantized = np.rint(12000 * np.sin(2 * np.pi * (380 * t - 2.8 * t**2))).astype("<i2")
    samples = quantized / 32768.0
    row = scan_pcm(samples, sample_rate=8000)
    assert row["candidate"] and row["tracks"][0]["supported_frames"] >= 50
    assert all("frequency_hz" not in track and "observed" not in track for track in row["tracks"])
    detailed = scan_pcm(samples, sample_rate=8000, curves=True)
    assert detailed["tracks"][0]["frequency_hz"]
    assert not scan_pcm(np.zeros_like(samples), sample_rate=8000)["candidate"]
    binary = Path(__file__).resolve().parents[1] / "native/target/release/doparc"
    if not binary.is_file():
        return
    path = tmp_path / "input.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", ""))
        stream.writeframes(quantized.tobytes())
    command = json.loads(subprocess.check_output([binary, "scan", "--curves", path]))
    assert command["windows"] == [dict(file=1, start_s=0.0, **detailed)]
