"""No environment-specific paths should appear in shareable installation checks."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from dopgeo import diagnostics
from dopgeo.cli import main


def test_optional_driver_is_not_a_requirement(monkeypatch, capsys):
    monkeypatch.setenv("DOPGEO_BACKEND", "cpu")
    monkeypatch.setenv("DOPGEO_NATIVE", "off")
    monkeypatch.setenv("DOPGEO_GIT_REV", "cafe1122")
    monkeypatch.setattr(diagnostics, "_executable", lambda _: None)
    main(["doctor", "--json"])
    info = json.loads(capsys.readouterr().out)
    assert info["ok"] and info["backend"] == "cpu"
    assert info["git_rev"] == "cafe1122"
    assert info["schema"] == "dopgeo.doctor/1" and info["checks"]["core"]["ready"]
    assert not info["checks"]["media"]["ready"]
    assert not info["checks"]["native"]["required"]
    with pytest.raises(SystemExit) as fail:
        main(["doctor", "--require", "web", "--require", "gpu", "--json"])
    assert fail.value.code == 1
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert checks["media"]["required"] and checks["gpu"]["required"]
    assert "DOPGEO_BACKEND" in checks["gpu"]["hint"]


def test_unavailable_drivers_do_not_expose_paths(monkeypatch):
    def broken():
        raise RuntimeError("/home/private/cuda/key")

    monkeypatch.setattr(diagnostics, "resolve", broken)
    monkeypatch.setattr(diagnostics, "native", broken)
    info = diagnostics.diagnose()
    assert not info["ok"] and info["backend"] is None
    assert "private" not in json.dumps(info)
    with pytest.raises(ValueError):
        diagnostics.diagnose(["unknown"])


def test_missing_media_timeout(monkeypatch):
    monkeypatch.setattr(diagnostics.shutil, "which", lambda _: "/bin/test")

    def timeout(*a, **kw):
        raise subprocess.TimeoutExpired("hidden", 5)

    monkeypatch.setattr(diagnostics.subprocess, "run", timeout)
    assert diagnostics._executable("ffmpeg") is None


def test_audio_api_does_not_import_archive_stack(tmp_path):
    src = Path(__file__).resolve().parents[1] / "src"
    code = """
import sys
sys.path.insert(0,sys.argv[1])
from dopgeo.api import analyze, options
assert not {"pandas","pyarrow","flask","cupy","waitress"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-c", code, str(src)], cwd=tmp_path, check=True, timeout=60)
